"""Turn signer videos into 3D avatar signs.

Reads web/public/signs/manifest.json, tracks the signer's body and hands in every clip with MediaPipe,
and writes web/public/avatar-signs.json. The web app loads that file into the avatar's sign library and
the translator adds its glosses to the vocabulary. Re-run it after adding or replacing videos.

The result is an approximation of the recording (finger shapes especially): check every sign on the
avatar, and have a KSL signer confirm it, before relying on it.

    tools/.venv/bin/python tools/extract_avatar_signs.py [--gloss WELCOME ...] [--mirror] [--repeats N]

Needs Python 3.9-3.12 with `pip install -r tools/requirements.txt`. Model files are downloaded to
tools/models/ on first run.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from avatar_pose import (
    angle_between,
    CHIN_BELOW_MOUTH,
    INDEX_MCP,
    MIDDLE_MCP,
    MIRROR,
    PINKY_MCP,
    SHOULDER_HALF_WIDTH,
    euler_xyz_deg,
    clear_thumb,
    fill_gaps,
    find_holds,
    hand_basis,
    hand_shape,
    long_gaps,
    median_filter,
    orthonormal,
    relaxing_from,
    repeat_ends,
    shape_json,
    signer_xy,
    spread_seen,
    steady_reading,
    thumb_gap,
    smooth,
    yaw_correction,
)

ROOT = Path(__file__).resolve().parents[1]
SIGNS_DIR = ROOT / "web" / "public" / "signs"
DEFAULT_OUT = ROOT / "web" / "public" / "avatar-signs.json"
MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS = {
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}

# Pose landmark indices.
POSE_WRIST = {"left": 15, "right": 16}
POSE_KNUCKLES = {"left": (19, 17), "right": (20, 18)}  # index, pinky
L_SHOULDER, R_SHOULDER, L_EYE, R_EYE, L_EAR, R_EAR, L_MOUTH, R_MOUTH = 11, 12, 2, 5, 7, 8, 9, 10

KEYFRAME_FPS = 15
# Smoothing (seconds). Positions stay crisp; depth, hand direction and finger shapes are noisier.
POS_SMOOTH, DEPTH_SMOOTH, ROT_SMOOTH, SHAPE_SMOOTH = 0.1, 0.25, 0.15, 0.2
BODY_SMOOTH, BODY_SIZE_SMOOTH = 0.3, 0.5
OUTLIER_WINDOW = 0.15  # tracking glitches shorter than half of this are dropped
SHORT_GAP = 0.4  # a hand lost for less than this is carried across the gap

ACTIVE_Y = 1.02  # signer-space height above which a hand counts as signing (rest is ~0.92)
ACTIVE_PAD = 0.12  # seconds kept around the signing part
MIN_ACTIVE_SHARE = 0.15  # a hand that is up for less of the sign than this is left at rest
REST_SECONDS = 0.15  # the pose the clip opens in is the signer's own rest pose
REST_RADIUS = 0.06  # a hand this close to its rest position has finished signing
# A hand that spends IDLE_SHARE of the sign within NEAR_REST of where it rested, or BELOW_REST lower, is idle.
NEAR_REST, BELOW_REST, IDLE_SHARE = 0.1, 0.05, 0.8
# A clip ends at rest if every hand finishes within END_NEAR of where it started (signers settle a little
# differently), and no more than END_ABOVE higher: a hand still held up in front of the chest is not at rest.
END_NEAR, END_ABOVE = 0.15, 0.08
LEAVING_SPEED = 0.05  # m/s away from rest: faster than this the hands are still signing, not going back
START_AWAY = 0.15  # the sign starts once a hand is this far from its rest position...
START_LEAD = 0.1  # ...or this many seconds before the first pose a hand holds, if it holds one
MIN_SIGN_SECONDS = 0.3
MIN_WRIST_VISIBILITY = 0.3
MIN_UNMATCHED_PRESENCE = 0.8  # a pose wrist without a tracked hand is often a guess (e.g. out of frame)
MAX_ASSIGN_DIST = 0.12  # hand-to-pose-wrist match radius, as a fraction of the frame diagonal
LABEL_CONFIDENT = 0.8  # handedness scores below this are ignored
MIN_PALM = 0.5  # a 3D hand whose palm is shorter than this share of its real length has collapsed
MAX_PICTURE_DISAGREEMENT = 35  # degrees between where the 3D hand and the picture say the palm points
DEPTH_TILT_TRUST = 0.4  # share of the tracker's toward/away-from-camera tilt of the hand that is kept
PALM = 0.085  # wrist to middle knuckle, signer-space metres
HEEL_ON_PALM = 0.015  # a hand resting on a palm sits this far above its surface
STEADY_SECONDS = 0.2  # overlapping hands: a reading must hold this long to be believed
MIN_OVERLAP = 0.15  # share of the smaller hand's outline covered by the other hand for the two to count as overlapping
# A hold: the hands move less than HOLD_MOVE (signer-space m) over HOLD_WINDOW seconds, for MIN_HOLD seconds.
HOLD_MOVE, HOLD_WINDOW, MIN_HOLD = 0.03, 0.2, 0.15
SHAPE_HOLD = 0.2  # seconds a handshape must stay put to count as held
HOLD_KEEP = 0.25  # seconds of the pause after a performance that are kept, when the sign is repeated
END_HOLD_KEEP = 0.6  # ...and of the end pose of a sign performed once, where the hold is part of the sign
BETTER_TRACKING_MARGIN = 0.1  # a later repeat is used only if this much more of it had the fingers tracked

TO_MODEL = np.array([1.0, -1.0, -1.0])  # MediaPipe world (y down, z away) -> model space (y up, z toward camera)


@dataclass
class RawHand:
    px: np.ndarray  # 21 x 2 image pixels
    world: np.ndarray  # 21 x 3 model space, metres, relative to the hand
    label: str  # MediaPipe handedness label
    score: float


@dataclass
class RawFrame:
    t: float
    size: tuple[int, int]  # width, height
    pose_px: np.ndarray | None  # 33 x 2 image pixels
    pose_world: np.ndarray | None  # 33 x 3 model space, metres
    visibility: np.ndarray | None
    presence: np.ndarray | None
    hands: list[RawHand]


@dataclass
class Body:
    """Where the signer's body is in every frame (pixels; gaps filled and smoothed)."""

    mid: np.ndarray  # n x 2 shoulder midpoint
    half: np.ndarray  # n half shoulder width
    chin: np.ndarray  # n chin height
    eyes: np.ndarray  # n eye height
    head: np.ndarray  # n half the head's width, ear to ear
    shoulder_z: np.ndarray  # n depth of the shoulders in pose-world metres
    turn: np.ndarray  # rotation that squares the body to the camera
    depth_scale: float  # pose-world metres -> signer space


def ensure_models() -> dict[str, Path]:
    MODELS_DIR.mkdir(exist_ok=True)
    paths = {}
    for name, url in MODELS.items():
        path = MODELS_DIR / url.rsplit("/", 1)[1]
        if not path.exists():
            print(f"downloading {path.name} ...", file=sys.stderr)
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths


def track_clip(video: Path, start: float, end: float | None, mirror: bool, models: dict[str, Path]) -> list[RawFrame]:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(models["pose"])),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(models["hand"])),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    )
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[RawFrame] = []
    frame_no = -1
    while True:
        ok, image = cap.read()
        if not ok:
            break
        frame_no += 1
        t = frame_no / fps
        if t < start:
            continue
        if end is not None and t > end:
            break
        if mirror:
            image = cv2.flip(image, 1)
        h, w = image.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ts = int(round(t * 1000))
        pr = pose.detect_for_video(mp_image, ts)
        hr = hands.detect_for_video(mp_image, ts)
        frame = RawFrame(t, (w, h), None, None, None, None, [])
        if pr.pose_world_landmarks:
            lms = pr.pose_landmarks[0]
            frame.pose_px = np.array([[p.x * w, p.y * h] for p in lms])
            frame.pose_world = np.array([[p.x, p.y, p.z] for p in pr.pose_world_landmarks[0]]) * TO_MODEL
            frame.visibility = np.array([p.visibility or 0.0 for p in lms])
            frame.presence = np.array([p.presence or 0.0 for p in lms])
        for lms, world, handed in zip(hr.hand_landmarks, hr.hand_world_landmarks, hr.handedness):
            frame.hands.append(
                RawHand(
                    np.array([[p.x * w, p.y * h] for p in lms]),
                    np.array([[p.x, p.y, p.z] for p in world]) * TO_MODEL,
                    handed[0].category_name,
                    handed[0].score,
                )
            )
        frames.append(frame)
    cap.release()
    pose.close()
    hands.close()
    return frames


def _wrist_distances(f: RawFrame) -> np.ndarray:
    """hands x (left, right): distance from each detected hand to each pose wrist, in frame diagonals."""
    diag = float(np.hypot(*f.size))
    return np.array([[np.linalg.norm(h.px[0] - f.pose_px[POSE_WRIST[s]]) / diag for s in ("left", "right")] for h in f.hands])


def label_sides(frames: list[RawFrame]) -> dict[str, str]:
    """Which side of the body each handedness label means in this clip. MediaPipe's labels assume a mirrored
    image and clips may or may not be mirrored, so this is learned from frames where the two hands are clearly apart."""
    votes: Counter = Counter()
    for f in frames:
        if f.pose_px is None or len(f.hands) != 2 or min(f.visibility[i] for i in POSE_WRIST.values()) < MIN_WRIST_VISIBILITY:
            continue
        d = _wrist_distances(f)
        straight, crossed = d[0, 0] + d[1, 1], d[0, 1] + d[1, 0]
        if abs(straight - crossed) < MAX_ASSIGN_DIST:
            continue
        sides = ("left", "right") if straight < crossed else ("right", "left")
        for hand, side in zip(f.hands, sides):
            if hand.score >= LABEL_CONFIDENT:
                votes[hand.label, side] += 1
    out = {}
    for label in {label for label, _ in votes}:
        left, right = votes[label, "left"], votes[label, "right"]
        if left + right >= 5 and max(left, right) >= 0.8 * (left + right):
            out[label] = "left" if left > right else "right"
    return out


def assign_hands(f: RawFrame, label_side: dict[str, str]) -> dict[str, RawHand]:
    """Matches the detected hands to the signer's left/right: nearest pose wrist, except that a hand confidently
    labelled as the other one is refused (when hands touch, the wrong hand is often the nearest)."""
    if f.pose_px is None or not f.hands:
        return {}

    def labelled(hand: RawHand) -> str | None:
        return label_side.get(hand.label) if hand.score >= LABEL_CONFIDENT else None

    seen = [s for s, i in POSE_WRIST.items() if f.visibility[i] >= MIN_WRIST_VISIBILITY]
    d = _wrist_distances(f)
    col = {"left": 0, "right": 1}
    idx = range(min(2, len(f.hands)))
    options: list[dict[str, int]] = [{s: i} for i in idx for s in seen]
    if len(seen) == 2:
        options += [{"left": i, "right": j} for i in idx for j in idx if i != j]
    best: dict[str, int] = {}
    best_cost = float("inf")
    for opt in options:
        if any(labelled(f.hands[i]) not in (None, s) for s, i in opt.items()):
            continue
        dist = [d[i, col[s]] for s, i in opt.items()]
        if max(dist) > MAX_ASSIGN_DIST:
            continue
        cost = sum(dist) - len(opt)  # prefer matching more hands
        if cost < best_cost:
            best, best_cost = opt, cost
    out = {s: f.hands[i] for s, i in best.items()}
    for i in idx:  # a confidently labelled hand whose pose wrist wasn't seen at all
        side = labelled(f.hands[i])
        if side and side not in out and side not in seen and i not in best.values():
            out[side] = f.hands[i]
    return out


def hands_overlap(f: RawFrame, assigned: dict[str, RawHand]) -> bool:
    """True if the two hands overlap in the picture: their outlines share a good part of the smaller one, or
    only one hand was found and the other wrist is on top of it (the tracker merged them)."""
    boxes = {side: (h.px.min(axis=0), h.px.max(axis=0)) for side, h in assigned.items()}
    if len(boxes) == 2:
        (lo_a, hi_a), (lo_b, hi_b) = boxes.values()
        shared = np.clip(np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b), 0, None).prod()
        return bool(shared > 0 and shared >= MIN_OVERLAP * min((hi_a - lo_a).prod(), (hi_b - lo_b).prod()))
    if len(boxes) == 1 and f.pose_px is not None:
        (side, (lo, hi)), = boxes.items()
        other = f.pose_px[POSE_WRIST["right" if side == "left" else "left"]]
        margin = 0.25 * (hi - lo)
        return bool(np.all(other >= lo - margin) and np.all(other <= hi + margin))
    return False


def body_track(frames: list[RawFrame], fps: float) -> Body | None:
    seen = np.array([f.pose_px is not None for f in frames])
    if seen.sum() < 3:
        return None

    def px(i: int) -> np.ndarray:
        return np.array([f.pose_px[i] if f.pose_px is not None else (0.0, 0.0) for f in frames])

    def world(i: int) -> np.ndarray:
        return np.array([f.pose_world[i] if f.pose_world is not None else (0.0, 0.0, 0.0) for f in frames])

    def track(values: np.ndarray, seconds: float) -> np.ndarray:
        return smooth(fill_gaps(values.reshape(len(frames), -1), seen), max(1, int(round(seconds * fps))))

    l, r, lw, rw = px(L_SHOULDER), px(R_SHOULDER), world(L_SHOULDER), world(R_SHOULDER)
    half = np.linalg.norm(l - r, axis=1) / 2
    # A hand crossing the body hides a shoulder and MediaPipe pulls it inward, so the body's size and turn come
    # from full-width frames, and the per-frame width may only drift a little from the typical one.
    square = seen & (half >= np.median(half[seen]))
    l_world, r_world = np.median(lw[square], axis=0), np.median(rw[square], axis=0)
    typical = np.percentile(half[seen], 75)
    # Hands often cover the ears, so the head's width is one share of the shoulder width for the whole clip.
    head_share = float(np.clip(np.median(np.linalg.norm(px(L_EAR) - px(R_EAR), axis=1)[seen] / 2 / half[seen]), 0.3, 0.6))
    half = np.clip(track(half, BODY_SIZE_SMOOTH)[:, 0], 0.92 * typical, 1.08 * typical)
    eyes = track((px(L_EYE)[:, 1] + px(R_EYE)[:, 1]) / 2, BODY_SMOOTH)[:, 0]
    mouth = track((px(L_MOUTH)[:, 1] + px(R_MOUTH)[:, 1]) / 2, BODY_SMOOTH)[:, 0]
    return Body(
        mid=track((l + r) / 2, BODY_SMOOTH),
        half=half,
        head=head_share * half,
        chin=mouth + CHIN_BELOW_MOUTH * (mouth - eyes),
        eyes=eyes,
        shoulder_z=track(((lw + rw) / 2)[:, 2], BODY_SIZE_SMOOTH)[:, 0],
        turn=yaw_correction(l_world, r_world),
        depth_scale=SHOULDER_HALF_WIDTH / (float(np.linalg.norm(l_world - r_world)) / 2),
    )


def hand_track(
    frames: list[RawFrame], side: str, hands: list[RawHand | None], body: Body, fps: float, palm_length: float, crowded: np.ndarray
) -> dict | None:
    """One hand through the clip in signer space: position, direction (hand axes), finger shape."""
    n = len(frames)
    wi = POSE_WRIST[side]
    flip = MIRROR if side == "right" else np.ones(3)

    def win(seconds: float) -> int:
        return max(1, int(round(seconds * fps)))

    tracked = np.array([h is not None for h in hands])
    pose_ok = np.zeros(n, bool)
    pose_px = np.zeros((n, 2))
    pose_z = np.zeros(n)
    for i, f in enumerate(frames):
        if f.pose_px is None:
            continue
        x, y = f.pose_px[wi]
        in_frame = 0 <= x <= f.size[0] and 0 <= y <= f.size[1]
        confident = f.presence[wi] >= MIN_UNMATCHED_PRESENCE and f.visibility[wi] >= MIN_WRIST_VISIBILITY
        if tracked[i] or (in_frame and confident):
            pose_ok[i], pose_px[i], pose_z[i] = True, f.pose_px[wi], f.pose_world[wi][2]

    # Place the hand by its middle knuckle when the fingers were tracked (the wrist otherwise): the hand
    # tracker is steadier than the pose wrist, and the avatar's hand then lands where the signer's hand was.
    knuckle = bool(tracked.sum() >= 3 and tracked.sum() >= 0.5 * (tracked | pose_ok).sum())
    if knuckle:
        px = np.array([h.px[MIDDLE_MCP] if h else (0.0, 0.0) for h in hands])
        valid = tracked.copy()
        lost = long_gaps(tracked, win(SHORT_GAP)) & pose_ok  # lost for long: follow the pose wrist instead
        if lost.any():
            offset = smooth(fill_gaps(px - pose_px, tracked), win(0.2))
            px = np.where(lost[:, None], pose_px + offset, px)
            valid |= lost
    else:
        px, valid = pose_px, pose_ok.copy()
    if valid.sum() < 3:
        return None
    px = fill_gaps(px, valid)
    xy = np.array([signer_xy(px[i], body.mid[i], body.half[i], body.chin[i], body.eyes[i], body.head[i]) for i in range(n)])
    xy[:, 0] *= flip[0]

    z = (pose_z - body.shoulder_z) * body.depth_scale
    if knuckle:
        forward = np.array([h.world[MIDDLE_MCP][2] - h.world[0][2] if h else 0.0 for h in hands]) * body.depth_scale
        z = z + fill_gaps(forward[:, None], tracked)[:, 0]
    z = smooth(fill_gaps(z[:, None], pose_ok), win(DEPTH_SMOOTH))[:, 0] if pose_ok.any() else np.zeros(n)

    # The tracker's 3D hand is unreliable when the hand is edge-on or the hands overlap in the picture (`crowded`):
    # it collapses (a palm half its real length), points somewhere the picture plainly doesn't, or mixes the
    # two hands up, which shows as readings that jump about. Frames that fail those checks take the hand's
    # direction from the picture, flat to the camera, and borrow the palm's roll and finger shape from reliable
    # frames nearby.
    axes = shape = None
    good = np.zeros(n, bool)
    if tracked.any():
        # Shape rows: the 15 handshape values, then the thumb-to-index gap (see clear_thumb).
        raw_axes, raw_shape, seen_dir = np.zeros((n, 6)), np.zeros((n, 16)), np.zeros((n, 3))
        believable = np.zeros(n, bool)
        for i, h in enumerate(hands):
            if h is None:
                continue
            pts = (h.world @ body.turn.T) * flip
            x_axis, y_axis, z_axis = hand_basis(pts[0], pts[INDEX_MCP], pts[PINKY_MCP], pts[MIDDLE_MCP])
            in_picture = (h.px - h.px[0]) * [flip[0], -1.0]  # relative to the wrist, y up, mirrored like pts
            palm_dir = in_picture[MIDDLE_MCP]
            agrees = np.linalg.norm(y_axis[:2]) < 0.3 or angle_between(y_axis[:2], palm_dir) <= MAX_PICTURE_DISAGREEMENT
            if np.linalg.norm(pts[MIDDLE_MCP] - pts[0]) >= MIN_PALM * palm_length and agrees:
                believable[i], raw_shape[i] = True, [*hand_shape(pts, x_axis, y_axis, z_axis), thumb_gap(pts)]
                # How far the hand tips toward or away from the camera is the tracker's weakest guess (and it
                # often gets the direction wrong), so only part of it is believed. The direction the hand
                # points in the picture is kept exactly.
                tipped = y_axis * [1.0, 1.0, DEPTH_TILT_TRUST]
                raw_axes[i] = [*x_axis, *(tipped / np.linalg.norm(tipped))]
                # Fingers only count as fanned out if the picture shows it too.
                raw_shape[i, 2] = min(raw_shape[i, 2], spread_seen(in_picture))
            finger = in_picture[MIDDLE_MCP : MIDDLE_MCP + 4]
            straight = np.linalg.norm(finger[3] - finger[0]) >= 0.9 * np.linalg.norm(np.diff(finger, axis=0), axis=1).sum()
            long_axis = in_picture[MIDDLE_MCP + 2] if straight else palm_dir
            seen_dir[i, :2] = long_axis / (np.linalg.norm(long_axis) or 1.0)
        good = believable & (~crowded | steady_reading(raw_axes, believable & crowded, win(STEADY_SECONDS)))
        # A hand the hand tracker loses for long (hidden in the other hand, say) still has an arm: the body
        # tracker's rough wrist and knuckles give the direction it points.
        from_arm = long_gaps(tracked, win(SHORT_GAP)) & pose_ok
        index, pinky = POSE_KNUCKLES[side]
        for i in np.flatnonzero(from_arm):
            along = ((frames[i].pose_px[index] + frames[i].pose_px[pinky]) / 2 - frames[i].pose_px[wi]) * [flip[0], -1.0]
            seen_dir[i, :2] = along / (np.linalg.norm(along) or 1.0)

        def clean(values: np.ndarray, seconds: float) -> np.ndarray:
            return smooth(median_filter(values, win(OUTLIER_WINDOW)), win(seconds))

        if good.any():
            axes, shape = fill_gaps(raw_axes, good), clean(fill_gaps(raw_shape, good), SHAPE_SMOOTH)
        else:
            axes = np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (n, 1))
        from_picture = (tracked & ~good) | from_arm
        axes[from_picture, 3:] = seen_dir[from_picture]
        if not good.any():  # no roll to borrow: palm toward the camera
            axes[:, :3] = np.column_stack([axes[:, 4], -axes[:, 3], np.zeros(n)])
            axes = fill_gaps(axes, tracked | from_arm)
        axes = clean(axes, ROT_SMOOTH)

    present = ~long_gaps(valid, win(SHORT_GAP))
    pos = np.column_stack([smooth(xy, win(POS_SMOOTH)), z])
    return {"pos": pos, "axes": axes, "shape": shape, "up": present & (pos[:, 1] > ACTIVE_Y), "tracked": good, "knuckle": knuckle}


def performance(a: int, b: int, hands: list[dict], repeats: int, fps: float, times: np.ndarray) -> tuple[int, int, str]:
    """Picks one performance of the sign from frames a..b; returns (first frame, last frame, note).

    The signer may perform it `repeats` times, pausing in its end pose each time: the first is kept unless a
    later one had the hands clearly better tracked, and only the start of that pause is kept. The performance
    starts at the first pose a hand holds; what comes before is the signer getting there from rest, which the
    avatar does its own way."""

    def frames(seconds: float) -> int:
        return max(1, int(round(seconds * fps)))

    pad = frames(ACTIVE_PAD)

    def holds_in(points: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
        # Frame numbers are relative to a. A hold the range opens in is the pose before the sign.
        return [h for h in find_holds(points[a : b + 1], HOLD_MOVE, frames(HOLD_WINDOW), frames(MIN_HOLD)) if h[0] > pad]

    together = np.concatenate([h["pos"][:, :2] for h in hands], axis=1)
    holds = holds_in(together)
    note = ""
    # Each part: (first frame, frame its end pose is reached, last frame kept).
    if repeats <= 1:
        # Performed once: it ends where the hands set off back to rest, shortly into the end pose if they hold one.
        b = return_start(a, b, hands, fps)
        holds = [h for h in holds if a + h[0] < b]
        ends_held = holds and a + holds[-1][1] >= b - pad
        parts = [(a, a + holds[-1][0], min(b, a + holds[-1][0] + frames(END_HOLD_KEEP))) if ends_held else (a, b, b)]
    else:
        parts = [(a, a + holds[-1][0] if holds else b, b)]
    if repeats > 1:
        ends = repeat_ends(together[a : b + 1], holds, repeats)
        if ends is None and len(holds) > repeats:  # the last hold may be the hands back at rest
            holds = holds[:-1]
            ends = repeat_ends(together[a : b + 1], holds, repeats)
        if ends is None:
            note = f"\n  WARNING: can't tell the {repeats} performances apart, kept the whole clip; trim it with start/end in the manifest"
        else:
            parts, start = [], a
            for i in ends:
                arrive, depart, _ = holds[i]
                parts.append((start, a + arrive, a + min(arrive + frames(HOLD_KEEP), depart)))
                start = a + max(arrive, depart - pad)
            tracked = np.mean([h["tracked"] for h in hands], axis=0)
            scores = [tracked[lo : hi + 1].mean() - (0 if k == 0 else BETTER_TRACKING_MARGIN) for k, (lo, _, hi) in enumerate(parts)]
            spans = ", ".join(f"{times[lo]:.2f}-{times[hi]:.2f}s" for lo, _, hi in parts)
            note = f", performed {repeats}x ({spans}): kept #{int(np.argmax(scores)) + 1}"
            parts = [parts[0], parts[int(np.argmax(scores))]]
    first, kept = parts[0], parts[-1]

    def held_poses(hand: dict, part: tuple[int, int, int]) -> list[tuple[int, int, np.ndarray]]:
        """Poses this hand holds after the part has got going and before its end pose, somewhere other than
        where it ends (one hand often settles into the end pose before the other)."""
        ends_at = hand["pos"][part[2], :2]
        return [
            h
            for h in holds_in(hand["pos"][:, :2])
            if part[0] + pad < a + h[0] < part[1] - pad and np.linalg.norm(h[2] - ends_at) >= START_AWAY
        ]

    # The sign's first pose: the earliest one any hand holds in the first performance, and the same pose in a later one.
    opening = min(((held[0], hand) for hand in hands if (held := held_poses(hand, first))), key=lambda x: x[0][0], default=None)
    if opening is not None:
        hold, hand = opening
        if kept is not first:
            later = held_poses(hand, kept)
            hold = min(later, key=lambda h: float(np.linalg.norm(h[2] - hold[2]))) if later else None
        if hold is not None:
            return max(kept[0], a + hold[0] - frames(START_LEAD)), kept[2], note
    return kept[0], kept[2], note


def rest_pose(hand: dict, fps: float) -> np.ndarray:
    """Where the hand is as the clip opens: the signer's own rest pose."""
    return np.median(hand["pos"][: max(1, int(round(REST_SECONDS * fps))), :2], axis=0)


def resting(hand: dict, others: list[dict], a: int, b: int, fps: float) -> bool:
    """True if this hand takes no part in the sign: from when the first hand leaves rest until the last is back,
    it nearly always stays where it rested or hangs below that (many signers rest their hands at the belly and
    let the idle one drop or stay there)."""
    away = np.zeros(len(hand["pos"]))
    for h in [hand, *others]:
        away = np.maximum(away, np.linalg.norm(h["pos"][:, :2] - rest_pose(h, fps), axis=1))
    busy = np.flatnonzero(away[a : b + 1] >= REST_RADIUS)
    if not len(busy):
        return False
    span = slice(a + busy[0], a + busy[-1] + 1)
    rest = rest_pose(hand, fps)
    pos = hand["pos"][span, :2]
    idle = (np.linalg.norm(pos - rest, axis=1) < NEAR_REST) | (pos[:, 1] < rest[1] - BELOW_REST)
    return bool(idle.mean() >= IDLE_SHARE)


def trim_rest(a: int, b: int, hands: list[dict], fps: float) -> tuple[int, int]:
    """Drops the start and end of frames a..b where the hands are in (or back at) the pose the clip opens with:
    the signer's own rest pose, which the avatar replaces with its own. At the start it also drops the first
    part of the move away from it."""
    n = len(hands[0]["pos"])
    away = np.zeros(n)  # how far the furthest hand is from where it rested
    started = np.zeros(n, bool)
    for h in hands:
        d = np.linalg.norm(h["pos"][:, :2] - rest_pose(h, fps), axis=1)
        away = np.maximum(away, d)
        # A hand that never goes far (a sign on the chest, rest at the belly) has started halfway there.
        # One that has dropped below where it rested is still getting ready.
        rest = rest_pose(h, fps)
        started |= (d >= min(START_AWAY, 0.5 * d[a : b + 1].max())) & (h["pos"][:, 1] >= rest[1] - BELOW_REST)
    lo, hi = a, b
    while lo < hi and not started[lo]:
        lo += 1
    while hi > lo and away[hi] < REST_RADIUS:
        hi -= 1
    if (hi - lo) / fps < MIN_SIGN_SECONDS:
        return a, b
    return lo, min(b, hi + int(round(ACTIVE_PAD * fps)))


def return_start(a: int, b: int, hands: list[dict], fps: float) -> int:
    """For a clip that ends with the hands back where they rested at the start: the frame at which they set
    off back there for good. That is the start of the last stretch in which they keep moving without getting
    further from rest: the signer finishing, not the sign. Returns b if the clip doesn't end at rest."""
    closing = max(1, int(round(REST_SECONDS * fps)))
    n = len(hands[0]["pos"])
    away, speed = np.zeros(n), np.zeros(n)
    for h in hands:
        pos = h["pos"][:, :2]
        start, end = rest_pose(h, fps), np.median(pos[-closing:], axis=0)
        if np.linalg.norm(end - start) > END_NEAR or end[1] - start[1] > END_ABOVE:
            return b
        # Signers shuffle their hands as they settle, so near either rest pose counts as at rest.
        away = np.maximum(away, np.minimum(np.linalg.norm(pos - start, axis=1), np.linalg.norm(pos - end, axis=1)))
        speed = np.maximum(speed, np.linalg.norm(np.gradient(pos, axis=0), axis=1) * fps)
    leaving = np.gradient(away) * fps > LEAVING_SPEED
    hi = b
    while hi > a and away[hi] < NEAR_REST:
        hi -= 1
    while hi > a and speed[hi] > HOLD_MOVE / HOLD_WINDOW and not leaving[hi]:
        hi -= 1
    return hi if (hi - a) / fps >= MIN_SIGN_SECONDS else b


def rest_on_palm(top: dict, bottom: dict, weight: np.ndarray) -> None:
    """Applies a manifest hint that the `top` hand rests on the `bottom` hand's palm (a fist on a palm, say).
    One camera can't tell which of two overlapping hands is in front, or see that a palm faces up. While the
    hands overlap (`weight` 0..1 per frame) the bottom hand is laid palm up, fingers level and pointing away
    from the body in the direction the picture shows, and the top hand is stood on the middle of that palm.
    Where the hands are, how high, and when still come from the video."""
    n = len(weight)
    w = weight[:, None]
    if bottom["axes"] is None:
        bottom["axes"] = np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (n, 1))
    heading = bottom["axes"][:, 3]
    level = np.column_stack([heading, np.zeros(n), np.sqrt(np.maximum(0.2, 1 - heading**2))])
    level /= np.linalg.norm(level, axis=1, keepdims=True)
    palm_up = np.column_stack([-level[:, 2], np.zeros(n), level[:, 0], level])  # pinky-side axis, finger axis
    bottom["axes"] = bottom["axes"] + w * (palm_up - bottom["axes"])
    centre = bottom["pos"] + (-0.5 if bottom["knuckle"] else 0.5) * PALM * level
    spot = centre * MIRROR + [0.0, HEEL_ON_PALM, 0.0]  # in the top hand's own mirrored coordinates
    if top["knuckle"] and top["axes"] is not None:
        fingers = top["axes"][:, 3:]
        spot = spot + PALM * fingers / np.maximum(np.linalg.norm(fingers, axis=1, keepdims=True), 1e-9)
    top["pos"] = top["pos"] + w * (spot - top["pos"])


def parse_rests(value: object, gloss: str) -> tuple[str, str] | None:
    """Manifest hint "rests": "right on left" -> (top hand, bottom hand)."""
    if not value:
        return None
    words = str(value).lower().split()
    if len(words) == 3 and words[1] == "on" and {words[0], words[2]} == {"left", "right"}:
        return words[0], words[2]
    raise SystemExit(f'{gloss}: "rests" must be "right on left" or "left on right", not {value!r}')


def build_sign(gloss: str, frames: list[RawFrame], repeats: int = 1, rests: tuple[str, str] | None = None) -> dict | None:
    times = np.array([f.t for f in frames])
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 30.0
    body = body_track(frames, fps)
    if body is None:
        print(f"  {gloss}: signer not found in the video, skipped", file=sys.stderr)
        return None
    labels = label_sides(frames)
    assigned = [assign_hands(f, labels) for f in frames]
    # Both hands are the same size, so the longest palms the tracker reported are its real length.
    palms = [np.linalg.norm(h.world[MIDDLE_MCP] - h.world[0]) for a in assigned for h in a.values()]
    palm_length = float(np.percentile(palms, 90)) if palms else 0.0
    crowded = np.array([hands_overlap(f, a) for f, a in zip(frames, assigned)])
    per_hand = {}
    for side in ("left", "right"):
        track = hand_track(frames, side, [a.get(side) for a in assigned], body, fps, palm_length, crowded)
        if track:
            per_hand[side] = track
    if len(per_hand) == 2:
        # Hands that overlap in the picture are touching, so they are the same distance from the camera,
        # whatever the body tracker guessed for each.
        touching = smooth(crowded[:, None].astype(float), max(1, int(round(DEPTH_SMOOTH * fps))))[:, 0]
        shared = (per_hand["left"]["pos"][:, 2] + per_hand["right"]["pos"][:, 2]) / 2
        for h in per_hand.values():
            h["pos"][:, 2] += touching * (shared - h["pos"][:, 2])
        if rests:
            rest_on_palm(per_hand[rests[0]], per_hand[rests[1]], touching)

    up = np.zeros(len(times), bool)
    for h in per_hand.values():
        up |= h["up"]
    if not up.any():
        print(f"  {gloss}: hands never rise above rest, skipped", file=sys.stderr)
        return None
    pad = int(round(ACTIVE_PAD * fps))
    a = max(0, int(np.flatnonzero(up)[0]) - pad)
    b = min(len(times) - 1, int(np.flatnonzero(up)[-1]) + pad)
    used = [s for s, h in per_hand.items() if h["up"][a : b + 1].mean() >= MIN_ACTIVE_SHARE]
    if not used:
        print(f"  {gloss}: hands are barely raised, skipped", file=sys.stderr)
        return None
    signing = [s for s in used if not resting(per_hand[s], [per_hand[o] for o in used if o != s], a, b, fps)]
    idle = [s for s in used if s not in signing] if signing else []
    used = signing or used
    a, b = trim_rest(a, b, [per_hand[s] for s in used], fps)
    a, b, note = performance(a, b, [per_hand[s] for s in used], repeats, fps, times)
    relaxed = []
    for side in used:
        h = per_hand[side]
        held = relaxing_from(h["shape"][a : b + 1, :15], max(2, int(round(SHAPE_HOLD * fps)))) if h["shape"] is not None else None
        if held:
            # Keep the handshape the sign had; what follows is the signer's fingers going loose.
            h["shape"][a + held[1] :] = np.median(h["shape"][a + held[0] : a + held[1] + 1], axis=0)
            h["shape"] = smooth(h["shape"], max(1, int(round(0.1 * fps))))
            relaxed.append(side)
    if relaxed:
        note += f", fingers going loose at the end ignored ({', '.join(relaxed)})"
    if idle:
        note += f", {' and '.join(idle)} hand only rests: left out"
    if rests and len(per_hand) == 2:
        note += f", {rests[0]} hand placed on the {rests[1]} palm (manifest)"
    t0, t1 = float(times[a]), float(times[b])

    count = max(2, int(round((t1 - t0) * KEYFRAME_FPS)) + 1)
    key_times = np.linspace(t0, t1, count)

    def at_keys(values: np.ndarray) -> np.ndarray:
        return np.stack([np.interp(key_times, times, values[:, c]) for c in range(values.shape[1])], axis=1)

    keyframes: list[dict] = [{"t": round(float((t - t0) / (t1 - t0)), 3)} for t in key_times]
    for side in used:
        h = per_hand[side]
        pos = at_keys(h["pos"])
        axes = at_keys(h["axes"]) if h["axes"] is not None else None
        shape = at_keys(h["shape"]) if h["shape"] is not None else None
        for k, kf in enumerate(keyframes):
            pose: dict = {"pos": [round(float(v), 3) for v in pos[k]]}
            if h["knuckle"]:
                pose["at"] = "knuckle"
            pose["rot"] = [round(v, 1) for v in euler_xyz_deg(orthonormal(axes[k, :3], axes[k, 3:]))] if axes is not None else [0, 0, 0]
            pose["shape"] = shape_json(clear_thumb(shape[k, :15], shape[k, 15])) if shape is not None else "relaxed"
            kf[side] = pose
    tracked = ", ".join(f"{s} {per_hand[s]['tracked'][a : b + 1].mean():.0%}" for s in used)
    print(f"  {gloss}: {t0:.2f}-{t1:.2f}s of the clip, {len(keyframes)} keyframes, hand reliably tracked in 3D: {tracked}{note}", file=sys.stderr)
    return {"gloss": gloss, "duration": round(t1 - t0, 3), "source": {"start": round(t0, 3), "end": round(t1, 3)}, "keyframes": keyframes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=SIGNS_DIR / "manifest.json")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gloss", nargs="*", help="only these glosses (others already in --out are kept)")
    ap.add_argument(
        "--mirror",
        action="store_true",
        help='the videos are mirrored (selfie view): flip them first. Same as "mirrored": true in the manifest',
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=2,
        help='how many times the signer performs each sign in a clip (default 2); the avatar keeps one. '
        'The manifest can override it with "repeats", for all clips or one',
    )
    args = ap.parse_args()

    if not args.manifest.exists():
        raise SystemExit(f"no manifest at {args.manifest}; see web/public/signs/README.md")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    clips = {k.strip().upper(): v for k, v in manifest.get("clips", {}).items() if isinstance(v, dict) and v.get("src")}
    mirror = args.mirror or manifest.get("mirrored") is True
    wanted = {g.upper() for g in args.gloss} if args.gloss else set(clips)
    unknown = wanted - set(clips)
    if unknown:
        raise SystemExit(f"not in the manifest: {', '.join(sorted(unknown))}")

    signs: dict[str, dict] = {}
    if args.out.exists():
        signs = {s["gloss"]: s for s in json.loads(args.out.read_text(encoding="utf-8")).get("signs", [])}
    models = ensure_models()
    base = args.manifest.parent
    for gloss in sorted(wanted):
        clip = clips[gloss]
        video = base / clip["src"]
        print(f"{gloss} <- {video.relative_to(ROOT) if video.is_relative_to(ROOT) else video}", file=sys.stderr)
        frames = track_clip(video, float(clip.get("start") or 0), clip.get("end"), mirror, models)
        sign = build_sign(
            gloss, frames, int(clip.get("repeats") or manifest.get("repeats") or args.repeats), parse_rests(clip.get("rests"), gloss)
        )
        if sign:
            signs[gloss] = sign

    out = {
        "note": "Generated by tools/extract_avatar_signs.py from signer videos. Approximate: verify with a KSL signer.",
        "signer": manifest.get("signer", ""),
        "signs": [signs[g] for g in sorted(signs)],
    }
    args.out.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {len(signs)} sign(s) to {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
