"""Pure maths for turning tracked body/hand landmarks into avatar sign data (web/src/types.ts).

Input points are in "model space": metres, x toward the signer's LEFT, y up, z toward the camera
(MediaPipe world landmarks with y and z negated, video not mirrored). Output is signer space, mirrored
per hand: x > 0 toward that hand's own side, y height (shoulders at 1.42), z forward from the shoulders.
Hand positions are measured in the image, relative to the signer's shoulders and face (signer_xy).
Both hands are expressed as if they were the left hand (the right hand is mirrored), which is how the
avatar solves them.
"""

from __future__ import annotations

import math

import numpy as np

SHOULDER_HALF_WIDTH = 0.19
HEAD_HALF_WIDTH = 0.1  # ear to ear, halved
REST_Y, SHOULDER_Y, CHIN_Y, EYES_Y = 0.92, 1.42, 1.53, 1.67  # anchors the avatar maps onto its own body
ARM_PER_SHOULDER_WIDTH = 1.55  # shoulder-to-wrist length of a person, in shoulder widths
CHIN_BELOW_MOUTH = 0.65  # chin is this far below the mouth, as a fraction of eyes-to-mouth
FINGER_BEND = (1.55, 1.7, 1.2)  # radians at curl 1, per joint (matches web/src/vrmAvatar.ts)
THUMB_YAW_MIN, THUMB_YAW_MAX, THUMB_TUCK_YAW, THUMB_TUCK_DIP = 0.35, 1.45, 1.1, 0.7
SPREAD_REST, SPREAD_FULL = 0.15, 0.44
PINCH_GAP = 0.2  # thumb tip to index tip, in palm lengths: closer than this is a pinch, twice this is clearly apart
THUMB_CLEAR = 0.5  # how far out the avatar's thumb is held to stay clear of curled fingers
# Handshapes, compared by the thumb and how bent each finger is (0..1): a hand changing by less than
# SHAPE_STEADY over a short moment is holding a shape; two shapes within SHAPE_SAME are the same one;
# a change of SHAPE_CHANGED or more is a deliberate new handshape rather than the hand relaxing.
SHAPE_STEADY, SHAPE_SAME, SHAPE_CHANGED = 0.08, 0.15, 0.5
# MediaPipe never reports fully straight or fully bent fingers: measured knuckle/middle curls of about 0.15
# (flat hand) to 0.85 (fist) are stretched to 0..1. Fingertip joints are too noisy to measure and can't bend
# on their own anyway, so they follow the middle joint.
CURL_FLAT, CURL_FIST, TIP_FOLLOWS_MIDDLE = 0.15, 0.85, 0.8

# MediaPipe hand landmark indices.
WRIST, THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 0, 1, 2, 3, 4
FINGER_BASES = (5, 9, 13, 17)  # index, middle, ring, pinky MCPs; each followed by PIP, DIP, TIP
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17

MIRROR = np.array([-1.0, 1.0, 1.0])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(min(hi, max(lo, v)))


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.acos(_clamp(float(np.dot(_unit(a), _unit(b))), -1.0, 1.0))


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees between two vectors."""
    return math.degrees(_angle(a, b))


def yaw_correction(left_shoulder: np.ndarray, right_shoulder: np.ndarray, limit_deg: float = 35) -> np.ndarray:
    """Rotation about y that turns the body square to the camera (shoulder line along +x)."""
    v = left_shoulder - right_shoulder
    phi = _clamp(math.atan2(v[2], v[0]), -math.radians(limit_deg), math.radians(limit_deg))
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def hand_basis(wrist: np.ndarray, index_mcp: np.ndarray, pinky_mcp: np.ndarray, middle_mcp: np.ndarray | None = None):
    """Hand frame of a LEFT hand: x toward the pinky side, y along the fingers, z out of the palm."""
    knuckles = middle_mcp if middle_mcp is not None else (index_mcp + pinky_mcp) / 2
    y = _unit(knuckles - wrist)
    x0 = pinky_mcp - index_mcp
    x = _unit(x0 - np.dot(x0, y) * y)
    return x, y, np.cross(x, y)


def orthonormal(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Rotation matrix (columns x, y, z) from two roughly perpendicular axes."""
    y = _unit(y)
    x = _unit(x - np.dot(x, y) * y)
    return np.column_stack([x, y, np.cross(x, y)])


def euler_xyz_deg(m: np.ndarray) -> list[float]:
    """Matrix -> XYZ Euler angles in degrees, matching three.js Euler.setFromRotationMatrix(m, 'XYZ')."""
    m13 = _clamp(float(m[0, 2]), -1.0, 1.0)
    ry = math.asin(m13)
    if abs(m13) < 0.9999999:
        rx = math.atan2(-m[1, 2], m[2, 2])
        rz = math.atan2(-m[0, 1], m[0, 0])
    else:
        rx = math.atan2(m[2, 1], m[1, 1])
        rz = 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def hand_shape(points: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """21 LEFT-hand landmarks + hand frame -> [thumb, thumbOut, spread, 12 finger curls (knuckle, middle, tip) x4]."""
    curls: list[float] = []
    sideways: list[float] = []
    for base in FINGER_BASES:
        mcp, pip, dip, _tip = points[base : base + 4]
        d1, d2 = pip - mcp, dip - pip
        knuckle = math.atan2(float(np.dot(d1, z)), float(np.dot(d1, y)))
        k = _clamp((knuckle / FINGER_BEND[0] - CURL_FLAT) / (CURL_FIST - CURL_FLAT))
        m = _clamp((_angle(d1, d2) / FINGER_BEND[1] - CURL_FLAT) / (CURL_FIST - CURL_FLAT))
        # Seen knuckles-on, a fist's knuckle bend points at the camera and is under-read, which leaves the
        # fingers hooked over an upright palm. A finger bent hard at the middle joint and already partly at
        # the knuckle is closing into a fist: finish closing it.
        k += (1 - k) * _clamp((m - 0.7) / 0.3) * _clamp((k - 0.25) / 0.25)
        curls += [k, m, TIP_FOLLOWS_MIDDLE * m]
        sideways.append(math.atan2(float(np.dot(d1, x)), float(np.dot(d1, y))))
    # Sideways angles mean nothing once the fingers fold toward the palm, so spread fades out as they curl.
    # (Crossed fingers, a negative spread, can't be told apart from tracking noise and are not captured.)
    folded = max(curls[0], curls[9])
    spread = _clamp((sideways[3] - sideways[0] - SPREAD_REST) / SPREAD_FULL) * _clamp((0.6 - folded) / 0.3)

    # The avatar points its thumb at yaw = lerp(MIN, MAX, thumbOut) - TUCK_YAW * thumb (from the fingers
    # toward the thumb side) and dip = TUCK_DIP * thumb (toward the palm); invert that.
    tv = points[THUMB_IP] - points[THUMB_CMC]
    yaw = math.atan2(float(np.dot(tv, -x)), float(np.dot(tv, y)))
    dip = math.atan2(float(np.dot(tv, z)), math.hypot(float(np.dot(tv, x)), float(np.dot(tv, y))))
    thumb = max(_clamp(dip / THUMB_TUCK_DIP), _clamp((THUMB_YAW_MIN - yaw) / THUMB_TUCK_YAW))
    thumb_out = _clamp((yaw - THUMB_YAW_MIN + THUMB_TUCK_YAW * thumb) / (THUMB_YAW_MAX - THUMB_YAW_MIN))
    return np.array([thumb, thumb_out, spread, *curls])


def thumb_gap(points: np.ndarray) -> float:
    """Thumb tip to index fingertip, in palm lengths (21 hand landmarks)."""
    palm = float(np.linalg.norm(points[MIDDLE_MCP] - points[WRIST])) or 1.0
    return float(np.linalg.norm(points[THUMB_TIP] - points[FINGER_BASES[0] + 3])) / palm


def clear_thumb(shape: np.ndarray, gap: float) -> np.ndarray:
    """The avatar's thumb and fingers are driven by a few numbers each, and a thumb lying along a curling
    index finger ends up touching it: a pinch the signer never made. If the signer's thumb tip was clear of
    the index tip (`gap`, see thumb_gap), hold the avatar's thumb clear too, the more so the more the nearby
    fingers curl. Not for fists, where the thumb rests on or beside the folded fingers."""
    out = shape.copy()
    if np.mean(shape[3::3]) < 0.5:
        apart = _clamp((gap - PINCH_GAP) / PINCH_GAP)
        curling = _clamp((max(shape[4], shape[7]) - 0.15) / 0.25)
        out[1] = max(out[1], THUMB_CLEAR * apart * curling)
    return out


def relaxing_from(shapes: np.ndarray, steady_frames: int) -> tuple[int, int] | None:
    """Signers let their fingers go loose as they finish a sign. That is not part of the sign, and copied
    onto the avatar it reads as a new handshape. Given a hand's shapes through one performance, returns the
    frames (first, last) of the last handshape it held steady if all that follows is a slight change, i.e. the
    hand relaxing; the caller keeps that handshape to the end. None if the hand ends in a handshape it held all
    along, or one that is clearly different (a deliberate change, such as closing into a fist)."""
    # Per hand: thumb, thumb out, and how bent each finger is.
    bend = np.column_stack([shapes[:, 0], shapes[:, 1], *[(shapes[:, 3 + 3 * f] + shapes[:, 4 + 3 * f]) / 2 for f in range(4)]])
    n = len(bend)
    half = max(1, steady_frames // 2)
    idx = np.arange(n)
    steady = np.abs(bend[np.minimum(idx + half, n - 1)] - bend[np.maximum(idx - half, 0)]).max(axis=1) < SHAPE_STEADY
    stretches: list[tuple[int, int]] = []
    start = None
    for i, ok in enumerate(np.append(steady, False)):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= steady_frames:
                stretches.append((start, i - 1))
            start = None
    for lo, hi in reversed(stretches):
        change = float(np.abs(np.median(bend[lo : hi + 1], axis=0) - bend[-1]).max())
        if change >= SHAPE_CHANGED:
            return None
        if change > SHAPE_SAME:
            return lo, hi
    return None


def spread_seen(points: np.ndarray) -> float:
    """Finger spread (0..1) judged from the picture alone: the angle between the index and pinky fingers.
    `points` are the 21 hand landmarks in the image plane."""
    index, pinky = points[8] - points[5], points[20] - points[17]
    if not index.any() or not pinky.any():
        return 0.0
    return _clamp((_angle(index, pinky) - SPREAD_REST) / SPREAD_FULL)


def shape_json(v: np.ndarray) -> dict:
    r = lambda a: round(float(a), 2)  # noqa: E731
    return {
        "thumb": r(v[0]),
        "thumbOut": r(v[1]),
        "spread": r(v[2]),
        "fingers": [[r(v[3 + 3 * f + j]) for j in range(3)] for f in range(4)],
    }


def signer_xy(px: np.ndarray, mid: np.ndarray, half: float, chin_y: float, eyes_y: float, head_half: float) -> tuple[float, float]:
    """Image point (pixels, y down) -> signer space (x toward the image's right, y height), placed relative
    to the body in the same frame: shoulder midpoint `mid`, half shoulder width `half`, chin and eye heights,
    and half the head's width (ear to ear) `head_half`.

    Heights follow the face above the shoulders (a hand at the chin stays at the chin) and arm length below.
    Sideways, points beside the body are measured in shoulder widths, but from the chin up they are measured
    against the head, so a hand beside the head stays beside it on an avatar with a bigger or smaller head."""
    side = px[0] - mid[0]
    x = side / half * SHOULDER_HALF_WIDTH
    up = mid[1] - px[1]
    chin, eyes = mid[1] - chin_y, mid[1] - eyes_y
    if up <= 0 or chin <= 0 or eyes <= chin:
        arm = 0.98 * ARM_PER_SHOULDER_WIDTH * 2 * half  # the avatar's hand rests at 98% of its arm length
        return x, SHOULDER_Y + up / arm * (SHOULDER_Y - REST_Y)
    y = SHOULDER_Y + up / chin * (CHIN_Y - SHOULDER_Y) if up <= chin else CHIN_Y + (up - chin) / (eyes - chin) * (EYES_Y - CHIN_Y)
    out = abs(side) - head_half  # how far outside the head
    by_head = HEAD_HALF_WIDTH * abs(side) / head_half if out <= 0 else HEAD_HALF_WIDTH + out / half * SHOULDER_HALF_WIDTH
    near_head = _clamp((y - SHOULDER_Y) / (CHIN_Y - SHOULDER_Y))
    return x + near_head * (math.copysign(by_head, side) - x), y


def fill_gaps(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linearly interpolates rows where valid is False (holds the nearest value at the ends)."""
    if valid.all() or not valid.any():
        return values.copy()
    idx = np.arange(len(values))
    out = values.copy()
    for c in range(values.shape[1]):
        out[~valid, c] = np.interp(idx[~valid], idx[valid], values[valid, c])
    return out


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average along axis 0, edges padded with the end values."""
    if window <= 1:
        return values.copy()
    half = window // 2
    padded = np.concatenate([np.repeat(values[:1], half, 0), values, np.repeat(values[-1:], half, 0)])
    kernel = np.ones(2 * half + 1) / (2 * half + 1)
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(values.shape[1])], axis=1)


def median_filter(values: np.ndarray, window: int) -> np.ndarray:
    """Centred sliding median along axis 0 (edges padded): removes glitches shorter than half the window."""
    if window <= 2:
        return values.copy()
    half = window // 2
    padded = np.concatenate([np.repeat(values[:1], half, 0), values, np.repeat(values[-1:], half, 0)])
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0), axis=-1)


def steady_reading(axes: np.ndarray, mask: np.ndarray, min_frames: int, max_angle: float = 35, share: float = 0.75) -> np.ndarray:
    """Which of the masked frames show a hand held the same way as the frames just around them. `axes` rows
    are the hand's pinky-side axis then its finger axis. A tracker that is mixing two overlapping hands up
    gives readings that jump about; a hand that is really turning does so gradually. A frame is accepted if,
    among the masked frames within `min_frames` of it, there are at least `min_frames`, `share` of them are
    within `max_angle` degrees of their typical finger direction and palm facing, and it is one of those."""
    out = np.zeros(len(mask), bool)
    idx = np.flatnonzero(mask)
    limit = math.radians(max_angle)
    facing = np.cross(axes[:, :3], axes[:, 3:])
    for i in idx:
        near = idx[np.abs(idx - i) <= min_frames]
        if len(near) < min_frames:
            continue
        fingers, palms = _unit(np.median(axes[near, 3:], axis=0)), _unit(np.median(facing[near], axis=0))
        agree = np.array([_angle(axes[j, 3:], fingers) <= limit and _angle(facing[j], palms) <= limit for j in near])
        out[i] = bool(agree[near == i][0] and agree.mean() >= share)
    return out


def long_gaps(valid: np.ndarray, longer_than: int) -> np.ndarray:
    """True for frames inside a run of invalid frames longer than `longer_than`."""
    out = np.zeros(len(valid), bool)
    start = None
    for i, ok in enumerate(np.append(valid, True)):
        if not ok and start is None:
            start = i
        elif ok and start is not None:
            if i - start > longer_than:
                out[start:i] = True
            start = None
    return out


def find_holds(points: np.ndarray, still: float, window: int, min_frames: int) -> list[tuple[int, int, np.ndarray]]:
    """Stretches where the pose barely changes: it moves less than `still` across `window` frames, for at least
    `min_frames`. Returns (first frame, last frame, pose) per hold; back-to-back holds in the same pose are merged."""
    n = len(points)
    half = max(1, window // 2)
    idx = np.arange(n)
    quiet = np.linalg.norm(points[np.minimum(idx + half, n - 1)] - points[np.maximum(idx - half, 0)], axis=1) < still
    holds: list[tuple[int, int, np.ndarray]] = []
    start = None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if i - start >= min_frames:
                pose = np.median(points[start:i], axis=0)
                if holds and np.linalg.norm(pose - holds[-1][2]) < 2 * still:
                    first = holds.pop()[0]
                    pose = np.median(points[first:i], axis=0)
                    holds.append((first, i - 1, pose))
                else:
                    holds.append((start, i - 1, pose))
            start = None
    return holds


def repeat_ends(points: np.ndarray, holds: list[tuple[int, int, np.ndarray]], repeats: int) -> list[int] | None:
    """A motion performed `repeats` times, each performance ending in the same held pose (the signer pauses
    there before going again). Returns the indices of the holds that end each performance, or None if they
    can't be told. Timing is ignored, so performances may differ in speed and in how long poses are held."""
    if len(holds) < repeats:
        return None
    final = holds[-1][2]
    reach = float(np.linalg.norm(points - final, axis=1).max())
    near = sorted((float(np.linalg.norm(h[2] - final)), i) for i, h in enumerate(holds[:-1]))
    near = [(d, i) for d, i in near if d <= 0.5 * reach]
    if len(near) < repeats - 1:
        return None
    return sorted(i for _, i in near[: repeats - 1]) + [len(holds) - 1]
