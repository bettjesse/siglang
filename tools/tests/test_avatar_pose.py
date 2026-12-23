import math

import numpy as np
import pytest

from avatar_pose import (
    clear_thumb,
    euler_xyz_deg,
    fill_gaps,
    find_holds,
    hand_basis,
    hand_shape,
    median_filter,
    orthonormal,
    relaxing_from,
    repeat_ends,
    signer_xy,
    steady_reading,
    thumb_gap,
)
from extract_avatar_signs import PALM, RawFrame, RawHand, assign_hands, hands_overlap, parse_rests, rest_on_palm, resting, return_start

SEGMENTS = (0.04, 0.025, 0.02)
MCP_X = (-0.025, 0.0, 0.015, 0.03)  # index .. pinky; x is toward the pinky


def left_hand(bends=(0.0, 0.0, 0.0), thumb_dir=(-0.6, 0.8, 0.0)) -> np.ndarray:
    """21 landmarks of a left hand in its own frame (x pinky side, y fingers, z out of the palm)."""
    pts = np.zeros((21, 3))
    pts[1] = [-0.025, 0.02, 0]
    d = np.array(thumb_dir) / np.linalg.norm(thumb_dir)
    for i in range(2, 5):
        pts[i] = pts[i - 1] + 0.03 * d
    for f, x in enumerate(MCP_X):
        base = 5 + 4 * f
        pts[base] = [x, 0.09, 0]
        phi = 0.0
        for j, length in enumerate(SEGMENTS):
            phi += bends[j]
            pts[base + j + 1] = pts[base + j] + length * np.array([0, math.cos(phi), math.sin(phi)])
    return pts


def rotate(pts: np.ndarray, m: np.ndarray, at=(0.0, 0.0, 0.0)) -> np.ndarray:
    return pts @ m.T + np.array(at)


def shape_of(pts: np.ndarray) -> np.ndarray:
    x, y, z = hand_basis(pts[0], pts[5], pts[17], pts[9])
    return hand_shape(pts, x, y, z)


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def test_hand_orientation_matches_avatar_euler_convention():
    upright = left_hand()
    x, y, _ = hand_basis(upright[0], upright[5], upright[17], upright[9])
    assert euler_xyz_deg(orthonormal(x, y)) == pytest.approx([0, 0, 0], abs=1e-6)

    # Fingers forward, palm down is [90, 0, 0] in web/src/lexicon.ts (FWD_DOWN).
    forward = rotate(upright, rot_x(90), at=(0.2, 1.2, 0.3))
    x, y, _ = hand_basis(forward[0], forward[5], forward[17], forward[9])
    assert euler_xyz_deg(orthonormal(x, y)) == pytest.approx([90, 0, 0], abs=1e-6)


def test_finger_curls_are_measured_in_the_hand_frame():
    turn = rot_y(70) @ rot_x(-40)
    flat = shape_of(rotate(left_hand(bends=(0.1, 0.1, 0.1)), turn))
    fist = shape_of(rotate(left_hand(bends=(1.4, 1.5, 1.2)), turn))
    assert flat[3:] == pytest.approx(np.zeros(12), abs=0.02)
    assert fist[3:] == pytest.approx([1, 1, 0.8] * 4, abs=0.02)  # fingertips follow the middle joint


def test_a_fist_seen_knuckles_on_is_closed_but_a_hooked_finger_is_left_alone():
    half_read = shape_of(left_hand(bends=(0.75, 1.5, 1.2)))  # middle joints shut, knuckles read as half bent
    assert half_read[3::3] == pytest.approx(np.ones(4), abs=0.05)
    hooked = shape_of(left_hand(bends=(0.25, 1.5, 1.2)))  # knuckles straight: fingers hooked, not a fist
    assert hooked[3::3] == pytest.approx(np.zeros(4), abs=0.05)


def test_thumb_alongside_vs_out():
    assert shape_of(left_hand(thumb_dir=(-1, 0, 0)))[1] == pytest.approx(1, abs=0.05)  # perpendicular: thumbOut 1
    tucked = shape_of(left_hand(thumb_dir=(1, 0.3, 0.6)))  # across and into the palm
    assert tucked[0] > 0.8 and tucked[1] < 0.2


def test_thumb_stays_clear_of_curled_fingers_unless_the_signer_pinches():
    cleared = lambda pts: clear_thumb(shape_of(pts), thumb_gap(pts))[1]  # noqa: E731
    relaxed = left_hand(bends=(0.3, 0.9, 0.7), thumb_dir=(0, 1, 0))  # fingers curling, thumb lying along the index
    assert thumb_gap(relaxed) > 0.4  # the tips are well apart
    assert shape_of(relaxed)[1] < 0.1 and cleared(relaxed) >= 0.45  # so the avatar's thumb is held out of the way
    pinch = relaxed.copy()
    pinch[4] = pinch[8] + [0.005, 0, 0]  # thumb tip on the index tip
    assert cleared(pinch) < 0.1
    assert cleared(left_hand(thumb_dir=(0, 1, 0))) < 0.1  # straight fingers: nothing for the thumb to bump into
    assert cleared(left_hand(bends=(1.4, 1.5, 1.2), thumb_dir=(0, 1, 0))) < 0.1  # a fist


def _shapes(*steps):
    """Shape rows from (frames, index-finger bend, other fingers' bend) steps, moving linearly between them."""
    rows, prev = [], None
    for frames, index, others in steps:
        target = np.array([0.0, 0.0, 0.0, index, index, index, *[others] * 9])
        start = target if prev is None else prev
        rows += [start + (target - start) * (i + 1) / frames for i in range(frames)]
        prev = target
    return np.array(rows)


def test_fingers_going_loose_at_the_end_are_told_from_a_new_handshape():
    flat_then_loose = _shapes((40, 0, 0), (20, 0.4, 0.1), (20, 0.4, 0.1))  # one finger curls a little, late
    lo, hi = relaxing_from(flat_then_loose, steady_frames=12)
    assert lo == 0 and 34 <= hi <= 41  # keep the flat hand it held until then
    assert relaxing_from(_shapes((40, 0, 0), (20, 1, 1), (20, 1, 1)), steady_frames=12) is None  # closes into a fist
    assert relaxing_from(_shapes((80, 0, 0)), steady_frames=12) is None  # never changes
    # A fist that then loosens slightly keeps the fist, not the open hand before it.
    lo, hi = relaxing_from(_shapes((30, 0, 0), (15, 1, 1), (30, 1, 1), (15, 0.7, 0.8), (15, 0.7, 0.8)), steady_frames=12)
    assert 40 <= lo <= 52 and 68 <= hi <= 76


def test_signer_xy_places_points_relative_to_the_body_in_the_picture():
    # Shoulders 200 px apart at y=400, chin at y=340, eyes at y=250 (image y grows downwards), ears 80 px apart.
    body = dict(mid=np.array([300.0, 400.0]), half=100.0, chin_y=340.0, eyes_y=250.0, head_half=40.0)
    assert signer_xy(np.array([400.0, 400.0]), **body) == pytest.approx((0.19, 1.42))  # on a shoulder
    assert signer_xy(np.array([300.0, 340.0]), **body) == pytest.approx((0, 1.53))  # at the chin
    assert signer_xy(np.array([300.0, 250.0]), **body) == pytest.approx((0, 1.67))  # at the eyes
    assert signer_xy(np.array([300.0, 370.0]), **body)[1] == pytest.approx(1.475)  # halfway up to the chin
    # Below the shoulders height follows arm length: 98% of an arm (1.55 shoulder widths) down is the rest height.
    assert signer_xy(np.array([300.0, 400 + 0.98 * 1.55 * 200]), **body)[1] == pytest.approx(0.92)
    # Beside the head, sideways position is measured against the head: on an ear, then 50 px outside it.
    assert signer_xy(np.array([340.0, 250.0]), **body)[0] == pytest.approx(0.1)
    assert signer_xy(np.array([250.0, 250.0]), **body)[0] == pytest.approx(-(0.1 + 10 / 100 * 0.19))
    # Halfway between shoulders and chin it is halfway between the two measures.
    assert signer_xy(np.array([340.0, 370.0]), **body)[0] == pytest.approx((40 / 100 * 0.19 + 0.1) / 2)


def test_fill_gaps_interpolates_missing_frames():
    values = np.array([[0.0], [9.0], [9.0], [3.0]])
    filled = fill_gaps(values, np.array([True, False, False, True]))
    assert filled[:, 0] == pytest.approx([0, 1, 2, 3])


def test_median_filter_drops_a_short_glitch():
    values = np.array([[1.0], [1.0], [1.0], [-1.0], [1.0], [1.0], [1.0]])
    assert median_filter(values, 5)[:, 0] == pytest.approx(np.ones(7))


def _move(a, b, frames):
    return np.linspace(a, b, frames, endpoint=False)


def test_repeats_are_split_at_the_recurring_end_pose_whatever_the_timing():
    rest, start, end = np.array([0.2, 0.9]), np.array([0.0, 1.5]), np.array([0.1, 1.2])
    hold = lambda pose, frames: np.repeat([pose], frames, axis=0)  # noqa: E731
    points = np.concatenate([
        _move(rest, start, 20), hold(start, 15), _move(start, end, 15), hold(end, 20),  # first performance
        _move(end, start, 10), hold(start, 45), _move(start, end + 0.04, 30), hold(end + 0.04, 30),  # slower second one
    ])
    holds = find_holds(points, still=0.03, window=6, min_frames=8)
    assert [h[0] for h in holds] == pytest.approx([20, 50, 80, 155], abs=4)
    assert repeat_ends(points, holds, 2) == [1, 3]  # ends at the first `end` hold, not at either `start` hold
    assert repeat_ends(points, holds[:1], 2) is None


def _frame(hands, wrists=((400.0, 500.0), (200.0, 500.0))):
    pose = np.zeros((33, 2))
    pose[15], pose[16] = wrists  # left, right wrist
    return RawFrame(0.0, (600, 800), pose, np.zeros((33, 3)), np.ones(33), np.ones(33), hands)


def _hand(wrist, label, score=0.95, size=60.0):
    px = np.array(wrist) + np.linspace(0, size, 21)[:, None] * [0.5, -1.0]
    return RawHand(px, np.zeros((21, 3)), label, score)


def test_a_hand_confidently_labelled_as_the_other_one_is_not_matched():
    labels = {"Left": "left", "Right": "right"}
    right_on_left_wrist = _hand((390, 500), "Right")
    assert assign_hands(_frame([right_on_left_wrist]), labels) == {}
    assert assign_hands(_frame([right_on_left_wrist]), {}) == {"left": right_on_left_wrist}  # labels unknown: nearest wrist
    unsure = _hand((390, 500), "Right", score=0.6)
    assert assign_hands(_frame([unsure]), labels) == {"left": unsure}


def test_overlapping_or_merged_hands_are_flagged():
    left, right = _hand((400, 500), "Left"), _hand((200, 500), "Right")
    assert not hands_overlap(_frame([left, right]), {"left": left, "right": right})
    on_top = RawHand(left.px + [10.0, 5.0], left.world, "Right", 0.9)
    assert hands_overlap(_frame([left, on_top]), {"left": left, "right": on_top})
    # Only one hand found, with the other wrist right on it: the tracker merged the two.
    assert hands_overlap(_frame([left], wrists=((400, 500), (405, 470))), {"left": left})
    assert not hands_overlap(_frame([left]), {"left": left})


def _path(*steps):
    """A hand's positions from (frames, x, y) steps, moving linearly from each to the next."""
    rows, prev = [], None
    for frames, x, y in steps:
        target = np.array([x, y, 0.2])
        start = target if prev is None else prev
        rows += [start + (target - start) * (i + 1) / frames for i in range(frames)]
        prev = target
    return {"pos": np.array(rows)}


def test_a_hand_that_only_rests_or_hangs_is_not_part_of_the_sign():
    fps = 25
    signing = _path((10, 0, 1.18), (8, 0.1, 1.5), (30, 0.1, 1.5), (8, 0, 1.18), (10, 0, 1.18))  # belly -> mouth -> belly
    stays = _path((10, 0, 1.18), (8, 0.04, 1.2), (30, 0.04, 1.2), (8, 0, 1.18), (10, 0, 1.18))  # shifts a little
    hangs = _path((10, 0, 1.18), (8, 0.05, 1.0), (30, 0.05, 1.0), (8, 0, 1.18), (10, 0, 1.18))  # drops to the side
    base = _path((10, 0, 1.18), (8, 0, 1.33), (30, 0, 1.33), (8, 0, 1.18), (10, 0, 1.18))  # held up as a base
    last = len(signing["pos"]) - 1
    assert resting(stays, [signing], 0, last, fps) and resting(hangs, [signing], 0, last, fps)
    assert not resting(signing, [stays], 0, last, fps) and not resting(base, [signing], 0, last, fps)


def test_the_sign_ends_where_the_hands_set_off_back_to_rest():
    fps = 25
    # Rest, up to the chin, hold, down onto the other palm, hold, then back to rest.
    hand = _path((10, 0, 1.18), (8, 0.05, 1.5), (12, 0.05, 1.5), (8, 0.02, 1.32), (15, 0.02, 1.32), (8, 0, 1.18), (12, 0.03, 1.19))
    last = len(hand["pos"]) - 1
    assert 49 <= return_start(8, last, [hand], fps) <= 54  # the end of the hold on the palm, not the chin
    # A clip that stops while the hand is still up has no return to cut.
    cut_short = {"pos": hand["pos"][:45]}
    assert return_start(8, 44, [cut_short], fps) == 44


def test_a_hand_read_steadily_through_an_overlap_is_believed():
    palm_up = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # pinky-side axis, finger axis
    flipped = [-1.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # same fingers, palm facing the other way
    everywhere = np.ones(12, bool)
    one_glitch = np.array([palm_up] * 6 + [flipped] + [palm_up] * 5)
    assert steady_reading(one_glitch, everywhere, min_frames=5).tolist() == [True] * 6 + [False] + [True] * 5
    assert not steady_reading(np.array([palm_up, flipped] * 6), everywhere, min_frames=5).any()  # jumping about
    assert not steady_reading(one_glitch, np.arange(12) < 3, min_frames=5).any()  # too brief to judge
    # A hand that turns gradually (here its fingers swing through 90 degrees) is steady from moment to moment.
    turning = np.array([[0.0, 0.0, 1.0, math.cos(a), math.sin(a), 0.0] for a in np.linspace(0, math.pi / 2, 12)])
    assert steady_reading(turning, everywhere, min_frames=5).all()


def test_a_hand_resting_on_a_palm_is_stood_on_it_while_the_hands_overlap():
    # Bottom (left) hand tracked upright with its fingers leaning toward the signer's right; top (right) hand off to the side.
    upright = [1.0, 0.0, 0.0, -0.6, 0.8, 0.0]  # pinky-side axis, finger axis
    bottom = {"pos": np.tile([0.0, 1.30, 0.20], (2, 1)), "axes": np.tile(upright, (2, 1)), "knuckle": True}
    top = {"pos": np.tile([0.30, 1.10, 0.05], (2, 1)), "axes": None, "knuckle": False}
    rest_on_palm(top, bottom, np.array([0.0, 1.0]))  # apart in the first frame, overlapping in the second

    assert bottom["axes"][0] == pytest.approx(upright) and top["pos"][0] == pytest.approx([0.30, 1.10, 0.05])  # untouched
    fingers = bottom["axes"][1, 3:]
    palm_faces = np.cross(bottom["axes"][1, :3], fingers)
    assert palm_faces == pytest.approx([0, 1, 0], abs=1e-9)  # palm up
    assert fingers[1] == pytest.approx(0) and fingers[0] < 0 and fingers[2] > 0  # level, same heading, away from the body
    # The top hand's wrist is just above the middle of that palm (its x is mirrored: it is the other hand).
    centre = bottom["pos"][1] - 0.5 * PALM * fingers
    assert top["pos"][1] == pytest.approx([-centre[0], centre[1] + 0.015, centre[2]])


def test_rests_hint_is_checked():
    assert parse_rests("Right on Left", "HELP") == ("right", "left")
    assert parse_rests(None, "HELP") is None
    with pytest.raises(SystemExit):
        parse_rests("right on right", "HELP")
