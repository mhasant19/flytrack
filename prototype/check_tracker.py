"""
Self-check for prototype/tracker.py on synthetic 120 fps clips (adapted from TRACKER_PLAN.md section 8).

Thrown ball: a 12 px ball follows a known parabola over a static noise background, next to a
flickering rectangle that never moves. The tracker must lock on quickly, estimate velocity
and gravity, predict 0.25 s ahead accurately, ignore the distractor and let go once the ball
has left the frame.

Still hand: a hand-sized blob slides in, then holds still while its outline jitters. The
tracker may follow it while it moves, but must drop it soon after it stops and must not
pick it up again from the jitter alone.

Clutter burst: hundreds of specks at random places for half a second, like compression
artifacts or an exposure jump. The tracker must never follow any of them.

Needs no camera, network or model download. Run: uv run prototype/check_tracker.py
"""

import math
from collections.abc import Callable

import cv2
import numpy as np
from tracker import LOOKAHEAD, LOST_TIMEOUT, STATIONARY_TIMEOUT, FlyingObjectTracker

FPS = 120
WIDTH, HEIGHT = 640, 360
BACKGROUND_FRAMES = 30  # background only, so MOG2 can learn the scene

BALL_CLIP_FRAMES = 300
BALL_RADIUS = 6
DISTRACTOR_BOX = (520, 40, 60, 40)  # x, y, width, height; flickers but never moves
DISTRACTOR_CENTER = (550, 60)

HAND_CLIP_FRAMES = 400
HAND_ENTER_FRAMES = 24  # slides in at 8 px per frame (960 px/s) for 0.2 s, then holds still
HAND_SIZE = (70, 100)

CLUTTER_CLIP_FRAMES = 150
CLUTTER_START_FRAME, CLUTTER_END_FRAME = 40, 100
CLUTTER_SQUARES = 300


def ball_position(seconds_since_throw: float) -> tuple[float, float]:
    """x = 40 + 400·t, y = 300 − 350·t + ½·600·t² (px, px/s, px/s²)."""
    t = seconds_since_throw
    return (40 + 400 * t, 300 - 350 * t + 0.5 * 600 * t * t)


def render_ball_frame(frame_index: int, frame: np.ndarray, random: np.random.Generator):
    """Draws the flickering distractor and, after the background frames, the thrown ball onto `frame` in place."""
    # The distractor toggles every 10 frames, at the same place.
    if (frame_index // 10) % 2 == 0:
        x, y, width, height = DISTRACTOR_BOX
        # cv2.rectangle with thickness -1: a filled yellow box.
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 255), -1)

    if frame_index >= BACKGROUND_FRAMES:
        x, y = ball_position((frame_index - BACKGROUND_FRAMES) / FPS)
        # cv2.circle with thickness -1: the filled white ball; round gives integer pixel coordinates.
        cv2.circle(frame, (round(x), round(y)), BALL_RADIUS, (255, 255, 255), -1)


def render_hand_frame(frame_index: int, frame: np.ndarray, random: np.random.Generator):
    """Draws a hand-sized box that slides in from the left, then stops while its edges keep jittering."""
    if frame_index < BACKGROUND_FRAMES:
        return

    # min: the hand moves for HAND_ENTER_FRAMES frames, then stays where it got to.
    steps_moved = min(frame_index - BACKGROUND_FRAMES, HAND_ENTER_FRAMES)
    left = steps_moved * 8
    top = 150
    # Each edge wobbles by up to 2 px per frame, like fingers and sensor noise on a real hand.
    # Generator.integers: four random offsets in -2..2 (upper bound exclusive).
    jitter = random.integers(-2, 3, size=4)
    top_left = (left + jitter[0], top + jitter[1])
    bottom_right = (left + HAND_SIZE[0] + jitter[2], top + HAND_SIZE[1] + jitter[3])
    # cv2.rectangle with thickness -1: the filled skin-coloured "hand".
    cv2.rectangle(frame, top_left, bottom_right, (40, 160, 220), -1)


def render_clutter_frame(frame_index: int, frame: np.ndarray, random: np.random.Generator):
    """Hundreds of small squares at fresh random places each frame, like compression artifacts or an exposure jump."""
    if not CLUTTER_START_FRAME <= frame_index < CLUTTER_END_FRAME:
        return

    # Generator.integers with size=(N, 2): N random (x, y) corners inside the frame.
    for x, y in random.integers((0, 0), (WIDTH - 4, HEIGHT - 4), size=(CLUTTER_SQUARES, 2)):
        # cv2.rectangle with thickness -1: a filled 4x4 white square; int() because OpenCV rejects numpy ints here.
        cv2.rectangle(frame, (int(x), int(y)), (int(x) + 3, int(y) + 3), (255, 255, 255), -1)


def run_synthetic_clip(
    render: Callable[[int, np.ndarray, np.random.Generator], None], frame_count: int
) -> list[dict]:
    """Renders each frame over a fixed noise background and returns the tracker's result per frame."""
    # np.random.default_rng(0): seeded generator, so every run draws exactly the same clip.
    random = np.random.default_rng(0)

    # Generator.integers: a static random-noise colour background, which gives MOG2 texture to learn.
    background = random.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    # The person filter is off: the synthetic clips contain no people and must run without YOLO.
    tracker = FlyingObjectTracker(use_person_filter=False)
    results = []

    for index in range(frame_count):
        # ndarray.copy: each frame starts from a clean background before the scene is drawn on it.
        frame = background.copy()
        render(index, frame, random)
        # Timestamps come from the frame index, exactly like a file source at FPS.
        results.append(tracker.process(frame, index / FPS))

    return results


def check_thrown_ball():
    """Asserts acquisition time, velocity/gravity estimates, prediction accuracy, distractor rejection and release."""
    results = run_synthetic_clip(render_ball_frame, BALL_CLIP_FRAMES)
    follow_frames = [index for index, result in enumerate(results) if result["state"] == "FOLLOW"]

    # Locks on within 10 frames of the ball appearing.
    acquired_frame = follow_frames[0]
    assert BACKGROUND_FRAMES <= acquired_frame <= BACKGROUND_FRAMES + 10, f"acquired at frame {acquired_frame}"

    # Velocity and gravity are estimated well 1/3 s into the track (20 frames at 60 fps).
    settled_frame = acquired_frame + FPS // 3
    vx = results[settled_frame]["velocity"][0]
    ay = results[settled_frame]["acceleration"][1]
    # abs: size of the error regardless of sign.
    assert abs(vx - 400) <= 40, f"vx {vx:.0f} px/s, expected 400 ± 10%"
    assert abs(ay - 600) <= 150, f"ay {ay:.0f} px/s², expected 600 ± 25%"

    # The 0.25 s look-ahead lands within 15 px of where the ball really is 0.25 s later,
    # checked on frames where the ball is still in view now.
    # math.sqrt / math.ceil: solve the parabola for the moment the ball's top edge leaves the
    # bottom of the frame, and round up to a whole frame.
    seconds_until_exit = (350 + math.sqrt(350**2 + 4 * 300 * (HEIGHT + BALL_RADIUS - 300))) / 600
    exit_frame = BACKGROUND_FRAMES + math.ceil(seconds_until_exit * FPS)
    # math.dist: distance between the predicted aim point and the true future ball position.
    prediction_errors = [
        math.dist(
            results[index]["predicted_path"][-1],
            ball_position((index - BACKGROUND_FRAMES) / FPS + LOOKAHEAD),
        )
        for index in range(settled_frame, exit_frame)
    ]
    accurate_fraction = sum(error <= 15 for error in prediction_errors) / len(prediction_errors)
    assert accurate_fraction >= 0.8, f"only {accurate_fraction:.0%} of predictions within 15 px"

    # The distractor is never the target: every FOLLOW estimate stays far from it.
    # min / math.dist: the closest the track ever came to the distractor's centre.
    closest_to_distractor = min(math.dist(results[index]["position"], DISTRACTOR_CENTER) for index in follow_frames)
    assert closest_to_distractor > 50, f"track came within {closest_to_distractor:.0f} px of the distractor"

    # Back to WATCH within LOST_TIMEOUT + 2 frames of the ball leaving.
    release_frame = _first_watch_frame(results, exit_frame)
    allowed_frame = exit_frame + LOST_TIMEOUT * FPS + 2
    assert release_frame <= allowed_frame, f"released at frame {release_frame}, allowed up to {allowed_frame:.0f}"
    # all: nothing is picked up again for the rest of the clip.
    assert all(result["state"] == "WATCH" for result in results[release_frame:]), "re-acquired something after release"

    print(
        f"OK thrown ball: acquired at frame {acquired_frame}, vx={vx:.0f}, ay={ay:.0f}, "
        f"{accurate_fraction:.0%} predictions within 15 px, released at frame {release_frame}"
    )


def check_still_hand():
    """Asserts a hand that stops is dropped within STATIONARY_TIMEOUT and is not re-acquired from jitter."""
    results = run_synthetic_clip(render_hand_frame, HAND_CLIP_FRAMES)
    stop_frame = BACKGROUND_FRAMES + HAND_ENTER_FRAMES

    # Dropped soon after the hand stops. The extra 0.1 s lets the Kalman estimate settle on the still blob.
    release_frame = _first_watch_frame(results, stop_frame)
    allowed_frame = stop_frame + (STATIONARY_TIMEOUT + 0.1) * FPS
    assert release_frame <= allowed_frame, f"released at frame {release_frame}, allowed up to {allowed_frame:.0f}"

    # Outline jitter alone never starts a new track for the remaining ~2 s.
    reacquired_frames = [index for index in range(release_frame, HAND_CLIP_FRAMES) if results[index]["state"] == "FOLLOW"]
    assert not reacquired_frames, f"still hand re-acquired at frame {reacquired_frames[0]}"

    print(f"OK still hand: stopped at frame {stop_frame}, released at frame {release_frame}, not re-acquired")


def check_clutter_burst():
    """Asserts a burst of random specks is never followed."""
    results = run_synthetic_clip(render_clutter_frame, CLUTTER_CLIP_FRAMES)

    # Nearest-blob matching always finds a partner among hundreds of blobs, so without a
    # clutter guard some chain of unrelated specks looks like a fast mover and is followed.
    follow_frames = [index for index, result in enumerate(results) if result["state"] == "FOLLOW"]
    assert not follow_frames, f"clutter was followed from frame {follow_frames[0]}"

    # max / len: the most blobs seen in one frame, reported so the clutter level is visible.
    peak_blobs = max(len(result["blobs"]) for result in results)
    print(f"OK clutter burst: up to {peak_blobs} blobs per frame, never followed")


def _first_watch_frame(results: list[dict], start_frame: int) -> int:
    """Index of the first frame at or after start_frame whose state is WATCH (StopIteration if there is none)."""
    # next on a generator: the first matching index.
    return next(index for index in range(start_frame, len(results)) if results[index]["state"] == "WATCH")


if __name__ == "__main__":
    check_thrown_ball()
    check_still_hand()
    check_clutter_burst()
