"""
Prototype tracker for flying and thrown objects seen by a static camera.

This is a reduced version of the pipeline in TRACKER_PLAN.md section 5, built to test
detection and tracking on the live phone stream (scrcpy, up to 120 fps) or on recorded clips:

    frame -> motion blobs (MOG2, minus hot areas) -> person filter (YOLO11n)
          -> candidate gate (WATCH) -> constant-acceleration Kalman (FOLLOW)

In computer-vision terms: background subtraction proposes "something changed here" regions;
a person detector vetoes regions on people; a short multi-frame association test (does the
region move consistently, fast enough, far enough?) confirms one region as the target; a
Kalman filter then tracks that single target and extrapolates its trajectory.

Left out on purpose until this core works: the ViT appearance tracker, UDP aim output and
CSV logging. In FOLLOW the Kalman filter is fed by the nearest motion blob inside its gate
(rule 2 of plan section 5.4).

Deviations from the plan, each found on test clips: shadows count as background, the
background keeps learning in FOLLOW, recurring-motion areas are ignored, and tracks whose
measurements keep jumping away from the prediction are dropped.

Conventions used everywhere in this file:
- Images are NumPy arrays of shape (height, width, 3) with 8-bit values 0..255.
  OpenCV stores colour channels in BGR order (blue first), not RGB.
- Image coordinates: x grows to the right, y grows DOWNWARDS, origin at the top-left corner.
  So gravity shows up as a POSITIVE vertical acceleration ay, and "up" is negative y.
- Positions are in pixels of the downscaled processing frame (PROCESS_WIDTH wide),
  velocities in px/s and accelerations in px/s². Times are in seconds.

Run:
    uv run prototype/tracker.py --source /dev/video2
    uv run prototype/tracker.py --source clips/drone_001.mp4
    uv run prototype/tracker.py --source clips/drone_001.mp4 --no-person-filter  # no YOLO
Keys: q quits, r resets to WATCH, space pauses (file sources).
"""

import argparse
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# cv2 is OpenCV: video I/O, background subtraction, morphology, contours, Kalman filter, drawing.
# Every image and every matrix here is a NumPy array.
import cv2
import numpy as np

logger = logging.getLogger("flytrack.prototype")

# Every frame is downscaled to this width before any processing (height follows the aspect
# ratio). All pixel thresholds below assume this size, so results do not depend on the camera
# resolution, and processing stays fast enough for real time.
PROCESS_WIDTH = 640

# ---------------------------------------------------------------------------------------------
# Motion detection (background subtraction). Only valid while the camera is still.
# ---------------------------------------------------------------------------------------------
# MOG2 (Zivkovic 2004, "Improved adaptive Gaussian mixture model for background subtraction")
# learns, per pixel, a mixture of Gaussians over colour. Its learning rate is about 1/history,
# so 300 frames means the background adapts over ~10 s at 30 fps (2.5 s at 120 fps).
MOG2_HISTORY = 300
# A pixel is foreground when its squared Mahalanobis distance to every background Gaussian
# exceeds this value. 32 is roughly 5.7 standard deviations away: sensor noise rarely gets
# that far, a real object passing in front of the background almost always does.
MOG2_VARIANCE_THRESHOLD = 32
MIN_BLOB_AREA = 20  # px²; anything smaller after clean-up is treated as noise
MAX_BLOB_FRACTION = 0.25  # of the frame area; anything larger is a lighting change, not an object
# More blobs than this means the whole picture changed (auto-exposure, compression artifacts,
# a light switching), not that something moved. Such frames are ignored for tracking, because
# nearest-blob matching among hundreds of specks always finds a fake "fast mover".
# Counted after hot-area suppression, so steady foliage motion does not trip it.
MAX_BLOBS_PER_FRAME = 10

# ---------------------------------------------------------------------------------------------
# Person filter (plan section 5.2). YOLO only says where people are, so their arms, hands and
# bodies are never followed; it never decides what the target is.
# ---------------------------------------------------------------------------------------------
PERSON_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yolo11n.pt"  # downloaded on first use
PERSON_EVERY = 3  # run YOLO every Nth frame and reuse its boxes in between; raise this first if FPS drops
PERSON_CONFIDENCE = 0.35  # detections below this class-confidence score are discarded
PERSON_BOX_MARGIN = 0.15  # grow person boxes by this fraction per side; hands and held objects sit at the edge

# ---------------------------------------------------------------------------------------------
# Hot-area suppression: pixels that keep being "in motion" (leaves, grass, water, flicker) are
# ignored. A thrown object crosses a spot once and never builds up heat there.
# ---------------------------------------------------------------------------------------------
MOTION_HEAT_TIME_CONSTANT = 5.0  # s; how far back the heat map remembers motion
# Fraction of recent time a pixel was in motion, above which it is ignored. A pixel covered
# non-stop becomes hot after ~0.5 s (1 - e^(-0.5/5) ≈ 0.1), so slow or hovering targets
# eventually fade too.
# ponytail: objects passing in front of foliage are also suppressed there.
HOT_AREA_THRESHOLD = 0.1

# ---------------------------------------------------------------------------------------------
# Candidate gate (WATCH -> FOLLOW): when does a moving region become "the target"?
# ---------------------------------------------------------------------------------------------
CONFIRM_FRAMES = 3  # consecutive moving steps a blob must survive
MIN_SPEED = 60  # px/s, slower blobs are leaves, flicker or noise
# Net movement smaller than this is outline jitter, not motion. A still hand's blob centre
# wobbles ~1 px per frame, which alone exceeds MIN_SPEED at 120 fps but never adds up to this.
MIN_TRAVEL_PX = 8
# Data-association gate: a blob only counts as "the same object as last frame" if it lies
# within this radius of where the object was predicted to be. The radius scales with the time
# between frames because an object covers more distance in a longer frame interval.
GATE_PX_PER_SECOND = 4800  # match radius grows with dt: 80 px at 60 fps, 40 px at 120 fps
MIN_GATE_PX = 15  # floor so the gate never collapses at high frame rates

# Erratic-motion rejection. Real objects move smoothly, so each new blob centre lands close to
# where the motion model predicted it; leaves, grass and the fragments of a hand jump around.
# Measured on the internet clips: a real drone ~2 px median error, swaying leaves ~21 px.
# (In Kalman-filter terms this is a test on the size of the innovation, z − H·x̂ₖ|ₖ₋₁.)
MAX_MEAN_RESIDUAL_PX = 10  # mean prediction error above which motion counts as erratic
RESIDUAL_WINDOW = 5  # most recent FOLLOW measurements averaged for that test

# ---------------------------------------------------------------------------------------------
# Kalman filter. State is [x, y, vx, vy, ax, ay] in px, px/s, px/s².
# ---------------------------------------------------------------------------------------------
# Diagonal entries of Q (process noise), R (measurement noise) and P₀ (initial uncertainty).
# Noise is per frame, not per second. The plan's acceleration value of 500 took ~0.6 s to
# learn gravity at 120 fps; 10000 learns it in ~0.3 s on the synthetic check. Re-tune on real clips.
PROCESS_NOISE = (1, 1, 50, 50, 10000, 10000)
# R: variance of a blob-centre measurement, 4 px² = 2 px standard deviation.
MEASUREMENT_NOISE = (4, 4)
# P₀: position is known well at the start (it is the confirmed blob centre); velocity and
# acceleration only roughly, so they get large variances and adapt quickly in the first frames.
INITIAL_COVARIANCE = (10, 10, 1e4, 1e4, 1e5, 1e5)

# ---------------------------------------------------------------------------------------------
# FOLLOW behaviour.
# ---------------------------------------------------------------------------------------------
LOST_TIMEOUT = 0.5  # s without a measurement before returning to WATCH
# s the estimate may stay within MIN_TRAVEL_PX of one spot before the track is dropped. Without
# this, a still hand keeps producing blobs until the background slowly absorbs it, and stays followed.
# ponytail: this also drops a hovering drone; keeping hovering targets needs the ViT tracker + person filter.
STATIONARY_TIMEOUT = 0.75
LOOKAHEAD = 0.25  # s ahead for the predicted position (the future aim point for the turret)

# Overlay colours as (blue, green, red), because OpenCV uses BGR channel order.
COLOR_BLOB = (160, 160, 160)  # grey
COLOR_ESTIMATE = (0, 255, 0)  # green
COLOR_PREDICTION = (0, 0, 255)  # red
COLOR_PERSON = (255, 0, 0)  # blue
COLOR_TEXT = (255, 255, 255)  # white


@dataclass
class Blob:
    """
    Bounding box of one connected region of motion, in processing pixels.

    Produced by MotionDetector.find_blobs() every frame. The tracker only ever uses the
    centre of the box as a position measurement; the size is kept for drawing.
    """

    x: int  # left edge
    y: int  # top edge (remember: y grows downwards)
    width: int
    height: int

    @property
    def center(self) -> tuple[float, float]:
        """
        Centre point (x, y) of the blob's bounding box, in processing-frame pixels.

        What: returns the middle of the box.
        Why:  the tracker treats every blob as a single point measurement of where an object
              is. The box centre is the simplest such estimate, and using it everywhere (the
              candidate gate, the Kalman correction, the person-box test) keeps all positions
              comparable with each other.
        How:  left edge + half the width, top edge + half the height. The box comes from the
              dilated mask, so it is a few pixels larger than the object on every side; that
              enlargement is symmetric, so the centre is not shifted by it.
        """
        return (self.x + self.width / 2, self.y + self.height / 2)


@dataclass
class CandidateChain:
    """
    One blob followed across consecutive frames while the tracker is in WATCH.

    This is a "tentative track" in tracking-literature terms. The candidate gate keeps one chain
    per moving blob. A chain grows by one step each frame its blob is found again, and is
    confirmed as the target once it is long, far and fast enough, and moves smoothly.
    Chains are replaced, never mutated: see _extend_chain().
    """

    first_point: tuple[float, float]  # where the chain started; used for net travel
    last_point: tuple[float, float]  # newest matched blob centre
    velocity: tuple[float, float] = (0.0, 0.0)  # px/s over the last step
    moving_steps: int = 0  # consecutive steps faster than MIN_SPEED
    elapsed_seconds: float = 0.0  # time covered by those steps
    # Sum and count of prediction errors (px) for steps taken once the chain had a velocity.
    residual_sum: float = 0.0
    residual_steps: int = 0

    def mean_residual(self) -> float:
        """
        Average prediction error of this chain, in px.

        What: how far, on average, each newly matched blob landed from the point the chain's
              own velocity predicted for it.
        Why:  this is the smoothness test for track initiation. A real object (ball, drone)
              moves along a smooth path, so a constant-velocity prediction from the previous
              step lands within a few pixels of where it is next seen. Leaves, grass and the
              fragments of a moving hand jump around, so their errors are large. The candidate
              gate refuses to confirm chains whose mean error exceeds MAX_MEAN_RESIDUAL_PX.
        How:  residual_sum / residual_steps, both accumulated in _extend_chain(). The first
              moving step has no velocity to predict with, so no error is recorded for it;
              until then this returns 0, which passes the test (the other confirmation
              conditions still have to hold).
        """
        if self.residual_steps == 0:
            return 0.0

        return self.residual_sum / self.residual_steps

    def travel(self) -> float:
        """
        Net displacement of the chain: straight-line distance from its first to its last point, in px.

        What: how far the blob has really moved since the chain started.
        Why:  it separates motion from outline jitter. The centre of a still object's blob
              wobbles 1-2 px per frame as its mask edges flicker. At 120 fps that alone looks
              like 120+ px/s per step, i.e. "fast", but the wobble goes back and forth, so the
              net displacement stays small. Requiring travel >= MIN_TRAVEL_PX rejects it,
              while a real mover's travel keeps growing every frame.
        How:  Euclidean distance between first_point and last_point.
        """
        return _distance(self.first_point, self.last_point)

    def net_speed(self) -> float:
        """
        Average speed over the whole chain, in px/s.

        What: net travel divided by the time the chain has been moving.
        Why:  per-step speeds are noisy at high frame rates (1 px of jitter in an 8 ms frame is
              already 120 px/s); averaging over the whole chain cancels that jitter. It is used
              twice by the candidate gate: as a confirmation condition (>= MIN_SPEED) and to
              choose between several confirmed chains (the fastest wins, because a thrown or
              flying object is usually the fastest thing in the scene).
        How:  travel() / elapsed_seconds; 0 for a chain that has not moved yet, to avoid
              dividing by zero.
        """
        if self.elapsed_seconds == 0:
            return 0.0

        return self.travel() / self.elapsed_seconds


class MotionDetector:
    """
    Finds regions that differ from a learned background of the static scene.

    Pipeline per frame (plan section 5.1, plus shadow removal and hot-area suppression):
        MOG2 foreground mask -> drop shadow pixels -> median filter -> morphological opening
        -> dilation -> suppress recurring-motion areas -> connected components -> bounding boxes

    The "mask" throughout is a single-channel 8-bit image the size of the frame in which each
    pixel is 0 (background) or 255 (foreground); MOG2 also uses 127 for shadow.
    Only meaningful while the camera does not move: any camera motion makes the whole frame "changed".
    """

    def __init__(self):
        """
        Creates the background model, the morphology kernels and an empty heat map.

        What: sets up everything the motion detector keeps between frames.
        Why:  background subtraction is stateful: the MOG2 model and the heat map accumulate
              statistics over many frames, so they must live as long as the video. The kernels
              never change, so they are built once instead of every frame.
        How:  creates the MOG2 model with the history, threshold and shadow settings explained
              below, two square structuring elements, and leaves the heat map unset until the
              first frame tells us its size.
        """
        # cv2.createBackgroundSubtractorMOG2 builds the adaptive Gaussian-mixture background
        # model of Zivkovic (2004) / Zivkovic & van der Heijden (2006). Each pixel's colour
        # history is modelled by up to 5 Gaussians whose number, means, variances and weights
        # are updated online; a pixel whose colour is far (more than varThreshold in squared
        # Mahalanobis distance) from all background components is reported as foreground.
        #
        # detectShadows=True adds the shadow test of Prati et al. (2003): a foreground pixel
        # whose colour has the same chromaticity as the background but is darker (brightness
        # ratio between 0.5 and 1) is classified as shadow instead of foreground.
        #   Chromaticity is the colour with brightness factored out: think of the pixel's
        #   (B, G, R) value as a vector; its direction is the chromaticity ("which colour") and
        #   its length is the brightness ("how light"). Dark green and light green have the same
        #   chromaticity but different brightness.
        #   Why this identifies shadows: a shadow blocks part of the light falling on a surface,
        #   so the surface looks darker but keeps its colour, i.e. the colour vector gets
        #   shorter while pointing the same way. A real object in front of the background
        #   usually has a different colour, so its vector points elsewhere.
        #   How OpenCV tests it: it scales the background colour to best match the pixel; if the
        #   scale factor is between 0.5 and 1 (darker, but not too dark) and the scaled colour
        #   is close to the pixel's colour, the pixel is shadow.
        # Shadow detection is on (the plan has it off): a walking person's shadow on the ground
        # otherwise becomes a fast blob outside the person box and gets followed. Cost: a dark
        # target on bright sky is occasionally mistaken for shadow (drone_001 clip: 98% -> 94%
        # of frames followed).
        self.background_model = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY,
            varThreshold=MOG2_VARIANCE_THRESHOLD,
            detectShadows=True,
        )

        # Structuring elements for the morphology steps below. np.ones((3, 3), np.uint8) is a
        # 3x3 array of ones, i.e. a solid 3x3 square: the neighbourhood that erosion and
        # dilation take their minimum / maximum over.
        self.open_kernel = np.ones((3, 3), np.uint8)
        self.dilate_kernel = np.ones((5, 5), np.uint8)

        # Per-pixel fraction of recent time spent in motion (0..1); created on the first frame,
        # when the frame size is known.
        self.motion_heat: np.ndarray | None = None

    def find_blobs(self, frame: np.ndarray, dt: float | None) -> list[Blob]:
        """
        Finds the regions of the frame that are moving right now and returns their bounding boxes.

        What: one frame in, a list of Blob boxes out, one per moving region, excluding areas
              where motion keeps recurring (foliage, water).
        Why:  motion is the only cue that works for "any flying object": there is no object
              class to detect, but anything flying differs from the static scene behind it.
              Background subtraction finds exactly those differences.
        How:  1. MOG2 classifies every pixel as background / foreground / shadow and updates
                 its model with this frame.
              2. Shadow pixels are turned into background.
              3. A 5x5 median filter removes isolated noise pixels.
              4. A 3x3 morphological opening removes remaining specks.
              5. Two 5x5 dilations merge the pieces of a motion-blurred streak into one region.
              6. Pixels that have been moving too often recently ("hot" areas) are cleared.
              7. Connected regions are traced as contours; those with a plausible area become
                 Blobs (their bounding rectangles).
        Note: the background and heat map keep learning even while a target is followed (the
              plan freezes them). Freezing only helps hovering targets, which the prototype
              drops after STATIONARY_TIMEOUT anyway, and it kept swaying leaves "in motion" for
              whole false tracks.

        Args:
            frame: BGR image already scaled to PROCESS_WIDTH.
            dt: seconds since the previous frame (None on the first frame); sets how fast heat builds up.
        Returns:
            The moving regions as Blobs, in processing-frame pixels.
        """
        # .apply(frame) does two things in one call:
        #   1. classifies every pixel of the new frame against the current background model, and
        #   2. updates the model with this frame (learning rate ≈ 1/MOG2_HISTORY).
        # It returns the mask: 255 = foreground (moving object), 127 = shadow, 0 = background.
        mask = self.background_model.apply(frame)

        # Shadows are not objects, so they should count as background. cv2.threshold with
        # THRESH_BINARY maps every pixel above 200 to 255 and everything else to 0, so
        # foreground (255) survives while shadow (127) and background (0) both become 0.
        # Any threshold strictly between 127 and 255 would work; 200 is just a safe middle.
        # The function returns (threshold_used, result_image); [1] keeps the image.
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]

        # Why clean the mask: MOG2 also flags single pixels where sensor noise or compression
        # happened to exceed the threshold. Left in, each would become its own tiny "object".
        #
        # cv2.medianBlur(mask, 5) replaces each pixel by the median of its 5x5 neighbourhood.
        # On a 0/255 mask that is a majority vote: a pixel stays foreground only if at least 13
        # of the 25 pixels around it are foreground. Isolated noise pixels vanish, small holes
        # inside objects fill in, edges stay sharp. Side effect: objects smaller than about
        # 3x3 px vanish too (why the tiny drone in drone_050.mp4 is never detected).
        mask = cv2.medianBlur(mask, 5)

        # cv2.morphologyEx(..., MORPH_OPEN, kernel) is a morphological opening: an erosion
        # (minimum filter over the 3x3 kernel: a pixel stays foreground only if its whole 3x3
        # neighbourhood is foreground) followed by a dilation (maximum filter: a pixel becomes
        # foreground if any neighbour is). The erosion deletes thin lines and specks the median
        # missed; the dilation restores the remaining shapes to roughly their original size.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)

        # cv2.dilate with a 5x5 kernel, applied twice (iterations=2), grows every foreground
        # region by 4 px on each side. A fast object is motion-blurred into a streak that MOG2
        # often splits into several pieces; growing them makes pieces up to ~8 px apart touch,
        # so the whole streak becomes one blob. It also makes all blob boxes a little larger.
        mask = cv2.dilate(mask, self.dilate_kernel, iterations=2)

        self._suppress_hot_areas(mask, dt)

        # cv2.findContours extracts the outline of every connected foreground region
        # (border-following algorithm of Suzuki & Abe, 1985). Each contour is a list of
        # (x, y) boundary points; together they are the connected components of the mask.
        #   RETR_EXTERNAL: only outer outlines; holes inside a region are ignored, so one
        #                  object gives exactly one contour.
        #   CHAIN_APPROX_SIMPLE: straight boundary runs are stored as their two end points,
        #                  which saves memory and does not change the shape.
        # It also returns the nesting hierarchy of holes, which is not needed here.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # frame.shape is (height, width, channels); height * width is the frame area in px².
        max_area = MAX_BLOB_FRACTION * frame.shape[0] * frame.shape[1]

        # For each contour:
        #   cv2.contourArea(contour) is the area enclosed by the outline in px² (shoelace
        #     formula on the polygon). Too small = leftover noise; too large = a lighting change.
        #   cv2.boundingRect(contour) is the smallest upright rectangle around the outline,
        #     returned as (x, y, width, height).
        return [
            Blob(*cv2.boundingRect(contour))
            for contour in contours
            if MIN_BLOB_AREA <= cv2.contourArea(contour) <= max_area
        ]

    def _suppress_hot_areas(self, mask: np.ndarray, dt: float | None):
        """
        Updates the per-pixel motion history ("heat") and removes hot pixels from the mask, in place.

        What: keeps, for every pixel, the fraction of recent time it was foreground, and
              clears from this frame's mask every pixel whose fraction exceeds HOT_AREA_THRESHOLD.
        Why:  MOG2 adapts to a scene only slowly, and leaves, grass or water keep changing, so
              they produce foreground every few frames indefinitely and the tracker would keep
              picking them up. A thrown object, in contrast, crosses any given pixel only once.
              Remembering how often each pixel moves separates the two: recurring motion makes
              a pixel "hot" and it is then ignored. This is a simple form of dynamic-background
              suppression.
        How:  the heat is an exponential moving average of the 0/1 "moving" indicator:
                  heat <- (1 - w) * heat + w * moving,   w = 1 - exp(-dt / tau)
              With this choice of w the average behaves like a first-order low-pass filter with
              time constant tau = MOTION_HEAT_TIME_CONSTANT seconds, independent of frame rate.
              A pixel covered without a break for ~0.5 s reaches 0.1 and becomes hot; a pixel
              crossed once by a ball rises by only w (~0.007 at 30 fps) and stays cold.

        Args:
            mask: cleaned 0/255 foreground mask; hot pixels are set to 0 in it.
            dt: seconds since the previous frame; None or <= 0 skips the update (no time passed).
        """
        if self.motion_heat is None:
            # np.zeros(shape, np.float32) creates an all-zero float image the size of the mask:
            # no motion history yet, so nothing is hot.
            self.motion_heat = np.zeros(mask.shape, np.float32)

        if dt is not None and dt > 0:
            # The heat map is an exponential moving average (EMA) of "was this pixel moving":
            #     heat ← (1 − w) · heat + w · moving
            # With a fixed w the memory would depend on the frame rate (more frames per second =
            # faster forgetting). Choosing w = 1 − e^(−dt/τ) instead makes the EMA a first-order
            # low-pass filter with time constant τ = MOTION_HEAT_TIME_CONSTANT seconds, whatever
            # the frame rate. math.exp is the exponential function e^x.
            weight = 1 - math.exp(-dt / MOTION_HEAT_TIME_CONSTANT)

            # (mask > 0) compares every pixel with 0 and gives a True/False image;
            # .astype(np.float32) turns that into 1.0/0.0, i.e. the "moving" indicator.
            # cv2.accumulateWeighted(src, dst, w) performs dst = (1 − w)·dst + w·src for every
            # pixel, updating self.motion_heat in place: exactly the EMA above.
            cv2.accumulateWeighted((mask > 0).astype(np.float32), self.motion_heat, weight)

        # NumPy boolean indexing: sets every hot pixel of the mask to background, in place.
        mask[self.motion_heat > HOT_AREA_THRESHOLD] = 0


class PersonFilter:
    """
    Removes motion blobs whose centre lies on a person, using the YOLO11n detector (people only).

    YOLO11n is the smallest model of the YOLO11 family (Ultralytics): a single-stage CNN
    detector that predicts boxes and class scores in one forward pass, trained on COCO
    (80 classes; class 0 is "person"). Here it only vetoes motion on people, so a moving arm
    or body is never mistaken for a thrown object.

    Detection runs every PERSON_EVERY frames and the boxes are reused in between, because YOLO
    is by far the slowest step of the pipeline on a CPU.
    """

    def __init__(self):
        """
        Loads the YOLO11n person detector; downloads its weights to PERSON_MODEL_PATH the first time.

        What: prepares the network plus an empty list of person boxes and a frame counter.
        Why:  loading the network (PyTorch start-up plus weights) takes about a second, so it
              is done once per run, not per frame. Ultralytics is imported here rather than at
              the top of the file so that runs without the person filter (the self-check,
              --no-person-filter) never load PyTorch at all.
        How:  makes sure models/ exists, then YOLO(path) loads the 5 MB weights file,
              fetching it from the Ultralytics release page if it is missing.
        """
        # Imported here, not at the top, so the tracker and the self-check run without loading
        # PyTorch (YOLO's deep-learning library, slow to start) when the person filter is off.
        from ultralytics import YOLO

        PERSON_MODEL_PATH.parent.mkdir(exist_ok=True)

        # YOLO(path) loads the network weights from the file; if the file does not exist and
        # its name is a known model ("yolo11n.pt"), Ultralytics downloads it there first (5 MB).
        self.model = YOLO(str(PERSON_MODEL_PATH))

        # Logger.info: records which person model is in use.
        logger.info("Person filter loaded %s", PERSON_MODEL_PATH)
        self.person_boxes: list[tuple[float, float, float, float]] = []  # (x1, y1, x2, y2), already expanded
        self.frames_seen = 0

    def remove_person_blobs(self, frame: np.ndarray, blobs: list[Blob]) -> list[Blob]:
        """
        Returns only the blobs that are not on a person.

        What: filters the motion blobs, dropping every blob whose centre lies inside an
              (expanded) person box.
        Why:  plan section 5.2. Arms, hands and bodies produce fast motion blobs that would
              otherwise be confirmed as targets. Vetoing motion on people is YOLO's only job:
              it never decides what the target is.
        How:  every PERSON_EVERY frames the detector is run to refresh the person boxes; in
              between, the previous boxes are reused, because people move little in a couple
              of frames and the 15% margin covers that. Only the blob centre is tested, so a
              ball leaving the hand is accepted as soon as its centre is outside the box.
        """
        if self.frames_seen % PERSON_EVERY == 0:
            self.person_boxes = self._detect_people(frame)
        self.frames_seen += 1

        return [blob for blob in blobs if not self._is_on_person(blob.center)]

    def _detect_people(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        """
        Runs YOLO on the frame and returns every person box, enlarged by PERSON_BOX_MARGIN per side.

        What: one detector pass; the result is a list of (x1, y1, x2, y2) rectangles.
        Why:  the raw detector boxes hug the body tightly, but an outstretched hand or a ball
              still in the hand often pokes out of the box. Growing each box by 15% of its
              width/height on every side keeps those inside the "ignore" zone.
        How:  model.predict restricted to class 0 (person) at confidence >= PERSON_CONFIDENCE,
              network input size 640; then each box corner is moved outwards by the margin.
        """
        # model.predict runs the network on one image:
        #   classes=[0]         keep only class 0 ("person") and drop the other 79 COCO classes;
        #   conf                minimum confidence score for a detection to be kept;
        #   imgsz=PROCESS_WIDTH the frame is letterboxed (resized with padding) to this size
        #                       before entering the network; 640 matches what YOLO11n was trained at;
        #   verbose=False       do not print a line per frame.
        # Non-maximum suppression (merging overlapping boxes of the same person) happens inside.
        # It returns a list with one result per input image; we pass one image, so results[0].
        results = self.model.predict(
            frame, classes=[0], conf=PERSON_CONFIDENCE, imgsz=PROCESS_WIDTH, verbose=False
        )

        expanded_boxes = []
        # results[0].boxes.xyxy holds the detections as an N x 4 tensor of corner coordinates
        # (x1, y1) top-left and (x2, y2) bottom-right, in pixels of the frame we passed in;
        # .tolist() converts the PyTorch tensor into plain floats.
        for x1, y1, x2, y2 in results[0].boxes.xyxy.tolist():
            # Detector boxes hug the body tightly; a hand at arm's length or a held ball often
            # pokes out of the box, so each box is grown by 15% of its size on every side.
            margin_x = PERSON_BOX_MARGIN * (x2 - x1)
            margin_y = PERSON_BOX_MARGIN * (y2 - y1)
            expanded_boxes.append((x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y))

        return expanded_boxes

    def _is_on_person(self, point: tuple[float, float]) -> bool:
        """
        True if the point lies inside any current person box.

        What: point-in-rectangle test against every (already expanded) person box.
        Why:  decides whether a blob is "on a person" and must be ignored.
        How:  checks x1 <= x <= x2 and y1 <= y <= y2 for each box, stopping at the first hit.
        """
        x, y = point
        return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in self.person_boxes)


class CandidateGate:
    """
    Decides when a moving blob becomes the target (plan section 5.3).

    This is track initiation by an M-of-N style confirmation test: a blob is only trusted
    after it has been associated over several frames and its motion looks like a real object.
    A blob is confirmed after it has been matched for at least CONFIRM_FRAMES consecutive
    steps, each step faster than MIN_SPEED, and the chain as a whole has travelled at least
    MIN_TRAVEL_PX at a net speed above MIN_SPEED, landing on average within
    MAX_MEAN_RESIDUAL_PX of where its own velocity predicted. Fast objects confirm after
    CONFIRM_FRAMES; slower ones keep extending their chain until they have travelled far enough.
    The fastest confirmed chain wins.
    """

    def __init__(self):
        """
        Starts with no tentative chains.

        What: an empty list of CandidateChains.
        Why:  chains are only created from blobs once frames arrive.
        How:  the first update() turns every blob into a new chain.
        """
        self.chains: list[CandidateChain] = []

    def reset(self):
        """
        Forgets every tentative chain.

        What: empties the chain list.
        Why:  called when a target is confirmed (its chain has served its purpose, and the
              other chains are stale by the time the track ends) and when the tracker is reset,
              so the next search starts clean.
        How:  replaces the list with an empty one.
        """
        self.chains = []

    def update(self, blobs: list[Blob], dt: float) -> CandidateChain | None:
        """
        Advances every tentative chain by one frame and returns the fastest confirmed chain, if any.

        What: one association step for all chains, followed by the confirmation test.
        Why:  a single frame cannot tell an object from noise: one blob could be a ball, a
              flickering light or a leaf. Requiring a blob to move consistently over several
              frames (track initiation) is what makes the detection reliable.
        How:  1. Each chain predicts where its blob should be now, assuming constant velocity.
              2. It takes the nearest unused blob within the gate radius (greedy nearest-
                 neighbour association); chains that find none are dropped.
              3. The matched blob extends the chain (see _extend_chain), recording the
                 prediction error and restarting the chain if the step was too slow.
              4. Every blob not used by a chain starts a new chain.
              5. A chain is confirmed when it has CONFIRM_FRAMES moving steps, has travelled
                 MIN_TRAVEL_PX, moves at MIN_SPEED on average, and its mean prediction error is
                 below MAX_MEAN_RESIDUAL_PX. Of the confirmed chains, the fastest is returned.

        Args:
            blobs: this frame's blobs (after the person and clutter filters).
            dt: seconds since the previous frame.
        Returns:
            The confirmed chain, or None if no chain qualifies yet.
        """
        unmatched_blobs = list(blobs)  # copy, because matching removes blobs from it
        next_chains = []

        # Data association by greedy nearest neighbour with gating: each chain predicts where
        # its blob should be now (constant velocity), takes the closest blob inside the gate
        # radius, and that blob is then no longer available to other chains. Simpler than
        # optimal assignment (Hungarian algorithm) and adequate with few blobs per frame.
        # Chains that find no blob inside the gate are dropped.
        for chain in self.chains:
            predicted_point = _advance(chain.last_point, chain.velocity, dt)
            blob = _take_nearest_blob(unmatched_blobs, predicted_point, _gate_radius(dt))
            if blob is None:
                continue

            residual = _distance(blob.center, predicted_point)
            next_chains.append(_extend_chain(chain, blob.center, dt, residual))

        # Every blob that did not continue a chain may be the start of a new one.
        next_chains += [CandidateChain(blob.center, blob.center) for blob in unmatched_blobs]
        self.chains = next_chains

        confirmed_chains = [
            chain
            for chain in next_chains
            if chain.moving_steps >= CONFIRM_FRAMES
            and chain.travel() >= MIN_TRAVEL_PX
            and chain.net_speed() >= MIN_SPEED
            and chain.mean_residual() <= MAX_MEAN_RESIDUAL_PX
        ]

        return max(confirmed_chains, key=lambda chain: chain.net_speed(), default=None)


class ConstantAccelerationKalman:
    """
    Kalman filter over [x, y, vx, vy, ax, ay] whose transition matrix is rebuilt from each frame's real dt.

    Standard linear Kalman filter (plan section 5.5):
        motion model       xₖ = F(dt)·xₖ₋₁ + wₖ,   wₖ ~ N(0, Q)
        measurement model  zₖ = H·xₖ + vₖ,          vₖ ~ N(0, R)
    with x the 6-value state above, z the measured blob centre (x, y), F the constant-
    acceleration transition (see _transition_matrix) and H picking out the position.

    It smooths the noisy blob centres and estimates velocity and acceleration, which give the
    look-ahead prediction of where the target will be.

    OpenCV's cv2.KalmanFilter object stores the textbook quantities under these names:
        statePre      x̂ₖ|ₖ₋₁  predicted state (before seeing this frame's measurement)
        statePost     x̂ₖ|ₖ    corrected state (after the measurement)
        errorCovPre   Pₖ|ₖ₋₁  predicted state covariance
        errorCovPost  Pₖ|ₖ    corrected state covariance
        transitionMatrix F, measurementMatrix H, processNoiseCov Q, measurementNoiseCov R
    """

    def __init__(self, position: tuple[float, float], velocity: tuple[float, float]):
        """
        Starts a new filter at the confirmed blob's position and velocity, with zero acceleration.

        What: allocates the OpenCV Kalman filter and sets H, Q, R, P0 and the initial state.
        Why:  every track gets a fresh filter. Starting with the chain's measured velocity
              (rather than zero, as the plan suggests) means the very first predictions already
              point the right way, so the gate catches the next measurements; acceleration is
              unknown, so it starts at zero with a large variance and is learned within ~0.3 s.
        How:  see the inline comments for each matrix.

        Args:
            position: (x, y) of the confirmed blob, px.
            velocity: (vx, vy) from the chain's last step, px/s.
        """
        # cv2.KalmanFilter(6, 2) allocates a filter with a 6-dimensional state and
        # 2-dimensional measurements. All matrices are then set explicitly below.
        self.filter = cv2.KalmanFilter(6, 2)

        # H = np.eye(2, 6): a 2x6 matrix with ones on the diagonal,
        #     [[1, 0, 0, 0, 0, 0],
        #      [0, 1, 0, 0, 0, 0]]
        # so H·x = (x, y): we measure the position only, never velocity or acceleration.
        # dtype=np.float32: OpenCV's Kalman filter works in 32-bit floats and rejects 64-bit.
        self.filter.measurementMatrix = np.eye(2, 6, dtype=np.float32)

        # np.diag(values) builds a square matrix with `values` on the diagonal and zeros
        # elsewhere, i.e. independent noise per state component. .astype(np.float32) converts
        # it to 32-bit floats for OpenCV.
        self.filter.processNoiseCov = np.diag(PROCESS_NOISE).astype(np.float32)  # Q: how much the motion model may be wrong per frame
        self.filter.measurementNoiseCov = np.diag(MEASUREMENT_NOISE).astype(np.float32)  # R: blob centre noise
        self.filter.errorCovPost = np.diag(INITIAL_COVARIANCE).astype(np.float32)  # P₀: large, so early frames adapt fast

        # Initial state x̂₀ = [x, y, vx, vy, 0, 0]. OpenCV expects a column vector, so
        # .reshape(6, 1) turns the 6 numbers into a 6x1 matrix.
        self.filter.statePost = np.array([*position, *velocity, 0, 0], np.float32).reshape(6, 1)

    def predict(self, dt: float):
        """
        Time update: moves the estimate forward by dt seconds.

        What: computes the predicted state and covariance for the current frame, before any
              measurement of it is used.
        Why:  the prediction is needed every frame: it is where the gate looks for the next
              blob, and on frames with no blob (occlusion, missed detection) it is the only
              estimate there is.
        How:  rebuilds F for the real dt, runs x = F x, P = F P F^T + Q, and copies the result
              into the "corrected" slots so the estimate keeps moving when no correction follows.
        """
        # F depends on the time step, and real frame intervals vary (dropped frames, variable
        # frame rate), so F is rebuilt from the measured dt every frame.
        self.filter.transitionMatrix = _transition_matrix(dt)

        # .predict() is the Kalman time update:
        #     x̂ₖ|ₖ₋₁ = F·x̂ₖ₋₁|ₖ₋₁           (stored in statePre)
        #     Pₖ|ₖ₋₁ = F·Pₖ₋₁|ₖ₋₁·Fᵀ + Q      (stored in errorCovPre)
        self.filter.predict()

        # OpenCV only writes statePost / errorCovPost inside correct(). On a frame with no
        # measurement, statePost would keep last frame's value and the next predict() would
        # start from that stale value, i.e. the estimate would freeze. Copying the prediction
        # into the "post" slots makes "no measurement" mean x̂ₖ|ₖ = x̂ₖ|ₖ₋₁, as the textbook
        # filter does. .copy() so the pre and post arrays do not share memory.
        self.filter.statePost = self.filter.statePre.copy()
        self.filter.errorCovPost = self.filter.errorCovPre.copy()

    def correct(self, measurement: tuple[float, float]):
        """
        Measurement update: blends a measured blob centre into the prediction.

        What: moves the state towards the measurement by the Kalman gain and shrinks the
              covariance accordingly.
        Why:  blob centres are noisy (mask edges flicker, boxes are enlarged by dilation); the
              filter weighs each new measurement against everything it has seen so far, which
              smooths the position and, through the model, yields velocity and acceleration.
        How:  standard Kalman correction with R = MEASUREMENT_NOISE (equations inline).
              Must be called after predict() in the same frame.

        Args:
            measurement: blob centre (x, y), px.
        """
        # .correct(z) is the Kalman measurement update:
        #     K = Pₖ|ₖ₋₁·Hᵀ·(H·Pₖ|ₖ₋₁·Hᵀ + R)⁻¹       Kalman gain
        #     x̂ₖ|ₖ = x̂ₖ|ₖ₋₁ + K·(z − H·x̂ₖ|ₖ₋₁)       corrected state (statePost)
        #     Pₖ|ₖ = (I − K·H)·Pₖ|ₖ₋₁                 corrected covariance (errorCovPost)
        # The measurement must be a 2x1 float32 column vector, hence np.array(...).reshape(2, 1).
        self.filter.correct(np.array(measurement, np.float32).reshape(2, 1))

    @property
    def state(self) -> np.ndarray:
        """
        Current estimate [x, y, vx, vy, ax, ay] as a flat array.

        What: the corrected state (or the prediction, on frames without a measurement).
        Why:  every consumer (gate, overlay, logging, prediction) needs the same six numbers.
        How:  flattens OpenCV's 6x1 column vector.
        """
        # statePost is a 6x1 column; .ravel() flattens it to 6 plain values so callers can
        # write  x, y, vx, vy, ax, ay = kalman.state.
        return self.filter.statePost.ravel()

    def gate_radius(self, dt: float) -> float:
        """
        Maximum distance (px) from the prediction at which a blob is accepted as this target.

        What: the radius of the circle around the predicted position inside which the nearest
              blob is used as the measurement (plan section 5.5).
        Why:  without a gate, any blob anywhere in the frame (a leaf, a passer-by) would be
              taken as the target whenever the real one is missed. The gate widens with the
              filter's uncertainty, so after a few frames without a measurement a target that
              reappears slightly off-prediction is still accepted.
        How:  the larger of the dt-based gate (_gate_radius) and 3 standard deviations of the
              predicted position, sqrt(var x + var y). This is a simplified Mahalanobis gate:
              the textbook version uses the innovation covariance S = H P H^T + R.

        Args:
            dt: seconds since the previous frame.
        """
        # errorCovPre[0, 0] and [1, 1] are the predicted variances of x and y (the first two
        # diagonal entries of Pₖ|ₖ₋₁). Their sum is the trace of the position covariance.
        position_covariance_trace = self.filter.errorCovPre[0, 0] + self.filter.errorCovPre[1, 1]

        # math.sqrt turns that variance (px²) into a distance (px); 3 times it is a "3-sigma"
        # gate. The larger of this and the dt-based gate is used.
        return max(_gate_radius(dt), 3 * math.sqrt(position_covariance_trace))

    def predicted_position(self, lookahead: float) -> tuple[float, float]:
        """
        Extrapolated position `lookahead` seconds into the future, px.

        What: where the target will be after T = lookahead seconds if it keeps its current
              velocity and acceleration.
        Why:  this is the aim point for the turret (Phase 2): the mount needs time to move,
              so it must aim where the object will be, not where it is.
        How:  constant-acceleration kinematics per axis: p + v*T + 1/2*a*T^2. For a thrown
              object, ay approximates gravity in px/s^2, so the extrapolation curves downward
              along the parabola.
        """
        x, y, vx, vy, ax, ay = self.state
        return (
            x + vx * lookahead + 0.5 * ax * lookahead**2,
            y + vy * lookahead + 0.5 * ay * lookahead**2,
        )


class FlyingObjectTracker:
    """
    WATCH/FOLLOW state machine. Call process() once per frame, in order.

    WATCH: motion blobs go through the candidate gate until one is confirmed.
    FOLLOW: the Kalman filter predicts every frame and is corrected by the nearest
    motion blob inside its gate. It returns to WATCH after LOST_TIMEOUT without a
    measurement, after STATIONARY_TIMEOUT without moving (e.g. a hand that stopped), or when
    its measurements keep landing far from the prediction (leaves, hand fragments).
    """

    def __init__(self, use_person_filter: bool = True):
        """
        Creates the pipeline in its starting state: WATCH, no track, nothing learned yet.

        What: builds the motion detector, the optional person filter, the candidate gate and
              the bookkeeping for the current track.
        Why:  one tracker instance processes one video from start to end; all state that has
              to survive between frames lives here.
        How:  the Kalman filter is created only when a target is confirmed; its absence means
              WATCH.

        Args:
            use_person_filter: False skips YOLO entirely (no PyTorch, no model download),
                e.g. for the self-check or when the scene has no people.
        """
        self.motion_detector = MotionDetector()
        self.person_filter = PersonFilter() if use_person_filter else None
        self.candidate_gate = CandidateGate()
        self.kalman: ConstantAccelerationKalman | None = None  # None means WATCH
        self.previous_timestamp: float | None = None  # for dt; None before the first frame
        self.last_measurement_timestamp = 0.0  # for LOST_TIMEOUT
        self.track_start_timestamp = 0.0  # for the track-length log line
        self.peak_speed = 0.0  # fastest Kalman speed seen in the current track, for the log
        # Spot the estimate last moved away from, and when; used to drop targets that stop.
        self.stationary_anchor = (0.0, 0.0)
        self.stationary_since = 0.0
        # Last RESIDUAL_WINDOW prediction errors (px), for the erratic-motion test.
        self.recent_residuals: deque[float] = deque(maxlen=RESIDUAL_WINDOW)

    @property
    def state(self) -> str:
        """
        'WATCH' while searching for a target, 'FOLLOW' while one is tracked.

        What: the current mode of the state machine.
        Why:  the two modes use the blobs differently (candidate search vs. Kalman tracking),
              and the overlay and logs report it.
        How:  FOLLOW exactly when a Kalman filter exists.
        """
        return "WATCH" if self.kalman is None else "FOLLOW"

    def reset(self):
        """
        Ends the current track and returns to WATCH.

        What: drops the Kalman filter and all candidate chains, and logs a summary of the
              track that ended.
        Why:  called when the target is lost, stops, moves erratically, or the user presses r.
              Clearing the chains as well means a new target has to be confirmed from scratch.
        How:  logs duration and peak speed if a track existed, then clears the filter and chains.
              The background model and heat map are deliberately kept: they describe the scene,
              not the target.
        """
        if self.kalman is not None:
            logger.info(
                "Track ended after %.2f s, peak speed %.0f px/s",
                self.last_measurement_timestamp - self.track_start_timestamp,
                self.peak_speed,
            )

        self.kalman = None
        self.candidate_gate.reset()

    def process(self, frame: np.ndarray, timestamp: float) -> dict:
        """
        Runs one frame through the whole pipeline. Call once per frame, in time order.

        What: motion detection, person filter, clutter check, then either the WATCH step
              (look for a target) or the FOLLOW step (track it), and returns the outcome.
        Why:  this is the single entry point used by the live loop, the clip evaluator and the
              self-check, so all three behave identically.
        How:  1. dt = time since the previous frame (everything speed-related depends on it).
              2. Motion blobs, then blobs on people removed.
              3. More than MAX_BLOBS_PER_FRAME remaining blobs means a camera-wide change
                 (exposure, compression, lighting): the frame is treated as "nothing seen".
              4. WATCH -> _watch(), FOLLOW -> _follow(). Frames with dt <= 0 (duplicated
                 timestamps) are skipped, because no time has passed for the motion model.

        Args:
            frame: BGR image already scaled to PROCESS_WIDTH.
            timestamp: seconds; from the video for files, from a monotonic clock for live sources.
        Returns:
            dict with state, blobs (all, for drawing), measured, cluttered, person_boxes and,
            in FOLLOW, position, velocity, acceleration, speed and predicted_path.
        """
        # dt is the real time between this frame and the previous one. Everything speed-related
        # (Kalman F, gates, heat map) uses it, so the tracker works at any frame rate.
        dt = None if self.previous_timestamp is None else timestamp - self.previous_timestamp
        self.previous_timestamp = timestamp

        blobs = self.motion_detector.find_blobs(frame, dt)
        # Blobs on people are dropped before the clutter count, so a waving person is not "clutter".
        candidate_blobs = blobs if self.person_filter is None else self.person_filter.remove_person_blobs(frame, blobs)
        cluttered = len(candidate_blobs) > MAX_BLOBS_PER_FRAME
        # A cluttered frame counts as "nothing seen": WATCH chains break, FOLLOW only predicts.
        trackable_blobs = [] if cluttered else candidate_blobs
        measured = False

        # dt <= 0 happens on duplicated timestamps; tracking cannot advance on those frames.
        if dt is not None and dt > 0:
            if self.kalman is None:
                self._watch(trackable_blobs, dt, timestamp)
            else:
                measured = self._follow(self.kalman, trackable_blobs, dt, timestamp)

        # All blobs (not only trackable ones) are returned so the overlay shows what was ignored.
        result = self._result(blobs, measured)
        result["cluttered"] = cluttered
        result["person_boxes"] = [] if self.person_filter is None else self.person_filter.person_boxes
        return result

    def _watch(self, blobs: list[Blob], dt: float, timestamp: float):
        """
        WATCH step: searches for a target and switches to FOLLOW once one is confirmed.

        What: feeds this frame's blobs to the candidate gate; if it confirms a chain, starts a
              Kalman filter on it.
        Why:  tracking must only start on something that has proven to be a consistent mover,
              otherwise every flicker would start a track.
        How:  on confirmation, initialises the filter from the chain's last point and velocity,
              resets the timers used by the "lost", "stopped" and "erratic" tests, clears the
              other chains, and logs where and how fast the track started.
        """
        chain = self.candidate_gate.update(blobs, dt)
        if chain is None:
            return

        # Start the filter from the chain, so it already knows the target's velocity.
        self.kalman = ConstantAccelerationKalman(chain.last_point, chain.velocity)
        self.last_measurement_timestamp = timestamp
        self.track_start_timestamp = timestamp
        self.peak_speed = chain.net_speed()
        self.stationary_anchor = chain.last_point
        self.stationary_since = timestamp
        self.recent_residuals.clear()
        self.candidate_gate.reset()

        logger.info(
            "FOLLOW started at (%.0f, %.0f), speed %.0f px/s", *chain.last_point, chain.net_speed()
        )

    def _follow(
        self, kalman: ConstantAccelerationKalman, blobs: list[Blob], dt: float, timestamp: float
    ) -> bool:
        """
        FOLLOW step: predicts, corrects with the matching blob, then decides whether to keep the track.

        What: one tracking iteration for the confirmed target.
        Why:  the Kalman filter needs a prediction every frame and a measurement whenever one
              is available; the three exit tests stop the tracker from clinging to something
              that is gone, has stopped, or was never a real object.
        How:  1. Predict the state for this frame.
              2. Take the nearest blob within the Kalman gate as the measurement; record its
                 distance from the prediction and correct the filter with it.
              3. Drop the track if: no measurement for LOST_TIMEOUT (target gone), the estimate
                 has stayed in one spot for STATIONARY_TIMEOUT (e.g. a hand that stopped), or
                 recent measurements keep landing far from the prediction (leaves, hand fragments).

        Args:
            kalman: the current track's filter (passed in so its type is known to be set).
            blobs: this frame's usable blobs.
            dt: seconds since the previous frame.
            timestamp: time of this frame, s.
        Returns:
            True if a measurement was used this frame (shown as "measured" vs "predicted").
        """
        kalman.predict(dt)
        predicted_point = (float(kalman.state[0]), float(kalman.state[1]))
        # A copy, because _take_nearest_blob removes the matched blob from the list.
        blob = _take_nearest_blob(list(blobs), predicted_point, kalman.gate_radius(dt))

        if blob is not None:
            self.recent_residuals.append(_distance(blob.center, predicted_point))
            kalman.correct(blob.center)
            self.last_measurement_timestamp = timestamp
            # state[2:4] is (vx, vy); its length is the speed in px/s.
            self.peak_speed = max(self.peak_speed, math.hypot(*kalman.state[2:4]))

        if timestamp - self.last_measurement_timestamp > LOST_TIMEOUT:
            logger.info("Target lost: no measurement for %.2f s", LOST_TIMEOUT)
            self.reset()
        elif self._has_stopped(kalman, timestamp):
            logger.info("Target dropped: stayed within %d px for %.2f s", MIN_TRAVEL_PX, STATIONARY_TIMEOUT)
            self.reset()
        elif self._is_erratic():
            logger.info(
                "Target dropped: erratic motion, mean prediction error %.0f px",
                sum(self.recent_residuals) / len(self.recent_residuals),
            )
            self.reset()

        return blob is not None

    def _is_erratic(self) -> bool:
        """
        True when the recent measurements jump around instead of following the predicted path.

        What: the FOLLOW-time version of the smoothness test (see CandidateChain.mean_residual).
        Why:  a chain can pass the short confirmation test by chance (e.g. a branch swinging
              one way for a few frames) and then move irregularly. A real object keeps landing
              close to the Kalman prediction; on the internet clips a real drone averaged ~2 px,
              swaying leaves ~21 px.
        How:  once RESIDUAL_WINDOW errors are collected, compares their mean with
              MAX_MEAN_RESIDUAL_PX. Before that, too few errors exist to judge.
        """
        if len(self.recent_residuals) < RESIDUAL_WINDOW:
            return False

        return sum(self.recent_residuals) / len(self.recent_residuals) > MAX_MEAN_RESIDUAL_PX

    def _has_stopped(self, kalman: ConstantAccelerationKalman, timestamp: float) -> bool:
        """
        True once the estimate has stayed within MIN_TRAVEL_PX of one spot for STATIONARY_TIMEOUT.

        What: detects a target that has stopped moving.
        Why:  a hand that enters and then holds still keeps producing a motion blob until the
              background slowly absorbs it, so it would otherwise stay "tracked" indefinitely.
              (Side effect: a hovering drone is dropped too; keeping it needs the appearance
              tracker from the plan.)
        How:  keeps an anchor point. Whenever the estimate moves more than MIN_TRAVEL_PX from
              it, the anchor jumps to the current position and the timer restarts. Distance
              from an anchor is used rather than the Kalman speed, because blob jitter keeps
              the speed estimate noisy even for a target that is not moving.
        """
        position = (float(kalman.state[0]), float(kalman.state[1]))

        # Moved far enough: this becomes the new spot to measure stillness from.
        if _distance(position, self.stationary_anchor) > MIN_TRAVEL_PX:
            self.stationary_anchor = position
            self.stationary_since = timestamp
            return False

        return timestamp - self.stationary_since > STATIONARY_TIMEOUT

    def _result(self, blobs: list[Blob], measured: bool) -> dict:
        """
        Builds the per-frame output dict.

        What: always state, blobs and measured; in FOLLOW also position, velocity,
              acceleration, speed and predicted_path.
        Why:  one place defines the output, so the overlay, the clip evaluator and the
              self-check all read the same fields.
        How:  reads the Kalman state and samples the extrapolated trajectory at 11 times from
              0 to LOOKAHEAD seconds; the last point is the aim point.
        """
        result = {"state": self.state, "blobs": blobs, "measured": measured}
        if self.kalman is None:
            return result

        x, y, vx, vy, ax, ay = self.kalman.state

        # predicted_path samples the extrapolated trajectory at T = 0, 0.1·LOOKAHEAD, ..., LOOKAHEAD.
        result.update(
            position=(x, y),
            velocity=(vx, vy),
            acceleration=(ax, ay),
            speed=math.hypot(vx, vy),
            predicted_path=[self.kalman.predicted_position(LOOKAHEAD * step / 10) for step in range(11)],
        )
        return result


class LatestFrameReader:
    """
    Reads a live source on a background thread and keeps only the newest frame.

    Why: a camera delivers frames at its own pace. If processing one frame takes longer than
    the camera interval, frames pile up in a queue and the tracker falls further and further
    behind real time, which is useless for aiming. Here a reader thread grabs frames as fast
    as they arrive and always overwrites a single slot; the processing loop takes whatever is newest. Frames it was too slow for are simply skipped.
    File sources must not use this, because every frame has to be processed in order.
    """

    def __init__(self, capture: cv2.VideoCapture):
        """
        Starts reading the live source in a background thread.

        What: sets up the shared "newest frame" slot and starts the reader thread.
        Why:  the camera keeps delivering frames whether or not processing keeps up; reading
              continuously in the background is what lets the processing loop always get the
              newest frame instead of a backlog.
        How:  a Condition guards the slot; the daemon thread runs _read_forever().
        """
        self.capture = capture

        self.condition = threading.Condition()
        self.latest: tuple[np.ndarray, float] | None = None  # newest (frame, timestamp) not yet handed out
        self.stopped = False  # set when the source stops delivering frames

        threading.Thread(target=self._read_forever, daemon=True).start()

    def frames(self) -> Iterator[tuple[np.ndarray, float]]:
        """
        Yields the newest (frame, timestamp) each time the processing loop asks; ends when the source stops.

        What: the consumer side of the reader.
        Why:  the processing loop must never work on a stale frame or the same frame twice.
        How:  waits until the slot holds a frame (or the source stopped), takes it and empties
              the slot. Frames that arrived while the loop was busy were already overwritten,
              i.e. dropped on purpose.
        """
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.latest is not None or self.stopped)
                if self.latest is None:
                    return

                # Empty the slot, so the same frame is never processed twice.
                frame_and_timestamp, self.latest = self.latest, None

            yield frame_and_timestamp

    def _read_forever(self):
        """
        Background thread: reads frames as fast as the camera delivers them.

        What: the producer side of the reader.
        Why:  reading must never wait for processing, otherwise frames queue up in the camera
              driver and latency grows.
        How:  each frame is stamped with the monotonic clock on arrival (this timestamp is the
              one dt is computed from for live sources) and overwrites the slot. When the
              source ends, the thread flags it and wakes the consumer so the run can finish.
        """
        while True:
            # VideoCapture.read() blocks until the next frame and returns (ok, BGR image);
            # ok is False when the stream ended or failed.
            ok, frame = self.capture.read()

            # Stamp the frame on arrival; this is the timestamp dt is computed from for live sources.
            timestamp = time.monotonic()

            with self.condition:
                if not ok:
                    logger.warning("Live source stopped delivering frames")
                    self.stopped = True

                    self.condition.notify()
                    return

                self.latest = (frame, timestamp)

                self.condition.notify()


def read_file_frames(capture: cv2.VideoCapture) -> Iterator[tuple[np.ndarray, float]]:
    """
    Yields every frame of a video file, in order, with the timestamp stored in the file.

    What: the frame source for recorded clips.
    Why:  results on a file must be reproducible: the same file must give the same tracks
          no matter how fast the computer is. So every frame is processed (none dropped),
          and dt comes from the video's own timestamps, not the wall clock.
    How:  decodes frame by frame and asks the decoder for each frame's presentation
          timestamp (CAP_PROP_POS_MSEC), converted to seconds.
    """
    while True:
        ok, frame = capture.read()
        if not ok:
            return

        # capture.get(CAP_PROP_POS_MSEC) asks the decoder for the presentation timestamp of the
        # frame just read, in milliseconds since the start of the video; /1000 gives seconds.
        yield frame, capture.get(cv2.CAP_PROP_POS_MSEC) / 1000


def open_source(source: str) -> tuple[cv2.VideoCapture, bool]:
    """
    Opens the video source given on the command line.

    What: accepts a camera index ("0"), a device path (/dev/video2), a stream URL or a
          video file, and reports whether it is live.
    Why:  live and recorded sources must be read differently (newest-frame vs. every frame,
          clock vs. file timestamps), so the caller needs to know which one it has.
    How:  integer-looking strings are passed to OpenCV as camera indices, everything else as
          a path or URL. Anything that is not a regular file is treated as live. Logs the
          size and frame rate the source reports.

    Raises:
        RuntimeError: if the source cannot be opened.
    """
    # cv2.VideoCapture is OpenCV's video reader (decoding via FFmpeg, cameras via V4L2 on
    # Linux). An integer opens camera number N; a string opens a device path (/dev/video2),
    # a stream URL or a video file.
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video source {source!r}")

    # Files are replayed frame by frame in order; anything else (camera, stream) is live.
    is_live = not os.path.isfile(source)

    # capture.get(...) reads properties the source reports about itself. For the phone's
    # virtual camera (v4l2loopback) the reported frame rate is a placeholder, not the real rate.
    logger.info(
        "Opened %s source %s: %dx%d at %.0f fps",
        "live" if is_live else "file",
        source,
        capture.get(cv2.CAP_PROP_FRAME_WIDTH),
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
        capture.get(cv2.CAP_PROP_FPS),
    )
    return capture, is_live


def scale_to_process_width(frame: np.ndarray) -> np.ndarray:
    """
    Resizes a frame to PROCESS_WIDTH pixels wide, keeping its aspect ratio.

    What: downscales every input to a common width.
    Why:  all pixel thresholds (blob areas, gates, travel, residuals) are tuned for this
          size, so results do not depend on the camera resolution; smaller frames also keep
          the pipeline fast enough for real time.
    How:  area-averaging resize (INTER_AREA), the correct anti-aliased way to shrink an
          image, which also averages away some sensor noise before background subtraction.
    """
    # NumPy image shape is (height, width, channels).
    height, width = frame.shape[:2]
    new_height = round(height * PROCESS_WIDTH / width)

    # cv2.resize(image, (new_width, new_height), interpolation=...) resamples the image.
    # INTER_AREA averages all source pixels that fall into each output pixel (a box filter),
    # which is the correct anti-aliased way to shrink an image; it also averages away some
    # sensor noise, which helps background subtraction.
    return cv2.resize(frame, (PROCESS_WIDTH, new_height), interpolation=cv2.INTER_AREA)


def draw_overlay(frame: np.ndarray, result: dict, processing_fps: float):
    """
    Draws the tracker's state onto the frame, in place.

    What: grey boxes for motion blobs, blue boxes for people, a green dot and arrow for the
          position estimate and velocity, red dots for the predicted path and aim point,
          and a status line (state, processing FPS, ignored-blob count, speed,
          measured/predicted).
    Why:  makes every stage of the pipeline visible at once, which is the main way to see
          why the tracker did or did not follow something.
    How:  OpenCV drawing primitives on the processing-size frame; the velocity arrow shows
          the distance covered in 0.1 s.
    """
    # All OpenCV drawing functions paint directly into the image array and need integer pixel
    # coordinates; colours are (B, G, R) tuples; the last number is the line thickness in px
    # (-1 means "filled").

    # cv2.rectangle(image, top_left, bottom_right, colour, thickness): thin grey box around
    # every motion blob.
    for blob in result["blobs"]:
        cv2.rectangle(frame, (blob.x, blob.y), (blob.x + blob.width, blob.y + blob.height), COLOR_BLOB, 1)

    # Thicker blue box around every (expanded) person; blobs inside these are ignored.
    for x1, y1, x2, y2 in result["person_boxes"]:
        cv2.rectangle(frame, _pixel((x1, y1)), _pixel((x2, y2)), COLOR_PERSON, 2)

    status = f"{result['state']}  {processing_fps:.0f} fps"
    if result["cluttered"]:
        status += f"  IGNORED: {len(result['blobs'])} blobs"

    if result["state"] == "FOLLOW":
        x, y = result["position"]
        vx, vy = result["velocity"]

        # cv2.circle(image, centre, radius, colour, thickness): small red dots on every other
        # point of the predicted path, drawn as a dotted line.
        for path_point in result["predicted_path"][1::2]:
            cv2.circle(frame, _pixel(path_point), 2, COLOR_PREDICTION, -1)

        # Big red dot: the predicted aim point LOOKAHEAD seconds ahead.
        cv2.circle(frame, _pixel(result["predicted_path"][-1]), 6, COLOR_PREDICTION, -1)
        # Green dot: the current Kalman position estimate.
        cv2.circle(frame, _pixel((x, y)), 5, COLOR_ESTIMATE, -1)

        # cv2.arrowedLine(image, start, end, colour, thickness): the velocity vector, drawn as
        # long as the distance the target covers in 0.1 s.
        cv2.arrowedLine(frame, _pixel((x, y)), _pixel((x + vx * 0.1, y + vy * 0.1)), COLOR_ESTIMATE, 2)
        status += f"  {result['speed']:.0f} px/s  {'measured' if result['measured'] else 'predicted'}"

    # cv2.putText(image, text, bottom_left_of_text, font, scale, colour, thickness):
    # the status line in the top-left corner.
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)


def run(source: str, show_display: bool, use_person_filter: bool):
    """
    Main loop: reads the source, runs the tracker on every frame, shows the overlay.

    What: connects source, tracker and display until the source ends or q is pressed.
    Why:  this is the program's actual work when started from the command line.
    How:  picks the live or file reader, scales each frame, calls process(), and (unless
          --no-display) draws the overlay with a smoothed processing-FPS figure and handles
          keys. Logs frame count and average rate at the end and releases the camera.
    """
    capture, is_live = open_source(source)
    # Live sources drop stale frames; files are read in full and in order.
    frames = LatestFrameReader(capture).frames() if is_live else read_file_frames(capture)
    tracker = FlyingObjectTracker(use_person_filter)
    frame_count = 0
    smoothed_fps = 0.0

    run_start = time.monotonic()

    for frame, timestamp in frames:
        frame_start = time.monotonic()
        frame = scale_to_process_width(frame)
        result = tracker.process(frame, timestamp)
        frame_count += 1

        if not show_display:
            continue

        # Processing FPS = 1 / time spent on this frame. It jumps around from frame to frame,
        # so it is smoothed with an exponential moving average (90% old value, 10% new) to
        # keep the on-screen number readable.
        smoothed_fps = 0.9 * smoothed_fps + 0.1 / max(time.monotonic() - frame_start, 1e-6)
        draw_overlay(frame, result, smoothed_fps)

        # cv2.imshow(window_name, image) shows the image in a window (created on first call,
        # updated afterwards). The window is only actually repainted inside cv2.waitKey,
        # which _handle_keys calls next.
        cv2.imshow("flytrack prototype", frame)
        if not _handle_keys(tracker, paused_allowed=not is_live):
            break

    elapsed = time.monotonic() - run_start

    logger.info("Processed %d frames in %.1f s (%.0f fps)", frame_count, elapsed, frame_count / max(elapsed, 1e-6))

    # Free the camera so other programs can open it.
    capture.release()

    cv2.destroyAllWindows()


def main():
    """
    Command-line entry point: parses the options and starts the run.

    What: --source (required), --no-display, --no-person-filter.
    Why:  keeps argument handling separate from the processing loop.
    How:  argparse, then run().
    """
    parser = argparse.ArgumentParser(description="Prototype flying-object tracker (static camera).")
    parser.add_argument("--source", required=True, help="device index, /dev/videoN, URL or video file")
    parser.add_argument("--no-display", action="store_true", help="run without the overlay window")
    parser.add_argument("--no-person-filter", action="store_true", help="skip YOLO; people and arms can then be tracked")
    arguments = parser.parse_args()

    run(arguments.source, show_display=not arguments.no_display, use_person_filter=not arguments.no_person_filter)


def _handle_keys(tracker: FlyingObjectTracker, paused_allowed: bool) -> bool:
    """
    Handles the overlay window's keyboard controls. Returns False when the user quits.

    What: q quits, r resets the tracker to WATCH, space pauses and resumes (file sources only).
    Why:  interactive control while watching a clip or the live feed; pausing a live feed
          makes no sense because frames keep arriving.
    How:  polls the keyboard for 1 ms each frame (this poll is also what repaints the
          window). While paused it blocks until space or q.
    """
    # cv2.waitKey(1) waits up to 1 ms for a key press and returns its key code, or -1 if none.
    # It also processes the window's events, which is what actually repaints the imshow window:
    # without it the window would stay blank. "& 0xFF" keeps the lowest 8 bits of the code,
    # which is the plain key value on every operating system (the upper bits carry modifier flags).
    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):
        # Logged so manual resets are not mistaken for tracker decisions.
        logger.info("Manual reset to WATCH")
        tracker.reset()
    elif key == ord(" ") and paused_allowed:
        # cv2.waitKey(0) waits forever for a key. Loop until space (resume) or q (quit).
        while (key := cv2.waitKey(0) & 0xFF) not in (ord(" "), ord("q")):
            pass

    return key != ord("q")


def _extend_chain(
    chain: CandidateChain, point: tuple[float, float], dt: float, residual: float
) -> CandidateChain:
    """
    Returns a new CandidateChain extended by one matched point.

    What: updates the chain's last point, velocity, step count, elapsed time and
          prediction-error total, or restarts the chain at this point if the step was slow.
    Why:  a candidate must move fast on every step, not just on average; a slow step means
          the blob is not (or no longer) a fast mover, so its history is discarded and it
          has to prove itself again from here.
    How:  step velocity = displacement / dt. Below MIN_SPEED: new chain starting here.
          Otherwise: a chain with the new values. The prediction error is only counted if
          the chain already had a velocity, because a brand-new chain predicts "no motion",
          and any real mover would fail that prediction.

    Args:
        chain: the chain being extended.
        point: centre of the blob matched to it this frame.
        dt: seconds since the previous frame.
        residual: distance from the chain's predicted point to `point`, px.
    """
    # Finite-difference velocity of this step: displacement / time, per axis.
    step_velocity = ((point[0] - chain.last_point[0]) / dt, (point[1] - chain.last_point[1]) / dt)

    # math.hypot(vx, vy) = sqrt(vx² + vy²): the speed of this step in px/s.
    if math.hypot(*step_velocity) < MIN_SPEED:
        return CandidateChain(point, point)

    has_velocity = chain.moving_steps > 0
    return CandidateChain(
        first_point=chain.first_point,
        last_point=point,
        velocity=step_velocity,
        moving_steps=chain.moving_steps + 1,
        elapsed_seconds=chain.elapsed_seconds + dt,
        residual_sum=chain.residual_sum + (residual if has_velocity else 0.0),
        residual_steps=chain.residual_steps + has_velocity,
    )


def _take_nearest_blob(
    blobs: list[Blob], target: tuple[float, float], max_distance: float
) -> Blob | None:
    """
    Finds the blob nearest to `target`, removes it from `blobs` and returns it, if it is close enough.

    What: greedy nearest-neighbour data association with a gate.
    Why:  each measurement can explain only one object, so a blob used by one chain (or by
          the Kalman track) must not be reused by another. The distance limit stops a
          far-away blob from being taken as the same object.
    How:  minimum Euclidean distance between blob centres and the target; returns None if
          the list is empty or the nearest blob is farther than max_distance.
    """
    if not blobs:
        return None

    nearest = min(blobs, key=lambda blob: _distance(blob.center, target))
    if _distance(nearest.center, target) > max_distance:
        return None

    # .remove takes the blob out of the caller's list: each blob can be matched to at most one
    # chain per frame (one measurement explains one object).
    blobs.remove(nearest)
    return nearest


def _gate_radius(dt: float) -> float:
    """
    Base association radius for a frame of duration dt, in px.

    What: GATE_PX_PER_SECOND * dt, but at least MIN_GATE_PX.
    Why:  the further an object can move between two frames, the larger the search circle
          must be: 80 px at 60 fps, 40 px at 120 fps for the same physical speed limit.
          The floor keeps the circle usable at very high frame rates, where prediction
          errors from blob jitter (a few px) would otherwise exceed it.
    How:  linear in dt, clamped from below.
    """
    return max(MIN_GATE_PX, GATE_PX_PER_SECOND * dt)


def _transition_matrix(dt: float) -> np.ndarray:
    """
    Builds the constant-acceleration state transition matrix F for a time step dt.

    What: the 6x6 matrix with x_k = F x_(k-1) for the state [x, y, vx, vy, ax, ay]:
        [[1, 0, dt, 0,  dt^2/2, 0     ],
         [0, 1, 0,  dt, 0,      dt^2/2],
         [0, 0, 1,  0,  dt,     0     ],
         [0, 0, 0,  1,  0,      dt    ],
         [0, 0, 0,  0,  1,      0     ],
         [0, 0, 0,  0,  0,      1     ]]
    Why:  a thrown object follows a parabola (constant gravity), which this model
          describes exactly; for other targets the acceleration terms absorb gradual
          changes of velocity. F depends on dt, and real frame intervals vary, so it is
          rebuilt every frame from the measured dt.
    How:  starts from the identity (every value carries over) and fills in the kinematic
          couplings p += v*dt + a*dt^2/2 and v += a*dt for both axes.
    """
    # np.eye(6) is the 6x6 identity matrix (ones on the diagonal): by itself it would carry
    # every state value over unchanged. The loop then fills in the coupling terms above.
    matrix = np.eye(6, dtype=np.float32)
    for axis in range(2):  # 0 = x, 1 = y
        matrix[axis, axis + 2] = dt  # position gains velocity·dt
        matrix[axis, axis + 4] = 0.5 * dt * dt  # position gains ½·acceleration·dt²
        matrix[axis + 2, axis + 4] = dt  # velocity gains acceleration·dt
    return matrix


def _advance(point: tuple[float, float], velocity: tuple[float, float], dt: float) -> tuple[float, float]:
    """
    Where a point moving at `velocity` will be after dt seconds, assuming constant velocity.

    What: p + v * dt per axis.
    Why:  the candidate gate's prediction for where a chain's blob should appear next.
          Over one frame, constant velocity is accurate enough; acceleration only matters
          over longer horizons, which is the Kalman filter's job.
    How:  straight-line extrapolation.
    """
    return (point[0] + velocity[0] * dt, point[1] + velocity[1] * dt)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """
    Euclidean distance between two points, in px.

    What: sqrt(dx^2 + dy^2).
    Why:  the one distance measure used by every test in the tracker (gates, travel,
          residuals, stillness), so they are all consistent.
    How:  math.hypot, which avoids overflow for large values.
    """
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pixel(point: tuple[float, float]) -> tuple[int, int]:
    """
    Rounds a floating-point point to integer pixel coordinates.

    What: (round(x), round(y)).
    Why:  OpenCV's drawing functions only accept integer coordinates, while the tracker
          works in sub-pixel floats.
    How:  rounds each coordinate to the nearest integer.
    """
    return (round(point[0]), round(point[1]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # Global handler: any unexpected error is logged once with its traceback, then the process exits non-zero.
    try:
        main()
    except KeyboardInterrupt:
        # Ctrl+C is a normal way to stop a live run, not an error.
        pass
    except Exception:
        logger.exception("Tracker stopped on an unhandled error")
        sys.exit(1)
