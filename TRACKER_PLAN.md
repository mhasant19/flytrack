# Build spec: "any flying object" tracker (Phase 1: static phone camera)

## 0. Context for the implementer

You are building a small Python program that runs on a desktop/laptop PC (Linux). It finds and follows **any flying or thrown object** in a live video feed, whatever kind of object it is (drone, ball, bird, frisbee, thrown bottle…). It outputs, for every frame:
- the object's position,
- its **velocity and acceleration**,
- a **predicted future position**,
- an **aim error**, which will later drive a motorised pan/tilt camera mount ("turret").

**Phase 1, which this spec covers, uses no turret.** The camera is a **Google Pixel 7 Pro on a fixed stand**, so the camera does not move. Phase 2 (§10) puts the same pipeline on a moving turret. Design for that from the start, but do not build it now.

This is a hobby project, so keep it small and readable. The rough target is a few hundred lines of Python in 2–3 files. Do not add frameworks, class hierarchies, plugin systems or config systems beyond what is described here.

---

## 1. Why this design

| Approach | Problem on its own |
|---|---|
| YOLO object detector | Only finds classes it was trained on. "Any flying object" is not a class, and a held ball looks the same as a thrown one. |
| Motion detection (background subtraction) | Finds *anything* moving and doesn't care what it is, but breaks as soon as the camera moves (Phase 2). |
| Single-object appearance tracker | Follows *whatever* you point it at, even while the camera moves, but needs a starting box and can drift. |

**Combined:** motion detection **finds** a candidate. YOLO is used **only to reject people** (so we don't track someone's arm or body). An appearance tracker **follows** the candidate. A Kalman filter **smooths** the result and gives **velocity, acceleration and prediction**. Each part covers a weakness of the others.

---

## 2. Getting the Pixel 7 Pro camera into the PC

The program must accept any OpenCV-readable source: a device index (`0`), a device path (`/dev/video2`), a URL, or a **video file**. Expose it as a CLI argument. Support these three ways in:

### A. USB via scrcpy (recommended: lowest latency, highest frame rate)
scrcpy ≥ 2.2 can stream the phone's camera itself (Android 12+; the Pixel 7 Pro qualifies) into a Linux virtual webcam.

```bash
# one-time: phone Settings → About → tap Build number 7× → Developer options → USB debugging ON
sudo apt install scrcpy v4l2loopback-dkms        # or install scrcpy from its GitHub releases if the distro version is < 2.2
sudo modprobe v4l2loopback video_nr=2 card_label="Pixel" exclusive_caps=1

scrcpy --list-cameras                             # pick the back main camera id
scrcpy --video-source=camera --camera-facing=back --camera-size=1280x720 --camera-fps=60 \
       --v4l2-sink=/dev/video2 --no-audio --no-video-playback
# then: python flytrack.py --source /dev/video2
```
Check the flag names with `scrcpy --help` for the installed version, since they have changed between releases.

### B. Wi-Fi via an "IP Webcam" Android app (easiest fallback)
Install *IP Webcam* from the Play Store and start the server. The stream is at `http://<phone-ip>:8080/video`. Run `python flytrack.py --source http://<phone-ip>:8080/video`. This has higher latency and a lower frame rate than USB.

### C. Recorded clips (required for development)
Record test clips with the phone's own camera app at **1080p 60 fps** with the phone on the stand, copy them to the PC, and run `python flytrack.py --source clips/ball_throw_01.mp4`.

**All tuning and the self-check must work on files**, so results can be reproduced. When the source is a file, use the video's own timestamps (`CAP_PROP_POS_MSEC`, or frame index ÷ FPS) for `dt`, not the wall clock.

Clips to record (put them in `clips/`, not committed):
- a ball thrown across the frame, at near and far distances,
- a drone flying around, if available,
- a frisbee or other thrown object,
- **negatives**:
  - a person walking through and waving their arms,
  - trees/leaves moving in wind,
  - a light turning on and off,
  - a pet walking on the floor.

---

## 3. Dependencies

```
ultralytics          # YOLO11n, only for person detection. Pulls in opencv-python, numpy, torch.
```
That is all. Use the `opencv-python` package that Ultralytics installs. **Do not install `opencv-contrib-python`**: it conflicts with `opencv-python`. That rules out CSRT/KCF (see §5.4 for the tracker choice).

`yolo11n.pt` downloads automatically on first use.

---

## 4. Files

```
flytrack.py        # the whole pipeline + CLI + display
selfcheck.py       # one synthetic end-to-end test (§8)
requirements.txt
README.md          # how to run with each of the three sources in §2
models/            # downloaded tracker ONNX file(s), git-ignored
clips/             # test videos, git-ignored
```

---

## 5. Pipeline

All processing happens on frames **downscaled to 640 px wide**, keeping the aspect ratio. Draw the overlay on that same frame.

```
frame ─► motion mask ─► blobs ─► person filter ─► candidate gate ─┐
                                                                  ▼
                       ┌────────── WATCH ──(confirmed candidate)──► FOLLOW ──(lost)──┐
                       └─────────────────────────────────────────────────────────────┘
FOLLOW each frame: appearance tracker box (or nearest gated motion blob) ─► Kalman ─► outputs
```

### 5.1 Motion detection (runs every frame in Phase 1)
- `cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=False)`
- Clean the mask: `medianBlur(5)`, then morphological **open** (3×3), then **dilate** (5×5, 2 iterations). Dilation is needed so that a motion-blurred streak becomes one blob instead of several fragments.
- `findContours` → bounding boxes. Keep blobs with area between `MIN_BLOB_AREA = 20 px²` and `MAX_BLOB_FRAC = 0.25` of the frame.
- **Stop the background model learning from the target:** while in FOLLOW, call `apply(frame, learningRate=0)` on frames where the tracked object is in view. Otherwise a slow object that hovers in place gets absorbed into the background.

### 5.2 Person filter
- Run `YOLO("yolo11n.pt").predict(frame, classes=[0], conf=0.35, imgsz=640, verbose=False)` (class 0 = person) **every `PERSON_EVERY = 3` frames**, and reuse the last result in between.
- Reject a blob if its centre lies inside any person box **expanded by 15%** on each side. Hands and held objects sit at the edge of the person box.
- This is the **only** use of YOLO. Do not use YOLO to decide what counts as a target.

### 5.3 Candidate gate (WATCH → FOLLOW)
A blob becomes a confirmed target only when all of these hold:
1. It can be matched across **`CONFIRM_FRAMES = 3`** consecutive frames. Match = the nearest blob in the next frame whose centre is within `GATE_PX = 80` px (scaled by frame `dt`) of the previous centre plus the previous displacement.
2. Its speed is at least **`MIN_SPEED = 60 px/s`** in each of those frames. This rejects flicker, leaves and noise.
3. It passed the person filter in each of those frames.

If several candidates qualify, pick the **fastest**. Then initialise the appearance tracker and the Kalman filter on its box, and switch to FOLLOW.

### 5.4 Appearance tracker (FOLLOW)
- Use **`cv2.TrackerVit`**, which is in the standard `opencv-python` since 4.9. Model: `object_tracking_vittrack_2023sep.onnx` from the OpenCV Zoo repository (`opencv/opencv_zoo`, `models/object_tracking_vittrack/`).
  - Write a small `--download-models` step, or document the manual download.
  - Check the exact file name and URL in the opencv_zoo repo at implementation time.
  - Create it with `params = cv2.TrackerVit_Params(); params.net = path; cv2.TrackerVit_create(params)`.
- On `init`, pad the box by 30% so the tracker gets some surrounding context. Small objects give it too few pixels otherwise.
- Each frame, `ok, box = tracker.update(frame)`. ViT also exposes `getTrackingScore()`. Treat a score below `VIT_MIN_SCORE = 0.3` as not ok.
- **Measurement for the Kalman filter this frame:**
  1. If the tracker is ok **and** its box centre is within the Kalman gate (§5.5) → use the tracker centre.
  2. Otherwise, if a motion blob (after the person filter) is within the gate → use the nearest one, and **re-initialise the tracker** on it. This handles fast, blurry thrown objects that the appearance tracker loses.
  3. Otherwise → no measurement this frame (predict only).
- **Drift check (static camera only):** if the tracker reports ok but no motion blob overlaps its box for `DRIFT_FRAMES = 15` frames, *and* the Kalman speed is above `MIN_SPEED`, assume it has drifted onto the background and drop the track. A hovering drone can legitimately have no motion blob, which is why the speed condition is there.
- **Lost:** no measurement for `LOST_TIMEOUT = 0.5 s` → reset and go back to WATCH.

### 5.5 Kalman filter: constant acceleration
Use `cv2.KalmanFilter(6, 2)`. State: `[x, y, vx, vy, ax, ay]` in pixels, px/s, px/s². Measurement: `[x, y]`.

Transition matrix, rebuilt every frame from the real `dt`:
```
F = [[1,0,dt,0,½dt²,0],
     [0,1,0,dt,0,½dt²],
     [0,0,1,0,dt,0],
     [0,0,0,1,0,dt],
     [0,0,0,0,1,0],
     [0,0,0,0,0,1]]
H = [[1,0,0,0,0,0],[0,1,0,0,0,0]]
```
- Starting values: `Q = diag(1, 1, 50, 50, 500, 500)` and `R = diag(4, 4)`. These **must be tuned on the recorded clips**. Expose them as constants at the top of the file.
- On init: state = `[cx, cy, 0, 0, 0, 0]` with large initial covariance for velocity and acceleration (`P = diag(10, 10, 1e4, 1e4, 1e5, 1e5)`).
- After every `predict()`, if there is no `correct()` this frame, copy `statePre` into `statePost` (and `errorCovPre` into `errorCovPost`). OpenCV does not do this itself, and without it the estimate freezes between measurements.
- **Gate:** accept a measurement only if it is within `max(GATE_PX, 3·sqrt(trace of the position covariance))` of the predicted position.
- **Prediction** at a look-ahead `T`: `p + v·T + ½·a·T²`, with `LOOKAHEAD = 0.25 s` (configurable).

### 5.6 Outputs (every frame)
1. **Overlay window:**
   - all motion blobs (thin grey),
   - person boxes (blue),
   - the tracked box (green),
   - the Kalman position (green dot),
   - the predicted position (red dot) and the predicted path (dotted line from 0 to `LOOKAHEAD`),
   - a velocity arrow,
   - a text block: state (WATCH/FOLLOW), speed in px/s, **required turret rate in °/s** (§5.7), processing FPS, and latency in ms.
   - Keys: `q` quits, `r` resets to WATCH, `space` pauses (file sources).
2. **Aim error**, normalised to −1…1 from the **predicted** position:
   `ex = (px − W/2)/(W/2)`, `ey = (H/2 − py)/(H/2)`, clipped. In WATCH or when lost, output `0,0`.
   If `--udp HOST:PORT` is given, send it as the ASCII string `f"{ex:.3f},{ey:.3f}"` over UDP at the frame rate. That is the exact protocol of the existing turret firmware (§10). Default: off.
3. **CSV log** (`--log out.csv`): `t, state, meas_source(tracker|motion|none), x, y, vx, vy, ax, ay, pred_x, pred_y, ex, ey, proc_ms`. This is the main tuning tool.

### 5.7 Angular rate (sets the Phase 2 hardware requirements)
With the horizontal field of view `HFOV_DEG` and the frame width `W`:
`deg_per_px = HFOV_DEG / W` and `turret_rate = |v| · deg_per_px` (°/s).

- `HFOV_DEG` must be a CLI option, because it depends on the camera, zoom and crop.
- Provide a `--calibrate-fov` helper: print instructions to place two marks a known distance apart at a known distance from the camera, then click them in the frame. Compute `HFOV = 2·atan((d/2)/D)` scaled to the full width.
- Show the peak `turret_rate` per track on screen and in the log. This tells us how fast the Phase 2 motors must be. The existing turret manages only ~100°/s.

---

## 6. Configuration

Put all thresholds from §5 as **UPPER_CASE constants at the top of `flytrack.py`**. Only these are CLI arguments: `--source`, `--hfov`, `--udp`, `--log`, `--no-display`, `--download-models`, `--calibrate-fov`. No config files.

---

## 7. Performance targets (Phase 1)

- ≥ 30 FPS end to end at 640 px wide on a typical laptop CPU. YOLO person detection every 3rd frame is the main cost. If FPS drops, raise `PERSON_EVERY` before anything else.
- Use a capture thread that keeps only the newest frame, **for live sources only**. A file source must process every frame in order, so results can be reproduced.

---

## 8. The one required check: `selfcheck.py`

There is no test framework. `selfcheck.py` uses plain `assert`s on synthetic video and must not need the phone, the network or the YOLO download. Add a `--no-person-filter` code path so it can run without YOLO. The script:

1. Generates ~150 frames at 60 FPS, 640×360: a static textured background (random noise, fixed seed). For the first **30 frames** it shows only the background, so MOG2 can learn it. Then a **12 px filled circle is thrown along a parabola**: `x = 40 + 400·t`, `y = 300 − 350·t + ½·600·t²` (px, px/s, px/s², with t measured from when the ball appears). It leaves through the bottom edge after ~1.3 s.
2. Adds a static distractor (a flickering rectangle that does not move) to check that it is **not** tracked.
3. Runs the pipeline on these frames in memory, with no display.
4. Asserts:
   - the state reaches FOLLOW within **10 frames** of the ball appearing,
   - once FOLLOW has run for 20 frames, the estimated `vx` is within **10%** of 400 and `ay` within **25%** of 600,
   - the 0.25 s look-ahead prediction is within **15 px** of the true future position on ≥ 80% of the frames after that,
   - the distractor never becomes the target,
   - after the ball leaves the frame, the state returns to WATCH within `LOST_TIMEOUT` + 2 frames.

The pipeline must be callable as a function, e.g. `process(frame, t) -> dict`, so `selfcheck.py` can drive it without the display and capture code.

---

## 9. Acceptance criteria (on real clips)

- **Thrown ball** clips: a track is acquired before the ball passes the middle of the frame, and the predicted point (red dot) visibly leads the ball along its arc.
- **Person walking/waving** clips: no FOLLOW is triggered by the person or their arms.
- **Leaves / light switching** clips: no FOLLOW lasting longer than 0.5 s.
- **Drone hovering** (if available): the track is kept while it hovers. The drift check must not drop it.
- `selfcheck.py` passes.

---

## 10. Phase 2 (do not build now; keep the design compatible)

Phase 2 mounts the camera on an existing DIY pan/tilt turret, from the repo `Distributed-Camera-Node-Tracking-System`.

**The existing turret's control interface:**
- A microcontroller (ESP32) listens on **UDP port 3333** for:
  - `"x,y"`: the aim error, −1…1. Positive x turns right, positive y tilts up.
  - `"active"` / `"disabled"`: start / stop tracking.
- It runs its own speed controller on the error. If it receives nothing for 200 ms, it treats the error as 0.

**What Phase 2 changes:**
1. **Motion detection only works while the turret is still.**
   - In WATCH: send `0,0`, and wait `SETTLE = 0.5 s` after any turret movement before trusting the background model. Reset it by recreating MOG2.
   - In FOLLOW: rely on the appearance tracker alone. Disable rule 2 of §5.4 (motion-blob fallback) and the drift check.
2. The turret firmware currently **sweeps the pan motor ("search mode")** after 500 ms of `0,0`. That breaks WATCH, so the firmware must be changed to stay still instead. That change is in the other repo.
3. Camera options: the phone on the turret (USB cable through the mount), or a USB webcam.
4. Use the peak `turret_rate` numbers from the Phase 1 logs to choose motors. The current 28BYJ-48 steppers manage about 100°/s at most. Thrown objects close to the camera need several hundred °/s.

The Phase 1 code supports this already if:
- `process()` takes a `camera_moving: bool` flag (always `False` in Phase 1) that switches off motion detection and the motion fallback,
- the aim error is already computed and can be sent over UDP (§5.6).

---

## 11. Out of scope

- Multiple simultaneous targets (Phase 1 follows one).
- Real-world (metric) position or speed. That needs two cameras and triangulation, which the other repo does.
- Training a custom detector.
- GUI beyond the OpenCV window.
- Running on the phone itself.
