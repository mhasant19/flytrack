"""
Runs the flytrack prototype over video clips and prints one scoreboard line per clip, plus each track.
With --save-video it also writes every clip with the tracker overlay drawn on it, to watch afterwards.

Usage (zsh aliases uv to 'noglob uv', which stops *.mp4 expanding; 'command uv' avoids that):
    command uv run prototype/evaluate_clips.py clips/*.mp4
    command uv run prototype/evaluate_clips.py --tracks clips/drone_050.mp4
    command uv run prototype/evaluate_clips.py --save-video clips/*.mp4   # -> clips/tracked/
"""

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import tracker

DEFAULT_VIDEO_DIR = "clips/tracked"


def evaluate(path: str, show_tracks: bool, video_dir: Path | None):
    """
    Prints frames, number of tracks, % of frames in FOLLOW, % cluttered, and optionally each track's span.

    video_dir: if given, writes <video_dir>/<clip name>_tracked.mp4 with the overlay
    (grey = motion blobs, blue = people, green = estimate and velocity, red = predicted path).
    """
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {path!r} (unexpanded glob? zsh aliases uv to 'noglob uv'; use 'command uv')")

    follower = tracker.FlyingObjectTracker()
    writer = None
    frames = follow_frames = clutter_frames = 0
    tracks = []
    previous_state = "WATCH"

    for frame, timestamp in tracker.read_file_frames(capture):
        frame_start = time.monotonic()
        frame = tracker.scale_to_process_width(frame)
        result = follower.process(frame, timestamp)
        frames += 1
        clutter_frames += result["cluttered"]

        if result["state"] == "FOLLOW":
            follow_frames += 1
            if previous_state == "WATCH":
                tracks.append({"start": timestamp, "at": result["position"], "end": timestamp, "peak": 0.0})
            tracks[-1]["end"] = timestamp
            tracks[-1]["peak"] = max(tracks[-1]["peak"], result["speed"])

        previous_state = result["state"]

        if video_dir is not None:
            writer = writer or _open_writer(video_dir, path, frame, capture)
            _write_annotated_frame(writer, frame, result, timestamp, time.monotonic() - frame_start)

    if writer is not None:
        # VideoWriter.release finalises the MP4 container (writes its index); without it the file is unplayable.
        writer.release()

    print(
        f"{Path(path).name:26s} tracks={len(tracks):3d} follow={follow_frames / frames:4.0%} "
        f"cluttered={clutter_frames / frames:4.0%}"
    )
    if show_tracks:
        for track in tracks:
            x, y = track["at"]
            print(
                f"    {track['start']:6.2f}-{track['end']:6.2f}s ({track['end'] - track['start']:5.2f}s) "
                f"from ({x:3.0f},{y:3.0f}) peak {track['peak']:5.0f} px/s"
            )


def _open_writer(video_dir: Path, clip_path: str, first_frame: np.ndarray, capture: cv2.VideoCapture) -> cv2.VideoWriter:
    """Creates the output video, sized like the processed frames and playing at the source clip's frame rate."""
    video_dir.mkdir(parents=True, exist_ok=True)
    output_path = video_dir / f"{Path(clip_path).stem}_tracked.mp4"
    height, width = first_frame.shape[:2]

    # cv2.VideoWriter encodes frames into a video file. Its arguments:
    #   fourcc     the codec, given as a four-character code. "mp4v" is MPEG-4 Part 2, which
    #              OpenCV's pip build can always encode (H.264 is usually missing for licensing
    #              reasons). It plays in VLC, mpv and most desktop players, but not in browsers.
    #   fps        playback rate; the source clip's own rate (CAP_PROP_FPS), so the output plays
    #              at real speed.
    #   frame size (width, height); every frame written must have exactly this size.
    return cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        capture.get(cv2.CAP_PROP_FPS),
        (width, height),
    )


def _write_annotated_frame(
    writer: cv2.VideoWriter, frame: np.ndarray, result: dict, timestamp: float, processing_seconds: float
):
    """Draws the tracker overlay and the clip time onto the frame, then appends it to the video."""
    tracker.draw_overlay(frame, result, 1 / max(processing_seconds, 1e-6))

    # The clip time under the status line lets the video be matched against --tracks output.
    cv2.putText(frame, f"t={timestamp:6.2f}s", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tracker.COLOR_TEXT, 2)

    # VideoWriter.write encodes one BGR frame and appends it to the file.
    writer.write(frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--tracks", action="store_true", help="also list every track")
    parser.add_argument("--save-video", action="store_true", help="write each clip with the tracker overlay drawn on it")
    parser.add_argument("--video-dir", default=DEFAULT_VIDEO_DIR, help=f"where --save-video writes (default {DEFAULT_VIDEO_DIR})")
    arguments = parser.parse_args()

    logging.disable(logging.CRITICAL)
    video_dir = Path(arguments.video_dir) if arguments.save_video else None
    for clip in arguments.clips:
        evaluate(clip, arguments.tracks, video_dir)
