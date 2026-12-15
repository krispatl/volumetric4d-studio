"""Monocular human pose/landmark tracking worker.

REAL model: MediaPipe Pose Landmarker ("full" variant, `pose_landmarker_full
.task`, downloaded from Google's public, ungated model storage at
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
and stored at `backend/app/models/pose_landmarker_full.task`). This is a
real 3D landmark estimator running on the *actual* video pixels every
frame -- not a canned motion curve.

NOT SMPL-X: SMPL-X requires a gated license/account at smpl-x.is.tue.mpg.de
(see project instructions), so this project uses MediaPipe's BlazePose
model instead. That means we get a 33-point human landmark skeleton with
real single-camera 3D (MediaPipe calls it "world landmarks"), not SMPL-X's
full parametric body+hands+face mesh. This is a real, documented
trade-off, not a stand-in stub.

WHAT YOU GET (per frame, see `PoseFrame`/dict shape below):

  - `detected` (bool): whether MediaPipe actually found a person in *this*
    frame. When False, `landmarks_image`/`landmarks_world` below are a
    carried-over copy of the last frame that *did* have a detection (or a
    neutral T-ish pose for the very first frame if nothing has ever been
    detected yet) -- see "Graceful fallback" below. Check this flag if a
    caller needs to distinguish "real detection" from "held-over guess".

  - `landmarks_image`: 33 x [x, y, z, visibility].
      x, y: normalized image-space coordinates in [0, 1] (0,0 = top-left of
            the frame, 1,1 = bottom-right). Multiply by frame width/height
            to get pixels. This is what you want for pixel-accurate color
            sampling/projection in a later stage.
      z:    relative depth, roughly the same scale as x, more negative =
            closer to the camera. Not metric.
      visibility: MediaPipe's own confidence that this landmark is visible,
            in [0, 1].

  - `landmarks_world`: 33 x [x, y, z].
      Real-world-scale (approximately meters) 3D coordinates, roughly
      hip-center-relative. Empirically verified sign convention (see
      research/REAL_INTEGRATION_LOG.md "Pose Estimation" section for the
      numbers this was checked against): +y is DOWN (e.g. ankles have a
      larger/more-positive y than the nose), x is left/right, z is
      forward/back relative to the body, all roughly metric scale for an
      adult human (shoulder-to-hip is order ~0.3-0.5 units). This is the
      one to use for actually posing/scaling a 3D figure.

  - `landmark_names`: the 33 MediaPipe/BlazePose landmark names in index
    order (same list as module-level `POSE_LANDMARK_NAMES`), included in
    every frame dict so a downstream consumer never has to import this
    module just to know what index 15 means.

  - `num_poses_detected` (int): how many separate people MediaPipe found in
    the raw frame (we always request/keep only the highest-confidence one
    in `landmarks_*`, but this tells you if there was ambiguity).

Graceful fallback / no-detection handling:
  MediaPipe returns zero landmark sets on frames with no clear person (e.g.
  motion blur, subject stepping out of frame, empty scene -- verified with
  a person-free test image, see log). Per project instructions this must
  never crash the pipeline and must not fabricate a plausible-looking-but-
  fake detection silently: `estimate_pose`/`estimate_poses_for_clip` reuse
  the last known-good landmarks (translated by nothing -- a literal hold,
  not an extrapolation) and set `detected=False` so callers can tell.
  Before any detection has ever succeeded (e.g. frame 0 has no person), the
  fallback is a neutral standing T-ish pose (`_NEUTRAL_WORLD_LANDMARKS`).

Two entry points, mirroring `matting.py`'s pattern:

  - `estimate_pose(frame_path, frame_index, total_frames)` -- kept
    signature-compatible with the existing `stage_preprocess.py` call site.
    Runs MediaPipe in stateless IMAGE mode (no cross-frame smoothing from
    MediaPipe itself) but still layers the last-known-good fallback above
    via simple module-level state, assuming (as the current call site does)
    that frame_index==0 marks the start of a new, sequentially-processed
    clip. Not safe for concurrent clips in flight on the same process; use
    `PoseTracker`/`estimate_poses_for_clip` for that.

  - `PoseTracker` / `estimate_poses_for_clip(frame_paths)` -- sequence-aware:
    runs MediaPipe in VIDEO mode (real monotonic-timestamp temporal
    filtering built into the model itself) over a whole clip, and is the
    one a future integration pass should prefer, exactly like
    `matting.estimate_masks_for_clip`.

Performance note: MediaPipe's Python/Windows build here uses the CPU
XNNPACK delegate (~25ms/frame on this machine's CPU for the "full" model
variant), not the RTX 5060 -- MediaPipe's GPU delegate isn't available for
this Python/OS combination. That's fine for a preprocessing stage but is a
real, documented limitation (unlike RVM matting and torch, this stage does
NOT use the GPU).
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

NUM_LANDMARKS = 33

# BlazePose/MediaPipe Pose Landmarker's 33 landmarks, in index order.
POSE_LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"

# A neutral standing pose (world-space, hip-centered, +y down -- see module
# docstring) used only when NO detection has ever succeeded yet (e.g. the
# very first frame of a clip has no visible person). Rough, not anatomical
# perfection -- it just needs to be a plausible, inert starting pose.
_NEUTRAL_WORLD_LANDMARKS = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
_NEUTRAL_WORLD_LANDMARKS[0] = [0.0, -0.65, 0.0]  # nose
_NEUTRAL_WORLD_LANDMARKS[11] = [0.18, -0.45, 0.0]  # left_shoulder
_NEUTRAL_WORLD_LANDMARKS[12] = [-0.18, -0.45, 0.0]  # right_shoulder
_NEUTRAL_WORLD_LANDMARKS[15] = [0.20, -0.05, 0.0]  # left_wrist
_NEUTRAL_WORLD_LANDMARKS[16] = [-0.20, -0.05, 0.0]  # right_wrist
_NEUTRAL_WORLD_LANDMARKS[23] = [0.09, 0.0, 0.0]  # left_hip
_NEUTRAL_WORLD_LANDMARKS[24] = [-0.09, 0.0, 0.0]  # right_hip
_NEUTRAL_WORLD_LANDMARKS[27] = [0.10, 0.85, 0.0]  # left_ankle
_NEUTRAL_WORLD_LANDMARKS[28] = [-0.10, 0.85, 0.0]  # right_ankle
_NEUTRAL_IMAGE_LANDMARKS = np.zeros((NUM_LANDMARKS, 4), dtype=np.float32)
_NEUTRAL_IMAGE_LANDMARKS[:, :3] = 0.5
_NEUTRAL_IMAGE_LANDMARKS[:, 3] = 0.0  # visibility 0 -- flags "not a real reading"

# ---------------------------------------------------------------------------
# Model loading (lazy, cached, thread-safe) -- mirrors matting.py's pattern.
# ---------------------------------------------------------------------------

_IMAGE_LANDMARKER = None
_LOCK = threading.Lock()

# Real cross-module ordering hazard, see research/REAL_INTEGRATION_LOG.md
# ("Integration & Test" phase's "real debugging story" + later adversarial-
# verification findings): constructing a MediaPipe landmarker BEFORE
# torch/CUDA has been touched in this process, then loading torch/CUDA
# afterward (matting.py's RVMMatting/_load_rvm), was observed to hang the
# process indefinitely on this machine. This flag lets matting.py's
# _load_rvm() detect that hazard and fail loudly with a clear message
# instead of silently risking a hang -- see mediapipe_initialized() below.
# It does NOT change the real, already-correct call order in
# stage_preprocess.py (RVMMatting constructed before PoseTracker); it only
# guards against a FUTURE caller getting that order wrong.
_MEDIAPIPE_INITIALIZED = False


def mediapipe_initialized() -> bool:
    """True once this process has constructed a real MediaPipe landmarker
    (via _make_landmarker, the single real chokepoint both PoseTracker and
    the stateless estimate_pose() path go through). Checked by
    matting.py's _load_rvm() before it loads torch/CUDA for the first time
    -- see that function's own comment for the real hazard this guards."""
    return _MEDIAPIPE_INITIALIZED


def _make_landmarker(running_mode, *, num_poses=1, segmentation=False):
    global _MEDIAPIPE_INITIALIZED
    from mediapipe.tasks.python import vision, core

    if not _MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"pose_landmarker model not found at {_MODEL_PATH}. Download it with:\n"
            "  curl -L -o \"" + str(_MODEL_PATH) + "\" "
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/1/pose_landmarker_full.task"
        )
    options = vision.PoseLandmarkerOptions(
        base_options=core.base_options.BaseOptions(model_asset_path=str(_MODEL_PATH)),
        running_mode=running_mode,
        num_poses=num_poses,
        output_segmentation_masks=segmentation,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    _MEDIAPIPE_INITIALIZED = True  # real: a landmarker now genuinely exists in this process
    return landmarker


def _get_image_landmarker():
    """Lazily create the process-wide stateless (IMAGE mode) landmarker."""
    global _IMAGE_LANDMARKER
    if _IMAGE_LANDMARKER is not None:
        return _IMAGE_LANDMARKER
    with _LOCK:
        if _IMAGE_LANDMARKER is None:
            from mediapipe.tasks.python import vision
            _IMAGE_LANDMARKER = _make_landmarker(vision.RunningMode.IMAGE)
    return _IMAGE_LANDMARKER


def _landmarks_to_arrays(result) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Extract (image_landmarks[33,4], world_landmarks[33,3], num_poses) from a
    MediaPipe PoseLandmarkerResult. Returns (None, None, 0) if nobody detected."""
    n = len(result.pose_landmarks)
    if n == 0:
        return None, None, 0
    img_lm = result.pose_landmarks[0]
    world_lm = result.pose_world_landmarks[0]
    image_arr = np.array(
        [[p.x, p.y, p.z, p.visibility] for p in img_lm], dtype=np.float32
    )
    world_arr = np.array([[p.x, p.y, p.z] for p in world_lm], dtype=np.float32)
    return image_arr, world_arr, n


def _frame_dict(image_arr: np.ndarray, world_arr: np.ndarray, detected: bool, num_poses: int) -> dict:
    return {
        "detected": detected,
        "landmarks_image": image_arr.tolist(),
        "landmarks_world": world_arr.tolist(),
        "landmark_names": POSE_LANDMARK_NAMES,
        "num_poses_detected": num_poses,
    }


# ---------------------------------------------------------------------------
# Sequence-aware, real-temporal-filtering tracker (preferred for a whole clip)
# ---------------------------------------------------------------------------

class PoseTracker:
    """Runs MediaPipe Pose Landmarker in VIDEO mode across one clip.

    VIDEO mode gives MediaPipe real cross-frame temporal filtering (it
    requires strictly increasing timestamps, which is also what makes this
    a real "tracker" and not 60 independent single-image guesses). Also
    layers the last-known-good fallback described in the module docstring
    on top, since MediaPipe itself still returns zero detections on
    genuinely person-free frames.

    Usage:
        tracker = PoseTracker()
        for frame_path in sorted(frame_paths):
            pose = tracker.step(frame_path)
        tracker.close()  # release the native landmarker when finished
    """

    def __init__(self):
        from mediapipe.tasks.python import vision
        self._landmarker = _make_landmarker(vision.RunningMode.VIDEO)
        self._timestamp_ms = 0
        self._last_good_image: np.ndarray = _NEUTRAL_IMAGE_LANDMARKS.copy()
        self._last_good_world: np.ndarray = _NEUTRAL_WORLD_LANDMARKS.copy()
        self._ever_detected = False

    def reset(self) -> None:
        """Start a new, unrelated clip: fresh landmarker (VIDEO mode enforces
        monotonic timestamps for its lifetime, so we can't just rewind it)
        and fresh last-known-good state."""
        if self._landmarker is not None:
            self._landmarker.close()
        from mediapipe.tasks.python import vision
        self._landmarker = _make_landmarker(vision.RunningMode.VIDEO)
        self._timestamp_ms = 0
        self._last_good_image = _NEUTRAL_IMAGE_LANDMARKS.copy()
        self._last_good_world = _NEUTRAL_WORLD_LANDMARKS.copy()
        self._ever_detected = False

    def close(self) -> None:
        """Release the native MediaPipe landmarker without creating another."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def step(self, frame_path: Path, frame_interval_ms: int = 33) -> dict:
        import mediapipe as mp

        if self._landmarker is None:
            raise RuntimeError("PoseTracker is closed")

        img = mp.Image.create_from_file(str(frame_path))
        result = self._landmarker.detect_for_video(img, self._timestamp_ms)
        self._timestamp_ms += frame_interval_ms

        image_arr, world_arr, num_poses = _landmarks_to_arrays(result)
        if image_arr is None:
            # No person in this frame -- hold the last known-good pose.
            return _frame_dict(self._last_good_image, self._last_good_world, False, 0)

        self._last_good_image = image_arr
        self._last_good_world = world_arr
        self._ever_detected = True
        return _frame_dict(image_arr, world_arr, True, num_poses)


def estimate_poses_for_clip(frame_paths: list[Path]) -> list[dict]:
    """Sequence-aware convenience wrapper: real MediaPipe VIDEO-mode tracking
    (with real temporal filtering) plus last-known-good fallback across a
    whole clip. Prefer this over calling `estimate_pose` in a per-frame loop,
    exactly as `matting.estimate_masks_for_clip` is preferred over per-frame
    `estimate_mask` calls -- see that module's docstring for the same pattern.
    """
    tracker = PoseTracker()
    try:
        return [tracker.step(p) for p in frame_paths]
    finally:
        tracker.close()


# ---------------------------------------------------------------------------
# Stateless-per-call entry point (kept for signature compatibility with the
# existing stage_preprocess.py call site)
# ---------------------------------------------------------------------------

_last_good_image_global: np.ndarray = _NEUTRAL_IMAGE_LANDMARKS.copy()
_last_good_world_global: np.ndarray = _NEUTRAL_WORLD_LANDMARKS.copy()
_estimate_pose_lock = threading.Lock()


def estimate_pose(frame_path: Path, frame_index: int, total_frames: int) -> dict:
    """Return a real per-frame landmark dict for `frame_path`. See module
    docstring for the full field reference (`landmarks_image`,
    `landmarks_world`, `detected`, `landmark_names`, `num_poses_detected`).

    Runs MediaPipe in stateless IMAGE mode (no MediaPipe-internal temporal
    filtering -- each call is an independent detection on real pixels) plus
    a simple module-level last-known-good fallback for graceful handling of
    frames with no detected person. `frame_index == 0` resets that
    fallback state, on the assumption (matching the current
    `stage_preprocess.py` call site) that callers invoke this in order,
    frame 0..total_frames-1, for one clip at a time. For overlapping/
    concurrent clips, or to get MediaPipe's real cross-frame temporal
    filtering, use `PoseTracker`/`estimate_poses_for_clip` instead.
    """
    global _last_good_image_global, _last_good_world_global
    import mediapipe as mp

    with _estimate_pose_lock:
        if frame_index == 0:
            _last_good_image_global = _NEUTRAL_IMAGE_LANDMARKS.copy()
            _last_good_world_global = _NEUTRAL_WORLD_LANDMARKS.copy()

        landmarker = _get_image_landmarker()
        img = mp.Image.create_from_file(str(frame_path))
        result = landmarker.detect(img)
        image_arr, world_arr, num_poses = _landmarks_to_arrays(result)

        if image_arr is None:
            return _frame_dict(_last_good_image_global, _last_good_world_global, False, 0)

        _last_good_image_global = image_arr
        _last_good_world_global = world_arr
        return _frame_dict(image_arr, world_arr, True, num_poses)


# ---------------------------------------------------------------------------
# Standalone test: run over a real frame sequence and print real, varying
# per-landmark coordinates across frames (not a canned pattern).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import time

    frames_dir = Path(
        sys.argv[1] if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent.parent / "sessions" / "4f8d1bdfb85d" / "frames"
    )
    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        raise SystemExit(f"No frames found in {frames_dir}")

    print(f"Running PoseTracker (real MediaPipe VIDEO-mode tracking) over "
          f"{len(frame_paths)} real frames from {frames_dir} ...")
    t0 = time.time()
    poses = estimate_poses_for_clip(frame_paths)
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.2f}s ({len(frame_paths) / elapsed:.1f} fps)\n")

    n_detected = sum(1 for p in poses if p["detected"])
    print(f"Frames with a real detection: {n_detected}/{len(poses)}\n")

    watch = {"nose": 0, "left_wrist": 15, "right_wrist": 16, "left_ankle": 27}
    header = "frame  " + "  ".join(
        f"{name:>12s}(x,y,z world)" for name in watch
    )
    print(header)
    for i in range(0, len(poses), 5):
        p = poses[i]
        row = [f"{i:5d}"]
        for name, idx in watch.items():
            x, y, z = p["landmarks_world"][idx]
            row.append(f"({x:+.3f},{y:+.3f},{z:+.3f})")
        flag = "" if p["detected"] else "  [NO DETECTION -- held last-good]"
        print("  ".join(row) + flag)

    print("\nSanity check: same landmark index, across frames, should move "
          "continuously and non-trivially if real motion is being tracked.")
    xs = [p["landmarks_world"][15][0] for p in poses]  # left wrist x
    print(f"left_wrist world-x across all frames: min={min(xs):+.3f} "
          f"max={max(xs):+.3f} range={max(xs) - min(xs):.3f} "
          f"(range==0.0 would indicate a static/fake signal)")
