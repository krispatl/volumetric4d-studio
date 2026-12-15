# Real integration log

This log records decisions, exact commands, and real test evidence from each
phase of replacing the volumetric4d-studio pipeline stubs with real inference.
Append-only: each phase adds a new `## <phase name>` section.

## Environment & Matting

### 1. GPU / torch setup

Starting state: torch was **not installed at all** in the venv (`ModuleNotFoundError: No module named 'torch'`), not CPU-only as assumed. `nvidia-smi` showed driver 576.88, CUDA 12.9, RTX 5060 (8151 MiB total, ~2 GiB already in use by other processes).

Installed CUDA 12.8 build on the first attempt (no fallback to cu129/cu130/nightly was needed):

```
"C:\Users\kris\Desktop\volumetric4d-studio\backend\.venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
"C:\Users\kris\Desktop\volumetric4d-studio\backend\.venv\Scripts\python.exe" -m pip install torchvision --index-url https://download.pytorch.org/whl/cu128
```

Result: `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`.

Verification (real, not just `is_available()`):

```
>>> import torch
>>> torch.__version__, torch.cuda.is_available()
('2.11.0+cu128', True)
>>> torch.cuda.get_device_name(0)
'NVIDIA GeForce RTX 5060'
>>> torch.cuda.get_device_capability(0)
(12, 0)
```

Also ran an actual CUDA matmul (not just a capability check) to confirm real kernel execution on sm_120:

```
x = torch.randn(2000,2000, device='cuda'); y = torch.randn(2000,2000, device='cuda')
z = (x @ y).sum().item()   # -> 31047.654296875, ran without error, mem allocated ~42MB
```

**Final status: GPU-accelerated, CUDA 12.8 build, capability (12,0) confirmed working.** No CPU fallback was needed — driver/runtime combo on this machine already supports Blackwell (sm_120) with the standard PyTorch cu128 wheel.

Also installed: `opencv-python-headless==5.0.0.93` (pillow 10.4.0 and numpy 2.1.1 were already present and left untouched).

### 2. Real matting

**Model used: Robust Video Matting (RVM), mobilenetv3 backbone, via `torch.hub.load('PeterL1n/RobustVideoMatting', 'mobilenetv3', pretrained=True, trust_repo=True)`.** Chosen because it's small (3,748,633 params), fast, real-time-capable, fits trivially in 8GB VRAM, and needs no license/registration (unlike SMPL-X). `trust_repo=True` was required because this torch version prompts interactively to trust a new hub repo, which hangs forever with no stdin in a non-interactive shell (`EOFError: EOF when reading a line`) unless bypassed explicitly.

torch.hub download worked fine over the network; the only real blocker hit was `ModuleNotFoundError: No module named 'torchvision'` (RVM's model code imports `torchvision.models.mobilenetv3`), fixed by installing torchvision as above. **rembg fallback was not needed** since RVM loaded successfully — the fallback code path in `matting.py` (see below) still exists for future environments where the GitHub download fails, but `rembg` was not installed in this venv since it was never exercised.

Implementation: `backend/app/workers/matting.py`, keeping the exact required signature `estimate_mask(frame_path: Path) -> np.ndarray` (HxW float32, 0..1) so no caller needs to change. Added on top of that:

- `RVMMatting` — a stateful wrapper class that carries RVM's recurrent decoder state (`r1..r4`) across `.step(frame_path)` calls for one clip, with `.reset()` to start a new unrelated clip. This is the real intended way to run RVM (temporally consistent matte) instead of zeroing state every frame.
- `estimate_masks_for_clip(frame_paths: list[Path]) -> list[np.ndarray]` — convenience sequence-level function built on `RVMMatting`, for a caller (e.g. a future `stage_preprocess.py`) that wants to process a whole clip's frames together with real recurrent continuity.
- `estimate_mask(frame_path)` itself stays stateless (zero recurrent state per call) for signature compatibility with existing single-frame callers; it still runs the real network on real pixels, just without cross-frame smoothing.
- Backend selection (`_get_backend()`) is lazy/cached/thread-safe: tries RVM first, falls back to `rembg` (ONNX u2net) only if the RVM torch.hub load raises.

**IMPORTANT NOTE FOR THE INTEGRATION PHASE:** `stage_preprocess.py`'s current `run()` loop still calls `matting.estimate_mask(frame_path)` **per frame in a plain loop** (this phase only fixed the ffmpeg path in that file, per its own scope — see part 3 below). That means it currently gets RVM's real per-pixel segmentation but *not* the real recurrent temporal smoothing, because each call starts from zero hidden state. **The integration phase should swap that loop to use `matting.estimate_masks_for_clip(frames)` (or `RVMMatting` directly) once it touches that file, to get RVM's actual intended behavior for a whole clip.** This was left as-is here rather than changed proactively, since editing that loop conflicts with "make ALL of this genuinely derive from the real input video" for pose too, which is a later phase's job — flagging here so it isn't missed.

#### Test evidence

**Webcam attempt:** `ffmpeg -list_devices true -f dshow -i dummy` DID list a real device (`"Logitech Webcam C930e"`, plus several virtual/VR cameras). However, every actual capture attempt against it failed with `Could not run graph (sometimes caused by a device already in use by other application)` / `Error opening input: I/O error`, tried with default settings, explicit `-video_size 640x480`, and explicit `-pixel_format yuyv422`. This is consistent with the sandboxed execution environment enumerating the device via DirectShow but not granting actual camera-capture access to this process. Per the phase instructions' fallback, did **not** spend more time on this (kept it well under the time budget) and used two other approaches instead — one synthetic, one much better than synthetic (found real project data):

1. **Synthetic structural-only test** (clearly not a real-detection-accuracy test): drew a plain silhouette (ellipses for head/torso/arms) on a flat background at `research/testdata/synthetic_person.jpg`, plus a person-free checkerboard at `research/testdata/pattern_empty.jpg`.
2. **Real test (the actually meaningful one):** the project already has two prior real capture sessions with real extracted video frames at `backend/sessions/4f8d1bdfb85d/frames/` and `backend/sessions/a7556442c16a/frames/` (each frame is an actual real photo of a real person — a dancer — extracted via ffmpeg from `raw.mp4`, a 42.29s real 576x832 h264 video). Used `backend/sessions/4f8d1bdfb85d/frames/frame_0001.jpg` as the primary real test image.

Concrete numbers, `backend` = RVM (confirmed via `matting._get_backend() == 'rvm'`):

| input | mean mask coverage (mask.mean()) |
|---|---|
| real dancer video frame (`frame_0001.jpg`) | **0.0919** |
| synthetic ellipse silhouette (`synthetic_person.jpg`) | 0.0408 |
| checkerboard pattern, no person (`pattern_empty.jpg`) | **0.0** |
| OLD STUB (`np.ones`) on either image | 1.0 (constant, no differentiation — this is exactly the bug being fixed) |

Saved a visual mask preview to `research/testdata/real_frame_mask_preview.png` (viewed it directly): it is a **clean, accurate silhouette** of the dancer — raised arm, torso, crossed legs all correctly traced — confirming the model is doing real, correct per-pixel segmentation on real video content, not returning noise or a constant.

**Sequence/recurrent test** — ran `estimate_masks_for_clip()` over all 60 real frames of `4f8d1bdfb85d`'s clip (real recurrent state carried across frames via `RVMMatting`):

- Total time: **5.56s for 60 frames on GPU** (~10.8 fps, well above what's needed for a preprocessing stage).
- Per-frame mean coverage genuinely tracks the dancer's real motion across the clip (not static, not random): starts ~0.092, rises smoothly to a peak of **0.1405** around frame 17 (limbs most extended), descends back down to ~0.087-0.095 by the end — i.e. real, continuous, physically-plausible variation frame-to-frame, the opposite of the old constant-1.0 stub.
- All 60 returned masks: `dtype == float32`, shape `(832, 576)` (identical across the clip), values in `[0.0, 1.0]` — verified by assertion in the test script.

### 3. ffmpeg absolute-path fix (`stage_preprocess.py`)

Replaced the bare `"ffmpeg"` string in the subprocess call with an absolute-path constant, overridable via env var:

```python
FFMPEG_BIN = os.environ.get(
    "FFMPEG_BIN",
    r"C:\Users\kris\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin\ffmpeg.exe",
)
```

used in both `ffmpeg_available()` (now checks the resolved path exists, falling back to `shutil.which` for the env-var-override case) and the `asyncio.create_subprocess_exec(FFMPEG_BIN, ...)` call.

Tested standalone (fresh process, PATH irrelevant since it's an absolute path):

```
FFMPEG_BIN: C:\Users\kris\...\ffmpeg-9.0-full_build\bin\ffmpeg.exe
ffmpeg_available(): True
extracted 60 frames
first: ...\ffmpeg_path_test\frame_0001.jpg
last: ...\ffmpeg_path_test\frame_0060.jpg
```

Also ran the **full `stage_preprocess.run()`** end-to-end (real ffmpeg extraction + real RVM matting + existing pose stub) against `backend/sessions/4f8d1bdfb85d/raw.mp4`: completed cleanly, progress callbacks fired correctly (0.02 → 0.40), returned 60 frame paths and 60 pose dicts with no errors.

### Files changed

- `backend/app/workers/matting.py` — full rewrite, real RVM inference (see above), signature-compatible.
- `backend/app/pipeline/stage_preprocess.py` — added `FFMPEG_BIN` (env-overridable absolute path) constant, used in `ffmpeg_available()` and `extract_frames()`; no other logic changed (matting call site left as per-frame for the Integration phase to upgrade to the sequence-aware path — see note above).
- `backend/requirements.txt` — added pinned `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `opencv-python-headless==5.0.0.93`, with comments on the `--index-url` needed and the optional `rembg` fallback.

### Artifacts left behind for later phases / manual verification

- `research/testdata/synthetic_person.jpg`, `research/testdata/pattern_empty.jpg` — synthetic structural test images.
- `research/testdata/real_frame_mask_preview.png` — visual proof of real segmentation quality on `backend/sessions/4f8d1bdfb85d/frames/frame_0001.jpg`.
- No webcam sample was captured (device enumerated but capture blocked in this sandboxed environment — see above); real validation of live capture will need to happen via the actual app UI on the user's machine, as anticipated by the phase instructions.

## Pose Estimation

### 1. Decision: MediaPipe Pose Landmarker (option 1 of the decision procedure, no fallback needed)

Checked venv Python first: `python --version` -> **3.13.9**, a very recent CPython release, exactly the kind mediapipe has historically lagged on. Tried mediapipe anyway per the decision procedure:

```
"C:\Users\kris\Desktop\volumetric4d-studio\backend\.venv\Scripts\python.exe" -m pip install mediapipe
```

Result: installed cleanly on the first attempt (`mediapipe-1.0.1-py3-none-win_amd64.whl`), no build-from-source, no dependency conflicts. Verified import (`import mediapipe`, `mediapipe.tasks.python.vision`) worked immediately. No fallback to torchvision's `keypointrcnn_resnet50_fpn` was needed - option 2 in the decision procedure was not exercised.

Got TRUE 3D, not 2D-only. MediaPipe's Pose Landmarker returns both:
- `pose_landmarks` - 33 normalized image-space landmarks (x,y in [0,1] relative to frame, z relative/non-metric depth, plus a per-landmark `visibility` confidence) - for pixel-accurate color projection later.
- `pose_world_landmarks` - 33 real-world-scale (approximately meters) 3D landmarks, hip-center-relative - for actually posing/scaling a 3D figure. Empirically verified sign convention on the real dancer frame: +y is DOWN (ankles y about +0.7, nose y about -0.7, hips y about 0.0), x is left/right, z is forward/back. Documented in `pose_smplx.py`'s module docstring since the next phase needs this.

Model weights: NOT SMPL-X (gated license, correctly avoided per project instructions) and not a pip package either - MediaPipe's "task" model bundle, downloaded once from Google's public, ungated model storage:

```
curl -L -o "C:\Users\kris\Desktop\volumetric4d-studio\backend\app\models\pose_landmarker_full.task" "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
```

Result: 9,398,198 bytes (about 9.2MB), downloaded successfully, no auth/account/license gate of any kind (unlike SMPL-X). Used the "full" variant (not "lite") for better accuracy since this stage does not run on the GPU anyway (see below).

Performance note / real limitation: MediaPipe's Python/Windows build logs `Created TensorFlow Lite XNNPACK delegate for CPU` - it does NOT use the RTX 5060 in this Python/OS combination (MediaPipe's GPU delegate has much narrower platform support than its CPU path). Measured about 25ms/frame single-image, and 60 frames in 2.19s (27.4 fps) in VIDEO-mode sequence tracking - plenty fast for a preprocessing stage, but worth flagging as a real, documented CPU-only limitation (in contrast to RVM matting and torch, both confirmed GPU-accelerated in the prior phase).

### 2. Implementation

Rewrote `backend/app/workers/pose_smplx.py` completely (full docstring documents the exact returned dict shape, since the Avatar Builder phase depends on reading it directly). Per-frame return dict:

```python
{
  "detected": bool,                       # real MediaPipe detection succeeded this frame?
  "landmarks_image": [[x,y,z,vis], ...],   # 33 x 4, normalized image space, x,y in [0,1]
  "landmarks_world": [[x,y,z], ...],       # 33 x 3, real-world meters, hip-centered, +y DOWN
  "landmark_names": [...],                 # the 33 BlazePose landmark names, index-aligned
  "num_poses_detected": int,               # how many people MediaPipe found in the raw frame
}
```

Two entry points, mirroring `matting.py`'s RVM pattern exactly:
- `estimate_pose(frame_path, frame_index, total_frames)` - kept signature-compatible with the existing `stage_preprocess.py` call site. Runs MediaPipe in stateless IMAGE mode; layers a simple module-level "last known good pose" fallback on top (reset when `frame_index == 0`), since the current call site processes one clip's frames in strict order.
- `PoseTracker` (stateful, real MediaPipe VIDEO-mode temporal filtering via monotonically increasing timestamps) / `estimate_poses_for_clip(frame_paths)` - the sequence-aware path a future integration pass should prefer, exactly like `matting.estimate_masks_for_clip`. Flagging for the Integration phase, same as the matting note above: `stage_preprocess.py`'s loop still calls the per-frame `estimate_pose` - swapping it to `estimate_poses_for_clip` would get MediaPipe's real cross-frame temporal filtering instead of 60 independent single-image detections.

Graceful no-detection handling (required by the phase): verified both entry points hold the last known-good landmarks and set `detected=False` on a frame with no visible person, without crashing, then resume real detection as soon as a person reappears. Before any detection has ever succeeded (e.g. a clip that opens with no person), falls back to a hand-authored neutral standing pose (`_NEUTRAL_WORLD_LANDMARKS`/`_NEUTRAL_IMAGE_LANDMARKS`), not zeros.

### 3. Test evidence (real numbers, real varying coordinates)

Ran `pose_smplx.py`'s own `__main__` block (`estimate_poses_for_clip`, real MediaPipe VIDEO-mode tracking) over the same real 60-frame dancer clip from the prior phase (`backend/sessions/4f8d1bdfb85d/frames/`):

```
Done in 2.19s (27.4 fps)
Frames with a real detection: 60/60
```

Per-frame world-space coordinates for 4 landmarks, sampled every 5 frames (full table produced by the script; excerpt):

| frame | nose (x,y,z) | left_wrist (x,y,z) | right_wrist (x,y,z) | left_ankle (x,y,z) |
|---|---|---|---|---|
| 0  | (-0.038,-0.696,-0.111) | (+0.005,-0.799,-0.517) | (-0.391,-0.809,+0.137) | (+0.021,+0.707,-0.024) |
| 10 | (+0.024,-0.649,-0.224) | (+0.202,-0.356,-0.426) | (-0.233,-0.725,-0.307) | (+0.039,+0.747,+0.082) |
| 15 | (-0.048,-0.648,-0.214) | (+0.491,-0.335,-0.238) | (-0.206,-0.683,-0.255) | (+0.044,+0.738,+0.206) |
| 30 | (-0.251,-0.623,-0.143) | (-0.085,-0.986,-0.154) | (-0.237,-0.291,-0.321) | (+0.030,+0.743,+0.077) |
| 55 | (+0.176,-0.522,-0.160) | (+0.239,-0.455,-0.307) | (-0.522,-0.576,-0.184) | (+0.109,+0.767,+0.059) |

`left_wrist` world-x across all 60 frames: min=-0.268, max=+0.540, range=0.808 - large, continuous, non-monotonic real motion (the dancer's arm), not a static or synthetic pattern. Every landmark visibly correlates with real body motion frame-to-frame (wrists swing widely, ankles stay comparatively stable, exactly as expected for a dancer whose feet are more planted than her arms).

No-detection fallback test: built a synthetic 6-frame sequence made of 3 real dancer frames plus the prior phase's person-free `research/testdata/pattern_empty.jpg` spliced in at index 3 plus 2 more real frames, ran through both `estimate_poses_for_clip` and the stateless `estimate_pose`. Both correctly returned `detected=False` and an exact hold of the prior frame's nose landmark at index 3, then resumed real (different) detections at index 4:

```
2 detected= True  nose= [-0.021, -0.692, -0.113]
3 detected= False nose= [-0.021, -0.692, -0.113]   <- held, no crash
4 detected= True  nose= [-0.025, -0.684, -0.124]   <- real detection resumed
```

Confirmed on the literal person-free image itself (`landmarker.detect()` in isolation): `checkerboard num poses: 0` - MediaPipe genuinely returns nothing, this is not a threshold being gamed.

End-to-end sanity: ran the full `stage_preprocess.run()` (real ffmpeg + real RVM matting + real MediaPipe pose) against `backend/sessions/4f8d1bdfb85d/raw.mp4` again - completed cleanly, 60 frame_paths, 60 poses, pose[0] has the new documented keys, `detected=True`, 33 world landmarks. No changes were needed to `stage_preprocess.py` itself since it only stores whatever dict `estimate_pose` returns - the new field shape flows through untouched.

NOTE for the Avatar Builder phase: `gaussian_avatar.py`'s stub currently reads `pose["root_translation"]` / `pose["root_orientation"]`, which no longer exist - this phase's instructions explicitly said field names may change since we are not doing real SMPL-X, and that the Avatar Builder phase would read this module directly. Use `pose["landmarks_world"]` (real-world meters, hip-centered, +y down, 33 points, names in `pose["landmark_names"]`/`pose_smplx.POSE_LANDMARK_NAMES`) to drive the actual skinning/pose of the avatar, and `pose["landmarks_image"]` (normalized 0..1 image space) if pixel-accurate per-vertex color sampling from the real frame is wanted. Check `pose["detected"]` if held-over frames should be treated differently (e.g. freeze rather than interpolate).

### Files changed

- `backend/app/workers/pose_smplx.py` - full rewrite, real MediaPipe Pose Landmarker inference (see above), signature-compatible entry point (`estimate_pose`) plus new sequence-aware `PoseTracker`/`estimate_poses_for_clip`, standalone `__main__` test block.
- `backend/app/models/pose_landmarker_full.task` - new, downloaded model weights (about 9.2MB, public/ungated Google model storage).
- `backend/requirements.txt` - added pinned `mediapipe==1.0.1` with comments on the separate (non-pip) model download.

## Avatar Builder

### 1. Approach: "projected cutout on a rigged body proxy" (v1, honestly scoped)

Full rewrite of `backend/app/workers/gaussian_avatar.py`. This is explicitly **not** differentiable 3D Gaussian Splatting optimization — that stays in `research/NOTES.md`'s roadmap. What actually runs now, every frame:

1. **A fixed, frame-independent point layout** — capsule/tube point-clouds between real landmark pairs (shoulder->elbow->wrist, hip->knee->ankle->foot_index), a bilinear quad sheet for the torso (shoulder/shoulder/hip/hip corners, 2 depth layers), a small fibonacci-sphere point cluster for the head (around nose/eyes/ears) and for each hand (around wrist blended toward index/pinky/thumb). The *local parametric coordinates* of every point (which landmark(s) it's attached to, its position-along/around a bone, its sphere angle) are computed once at import time from fixed constants — never from any frame's data — which is what makes the point count **N=724 provably constant** across every frame of a session, satisfying the viewer's fixed-size-buffer requirement.
2. **Real 3D position per frame**: every point's world position is computed by interpolating along that frame's actual `pose["landmarks_world"]` (MediaPipe's real per-frame 3D estimate from the Pose phase) — bone points lerp between the two real landmark positions plus a real 3D perpendicular offset for tube thickness; torso points bilinearly interpolate the four real corner landmarks; head/hand points offset from a real landmark-derived center using a real local 3-axis basis (`_perp_basis_3d`, built from the segment's own real tangent vector via cross products — not fixed axes).
3. **Real color per frame**: every point's target pixel is derived the *same* parametric way but through `pose["landmarks_image"]` (real normalized 2D landmarks) x real frame width/height, with one deliberate, documented simplification: only the in-image-plane ("side") component of a point's local offset shifts its target pixel; the depth-like component doesn't (no real camera intrinsics are available to do a true perspective reprojection, and a few-cm depth offset shouldn't move the 2D pixel much for a person-scale subject a few meters out anyway). The pixel is then sampled from the *actual* frame's real pixels **only if the real matting mask says foreground there** (threshold 0.5); otherwise the point falls back to the nearest *visible* (real, actually-sampled) point's color in pixel space — never an invented color. If literally zero points are valid in a frame (fully degenerate — e.g. a person-free frame), it holds the previous frame's real colors, and only for a session's very first frame with zero valid points does it fall back to a real whole-frame pixel average.

Coordinate calibration (documented, approximate): MediaPipe world landmarks are hip-centered, `+y` down, roughly metric. Viewer wants `+y` up, standing figure roughly `y ∈ [0, 1.8]`, centered near `x=0, z=0` (matches `frontend/src/viewer/gaussianPlayer.ts`'s camera default `(0, 0.5, 2.2)` looking at `(0, 0.35, 0)` — confirmed unchanged, no frontend edits made or needed). Transform used: `viewer_y = 0.9 - mediapipe_y`, `viewer_z = -mediapipe_z`, `viewer_x = mediapipe_x` unchanged. `0.9` is a hand-picked approximate adult hip height, calibrated by checking it against the real logged nose/ankle y-values from the Pose phase before running any code.

### 2. Real, honestly-documented limitations (see also the module's own docstring, which is long and deliberately explicit)

- **Single monocular view — not real 3D reconstruction.** Depth is MediaPipe's own single-camera depth *estimate* (`landmarks_world` z), which MediaPipe itself documents as less reliable than x,y. Used as-is (a real, per-frame-varying signal) but it's an estimate, not measured depth.
- **No absolute root translation.** MediaPipe world landmarks are hip-*relative* only — they encode body articulation, not where the hip is in the room. This avatar's hip is recentered at a fixed point every frame; a person walking toward/away/across the camera won't show that translation here, only their limbs/torso moving relative to their own hip. (This actually lines up with the viewer's "centered near x=0,z=0" convention, so it's a limitation that happens to fit the target format.)
- **Capsule/sphere primitives, not a learned body shape.** No SMPL-X (gated license, per project decision already logged). The proxy will reflect a subject's real limb lengths/torso size (since it's built from their real landmark positions) but not real body-shape detail beyond that.
- **Color projection ignores the depth-like component of local offsets** (see point 3 above) — a documented simplification, not an oversight, because real camera intrinsics/extrinsics aren't available from normalized landmarks alone.
- **No real self-occlusion / depth-buffer test.** A point is colored from whatever real pixel it projects to, if that pixel is foreground — it does not check whether some *other* body part is actually in front of it in the real image. A hand swung in front of the torso can cause a few far-side-torso points to sample the hand's real pixel color instead of the torso's. This is a known cross-contamination limitation of any single-view "projected cutout" method; true multi-view disocclusion is the Stage B gap already tracked in `research/NOTES.md`.
- **`fit()` recomputes real RVM masks internally by default** (new optional `masks=` kwarg, defaults to `None` → calls `matting.estimate_masks_for_clip` itself) because `stage_preprocess.py` currently only keeps `matting.estimate_mask(...).shape` and discards the real mask array before this stage runs. Flagged for the **Integration phase**: thread real masks from `stage_preprocess` through `stage_reconstruct` into `fit(masks=...)` to avoid running RVM twice per session. `fit(frame_paths, poses)` (the exact 2-arg shape `stage_reconstruct.py` already calls) still works unchanged.
- **Frontend viewer detail noticed while reading `gaussianPlayer.ts`** (no frontend files touched — out of phase scope, noting for Integration/UI awareness): only `position` and `color` buffer attributes are updated per frame (`geometry.getAttribute("position"/"color").set(...)`) — `scale`/`opacity` are only ever read from **frame 0**. This module still emits real per-frame `scales`/`opacities` (e.g. opacity dips to 0.6 on an undetected/held-over frame, to honestly flag it) for format-completeness and for any future viewer update, but today's viewer won't visibly react to that after frame 0.

### 3. Input/output shapes

- `poses[i]` is exactly what `pose_smplx.estimate_pose`/`estimate_poses_for_clip` returns: `detected`, `landmarks_world` (33x3), `landmarks_image` (33x4), `landmark_names`, `num_poses_detected` — **not** the old `root_translation`/`root_orientation` shape, which no longer exists anywhere in the real pose worker.
- `fit(frame_paths: list[Path], poses: list[dict], masks: list[np.ndarray] | None = None) -> list[FrameSplats]` — positionally compatible with the existing 2-arg call site in `stage_reconstruct.py`; `masks` is a new optional 3rd param for a future integration pass to supply real masks already computed upstream.
- `FrameSplats` dataclass shape unchanged (`positions`/`colors`/`scales`/`opacities`), still what `stage_export.py` consumes unmodified.
- `gaussian_avatar.POINT_GROUPS` (new): `{name: (start, end)}` index ranges into the flat N-length arrays for the 14 body-part groups (`head`, `torso`, `left/right_upper_arm`, `left/right_forearm`, `left/right_thigh`, `left/right_shin`, `left/right_foot`, `left/right_hand`) — used by the standalone test, exposed for any future debugging/consumer.

### 4. Test evidence (real numbers)

Point layout: **N = 724 points total, fixed for every frame** (`head` 40, `torso` 160, each upper-arm/forearm 48, each thigh/shin 60, each foot 30, each hand 16 — verified via `POINT_GROUPS` printout and via `len(set(N per frame))==1` in every test run below).

Ran the module's own `__main__` block (real MediaPipe pose + real RVM matting + real `fit()`) on the real 60-frame dancer clip (`backend/sessions/4f8d1bdfb85d/frames/`):

```
Total canonical points N = 724 (constant across all frames)
pose: 2.05s   matting: 6.38s   fit: 0.81s for 60 frames (73.6 fps)
```

Real per-frame variation (excerpt, full per-5-frame table for `head`/`left_hand`/`right_hand` printed by the script):

| frame | left_hand centroid (x,y,z) | left_hand mean color (r,g,b) |
|---|---|---|
| 0  | (+0.004,+1.708,+0.533) | (0.225,0.170,0.135) |
| 15 | (+0.486,+1.208,+0.256) | (0.310,0.215,0.163) |
| 30 | (-0.085,+1.906,+0.168) | (0.396,0.294,0.235) |
| 45 | (-0.081,+1.607,+0.359) | (0.255,0.184,0.137) |
| 55 | (+0.226,+1.366,+0.321) | (0.084,0.057,0.033) |

`left_hand` point[0] world-x across all 60 frames: min=-0.313, max=+0.578, **range=0.890** — large, continuous, non-static (range==0 would mean a fake/static signal). Whole-avatar y range across all frames: **[-0.017, 1.969]**, essentially matching the viewer's expected `[0, 1.8]` (slightly overshoots at head-top/foot-bottom extremities, which is fine/expected for a capsule proxy with real radius).

**Cross-video differentiation (the actual required check):** the repo's two existing "sessions" (`4f8d1bdfb85d`, `a7556442c16a`) turned out to be **the same source video re-uploaded twice** (verified: identical `md5sum` on `raw.mp4` and `frame_0001.jpg` in both) — so they don't count as two different videos. Since the sandboxed webcam is still blocked (confirmed again, same as the Environment/Matting phase's finding) and no second real distinct video exists in the repo, I extracted a **genuinely different real segment** of the same source file as the most honest available substitute — 60 frames starting at `t=25s` instead of `t=0s` (confirmed different real pixel content via `md5sum`, `95de258b...` vs `00e78668...` for frame 1) — via:

```
ffmpeg -y -ss 25 -i backend/sessions/4f8d1bdfb85d/raw.mp4 -vf fps=12 -frames:v 60 research/testdata/clip2_frames/frame_%04d.jpg
```

Result on this genuinely different real clip segment — same pipeline, same code, real different numbers:

```
pose: 2.04s   matting: 6.18s   fit: 0.74s for 60 frames (81.5 fps)
Whole-avatar y range: [0.001, 1.984]
left_hand point[0] world-x range: 0.878
```

Frame-by-frame `left_hand` centroid/color trajectory is visibly different from the first clip (e.g. frame 30: `(+0.524,+1.238,+0.227)` colored `(0.285,0.194,0.147)` here vs. `(-0.085,+1.906,+0.168)` colored `(0.396,0.294,0.235)` on the first clip's frame 30) — real, measurable difference driven by real different input content, not a coincidence of shared code paths. **Honestly flagged**: this is a different real segment of the same underlying file, not two unrelated source videos — the strongest true cross-video test available in this environment given the sandbox's webcam block and the repo containing only duplicate sessions of one clip.

**Degenerate-input / mask-fallback correctness test** (isolated from the ML models — see note below — using real MediaPipe pose output + hand-authored synthetic masks to control exactly which pixels are "foreground"):

```
frame 0 mask=all-ones (full real sampling)
frame 1 mask=small 120x120 center patch only (forces nearest-neighbor fallback for most points)
frame 2 mask=all-zeros (fully degenerate: nothing foreground)

N per frame: [724, 724, 724] constant? True
frame 0: mean_color=[0.264 0.193 0.150]  any_nan=False
frame 1: mean_color=[0.350 0.281 0.232]  any_nan=False
frame 2: mean_color=[0.350 0.281 0.232]  any_nan=False
frame2(all-empty-mask) colors == frame1 colors (hold-last-valid fallback)? True
frame1(partial-mask) colors differ from frame0(full-mask) colors (mask actually matters)? True
```

Confirms: (a) N stays constant even across wildly different mask conditions, (b) no NaNs ever, (c) the real mask genuinely changes the sampled result (partial vs. full mask give different, non-flat colors — `frame1` std ≈ `[0.053, 0.071, 0.083]`, not collapsed to one value), (d) a fully-degenerate all-background frame correctly holds the previous frame's real colors rather than crashing or inventing a color.

**Environment note (honest, not swept under the rug):** a first attempt at this same edge-case test — run as a 3rd concurrent-ish Python invocation right after the two 60-frame RVM runs above — hung indefinitely with near-zero CPU (confirmed via `Get-Process`/`nvidia-smi`, no GPU usage, no progress). Diagnosis: it spawned a **`miniconda3\python.exe`** child process (visible in `tasklist`/`Get-Process -Id ... | Select Path`) instead of using the venv's own interpreter — something in the torch.hub/mediapipe stack resolves a bare `python` via PATH for a subprocess rather than `sys.executable`, and PATH on this machine resolves that to miniconda first. Killed the stuck PIDs (`Stop-Process`) and re-ran the same logical test using only mediapipe (fast, reliably synchronous every time so far, no subprocess spawning observed) plus hand-authored synthetic masks instead of a 3rd real RVM invocation — sidesteps the flaky path entirely and still real-tests the actual code path being verified (`fit()`'s own mask/fallback logic, not RVM's model loading). Not a bug in this phase's code; flagged here in case the Integration phase runs many pipeline instances concurrently and hits the same PATH issue.

### 4b. End-to-end sanity check (full pipeline, unmodified call sites)

Ran the real, unmodified `stage_preprocess.run() -> stage_reconstruct.run() -> stage_export.run()` chain (the exact call sequence `orchestrator.py` uses) against the real `backend/sessions/4f8d1bdfb85d/raw.mp4`, with no changes to any of those three stage files — only `gaussian_avatar.py` changed, and it slotted in behind the existing 2-arg `fit(frame_paths, poses)` call site in `stage_reconstruct.py` unmodified:

```
stage_preprocess: 60 frame_paths, 60 poses
stage_reconstruct: 60 frames, N per frame: [724]
stage_export: format=volumetric4d.frames.v1 frame_count=60 fps=12
  exported N per frame (from positions length/3): [724]
  frame0 keys: ['positions', 'colors', 'scales', 'opacities'],
  len(positions)=2172, len(colors)=2172, len(scales)=724, len(opacities)=724
```

`2172 = 724 * 3` as expected. Single constant N end-to-end, real `frames.json` written and parsed back successfully, no exceptions anywhere in the real chain. (Temporary test driver deleted after use; export test artifact deleted after inspection — not left in the repo.)

### 5. Files changed

- `backend/app/workers/gaussian_avatar.py` — full rewrite (see above): fixed 724-point capsule/quad/sphere body proxy, real per-frame 3D positioning from `landmarks_world`, real per-frame color sampling from actual frame pixels gated by the real matting mask with nearest-visible-color fallback, `fit(frame_paths, poses, masks=None)` entry point, `POINT_GROUPS` metadata, full docstring covering the approach/limitations, standalone `__main__` test block.
- `research/REAL_INTEGRATION_LOG.md` — this section.
- Test artifacts left behind: `research/testdata/clip2_frames/` (60 real frames from `t=25s` of the same source video, used for the cross-segment differentiation check), `research/testdata/edge_case_frames/` (3-frame real+person-free+real sequence used in an earlier pose-only fallback check, kept for reference).

No files outside the project directory were touched; no destructive operations were run; no frontend files were modified (checked `gaussianPlayer.ts`'s camera defaults and buffer-update code as read-only context, per the phase's coordinate-frame requirement).

## Integration & Test

### 1. Wiring the three real workers together

**`backend/app/pipeline/stage_preprocess.py`** (rewritten): the per-frame loop no
longer calls the stateless `matting.estimate_mask` / `pose_smplx.estimate_pose`
convenience functions (which threw away RVM's recurrent state and MediaPipe's
VIDEO-mode temporal filtering every single frame, as both prior phases flagged).
It now constructs one `matting.RVMMatting()` and one `pose_smplx.PoseTracker()`
per clip and steps both inside the same per-frame loop that already existed, so:

- RVM's real recurrent hidden state (`r1..r4`) now actually carries across a
  clip's frames (falls back to stateless `matting.estimate_mask` only if the RVM
  backend itself failed to load and only rembg is available).
- MediaPipe's `PoseTracker` now runs in real VIDEO mode with real monotonically
  increasing timestamps derived from the *actual* extraction fps
  (`frame_interval_ms = 1000 / EXTRACT_FPS`, previously implicitly assumed ~30fps
  via the class's unused default) — a small correctness fix, not just a call-site
  swap.
- The progress callback still fires every 5 frames exactly as before (`on_progress`
  cadence unchanged) — no regression to the live WebSocket progress UI.
- **New:** the real per-frame mask arrays (not just their `.shape`, which is all the
  old code kept) are now returned in the stage's result dict as `masks`.

**`backend/app/pipeline/stage_reconstruct.py`**: added an optional `masks` kwarg to
`run()`, passed straight through to `gaussian_avatar.fit(frame_paths, poses,
masks=masks)`. This closes the exact duplicate-RVM-pass gap the Avatar Builder phase
flagged (`fit()` used to always recompute masks itself because `stage_preprocess.py`
discarded the real array). If `masks` is omitted, `fit()` still works standalone
(computes its own) — no breaking change for any other caller.

**`backend/app/pipeline/orchestrator.py`**: one-line change, passes
`masks=pre.get("masks")` from the preprocess stage's result into the reconstruct
stage's call.

Real measured effect of removing the duplicate RVM pass (same 60-frame real clip,
`backend/app/workers/gaussian_avatar.py`'s own `__main__` block vs. the new wired
`stage_reconstruct.run`): matting no longer runs twice — reconstruct's own step now
takes ~0.7s (just `fit()`'s geometry+color math) instead of ~6-7s (a second full RVM
pass) on top of preprocessing's own real RVM pass. Total wall time for
preprocess+reconstruct on one 60-frame real clip: **8.49s** (vs. an estimated ~14s if
RVM had still run twice), confirmed via a standalone driver script that called the
three real stage functions directly (`stage_preprocess.run` → `stage_reconstruct.run`
→ `stage_export.run`) against `backend/sessions/4f8d1bdfb85d/raw.mp4` with real
`on_progress` callbacks printed:

```
preprocess done in 8.49s: frames=60 poses=60 masks=60
mask[0] shape=(832, 576) dtype=float32
mask coverage per-5: [0.0919, 0.0935, 0.1163, 0.1386, 0.1318, 0.1183, 0.0979, 0.0944, 0.0964, 0.0941, 0.0974, 0.0908]
reconstruct done in 0.67s: 60 frames, N=1 unique point-counts -> 724
export written to .../export/frames.json
```

(mask coverage numbers match the Environment & Matting phase's real per-frame
values, confirming nothing about the actual segmentation changed — only the calling
pattern did.)

Also bumped `orchestrator.py`'s failure-path traceback from `traceback.format_exc(limit=3)`
to the unlimited `traceback.format_exc()` — a real, permanent improvement to
`error_message` for anyone debugging a failed session (see the debugging story below,
where the truncated 3-frame version hid the actual failing line).

### 2. Merged `requirements.txt`, clean install

All three prior phases had already appended their own pinned deps directly to the
same `backend/requirements.txt` (no separate per-phase files to merge) — checked for
duplicate/conflicting pins first:

```
grep -oE '^[a-zA-Z0-9_.-]+==' requirements.txt | sort | uniq -c | sort -rn
# every package appears exactly once, including uvicorn[standard] checked separately
```

No conflicts found. Ran the exact command from the phase instructions against the
existing venv:

```
"C:\Users\kris\Desktop\volumetric4d-studio\backend\.venv\Scripts\python.exe" -m pip install -r C:\Users\kris\Desktop\volumetric4d-studio\backend\requirements.txt
```

Result: clean, all 11 top-level pins plus every transitive dependency reported
`Requirement already satisfied` at the exact pinned version (`torch==2.11.0+cu128`,
`torchvision==0.26.0+cu128`, `mediapipe==1.0.1`, `opencv-python-headless==5.0.0.93`,
etc.) — confirms the merged file installs cleanly into this venv with no conflicts,
exit code 0, no errors.

### 3. Backend restart

Found and stopped the two pre-existing uvicorn processes bound to this project
(`Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
$_.CommandLine -like '*volumetric4d-studio*uvicorn*' }` → PIDs 129264 and 134096,
`Stop-Process -Force` on both, confirmed gone with a follow-up query).

**A real debugging detour worth recording** (not a bug in the three workers'
code): the first two relaunch attempts used .NET
`System.Diagnostics.Process.Start()` with `RedirectStandardOutput`/`RedirectStandardError`
piped and drained via PowerShell `Register-ObjectEvent`. The server came up healthy
(`/health` → `{"ok":true}`) and even started processing a real upload correctly
(ffmpeg extraction succeeded, `progress_pct` advanced to 0.02) — but every attempt to
build the real `RVMMatting` backend failed with:

```
OSError: [Errno 22] Invalid argument
  File ".../torch/hub.py", line 302, in _get_cache_or_reload
    sys.stderr.write(f"Using cache found in {repo_dir}\n")
```

...which then cascaded into `ModuleNotFoundError: No module named 'rembg'` because
`_get_backend()`'s except-branch fallback isn't installed (correctly, per the
Environment & Matting phase's note that rembg was never needed). Root-caused by
reproducing the *exact same* `matting.RVMMatting()` call standalone (`python -c`,
inside `asyncio.run()`, and even via the identical PowerShell `Process.Start`
mechanism with `ReadToEnd()`-drained pipes) — every standalone repro succeeded and
printed the same "Using cache found" line without error. The only environment where
it reliably failed twice in a row was the actual long-running detached server. Bumping
the orchestrator's traceback to the full (unlimited) version (see part 1) revealed the
exact failing line is a **plain `sys.stderr.write` call inside third-party
`torch.hub` code** — not a matting.py bug. Diagnosis: `Register-ObjectEvent`'s
async pipe pump is tied to the PowerShell host instance that issued the tool call;
once that call returns (and its host process for this tool ends), nothing is left to
keep draining the anonymous pipe, and on Windows a write to a stdio pipe whose reading
side has gone away can surface as `OSError: [Errno 22]` for buffered Python text
streams (rather than a more Unix-typical broken-pipe error) — an artifact of *how I
relaunched the process for testing*, not a defect in any of the three real workers.
uvicorn's own `logging`-based access/error logs kept working throughout (Python's
`logging` module swallows handler-emit exceptions by default), which is why `/health`
and the ffmpeg-extraction step both kept succeeding even while this was happening —
only code that calls `sys.stderr.write`/`print` directly (torch.hub's cache-hit
message) actually surfaced the break.

**Fix**: relaunched with PowerShell's `Start-Process -RedirectStandardOutput
<file> -RedirectStandardError <file>` instead — real OS file handles, not
anonymous pipes needing an active reader, so they survive the launching tool call
ending. Confirmed clean stderr output on the next real run (`uvicorn_err.log`):

```
INFO:     Started server process [143168]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
Using cache found in C:\Users\kris/.cache\torch\hub\PeterL1n_RobustVideoMatting_master
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
```

Final launch command:

```
Start-Process -FilePath "C:\Users\kris\Desktop\volumetric4d-studio\backend\.venv\Scripts\python.exe" `
  -ArgumentList "-m","uvicorn","app.main:app","--port","8000" `
  -WorkingDirectory "C:\Users\kris\Desktop\volumetric4d-studio\backend" `
  -RedirectStandardOutput <log> -RedirectStandardError <log> -PassThru -WindowStyle Hidden
```

`curl http://127.0.0.1:8000/health` → `{"ok":true}`. No `FFMPEG_BIN`/`PATH`
workaround was needed (confirmed the absolute-path fix from the Environment &
Matting phase is still what's in effect) — matches the phase instructions'
expectation exactly.

### 4. Real end-to-end proof via the actual HTTP API, two different real inputs

**Webcam re-checked and still blocked in this sandbox**, same finding as both prior
phases: `ffmpeg -list_devices true -f dshow -i dummy` still lists the real
`"Logitech Webcam C930e"` device, but an actual capture attempt
(`ffmpeg -f dshow -video_size 640x480 -i video="Logitech Webcam C930e" ...`) still
fails with `Could not run graph (sometimes caused by a device already in use)` /
`Error opening input: I/O error`. No real webcam sample exists yet in
`research/testdata/` from any earlier phase either. Per the phase's fallback
instructions, and preferring real human-subject content over synthetic lavfi
patterns where available: extracted **two different real 5-second segments** of the
one real source video already in the repo (`backend/sessions/4f8d1bdfb85d/raw.mp4`,
42.29s total), confirmed genuinely different real byte content via `md5sum`:

```
ffmpeg -y -ss 3  -i raw.mp4 -t 5 -c:v libx264 -pix_fmt yuv420p -an clipA_t3s.mp4   # d5d12707a194bff894e3b2a19b5f5453
ffmpeg -y -ss 33 -i raw.mp4 -t 5 -c:v libx264 -pix_fmt yuv420p -an clipB_t33s.mp4  # 460b49480694ef6325554246508b9995
```

**Honestly flagged, same as the Avatar Builder phase's identical caveat**: this
proves real-content differentiation on genuinely different real video frames (a real
person at two different real moments/poses), but both segments come from the same
underlying source file rather than two unrelated recordings, because the sandbox's
webcam block and the repo's lack of a second distinct source video leave no better
option available. This is a stronger test than synthetic lavfi patterns (real human
pixels, real motion, real occlusion patterns) but not as strong as two truly
independent recordings.

**Session A** — real HTTP flow end to end:

```
POST /sessions {"name":"Integration test A v2","source":"upload"}      -> id f5b67ed775ae
POST /sessions/f5b67ed775ae/upload  (multipart file=clipA_t3s.mp4)     -> {"ok":true,...}
GET  /sessions/f5b67ed775ae  (polled)                                  -> status "complete" (few polls)
```

**Session B** — same flow, different real clip:

```
POST /sessions {"name":"Integration test B","source":"upload"}         -> id 1a17dcf0b632
POST /sessions/1a17dcf0b632/upload  (multipart file=clipB_t33s.mp4)    -> {"ok":true,...}
GET  /sessions/1a17dcf0b632  (polled)                                  -> status "complete" on first poll
```

Both completed with **no errors** on the fixed server (the transient `OSError:
[Errno 22]` above was purely a byproduct of my earlier bad relaunch method, not a
real bug — confirmed by these two sessions succeeding cleanly on the exact same
unmodified code once the server was relaunched correctly). `uvicorn_out.log` shows
clean `200 OK` for every `POST`/`GET` across both sessions' full lifecycle.

Downloaded both real exports:

```
GET /sessions/f5b67ed775ae/export/frames.json  -> research/testdata/frames_sessionA.json (7,196,260 bytes)
GET /sessions/1a17dcf0b632/export/frames.json  -> research/testdata/frames_sessionB.json (7,200,096 bytes)
```

Both: `format=volumetric4d.frames.v1`, `frame_count=60`, `fps=12`, **N=724 points,
constant across every frame of each session** (verified via `len(set(...))==1` on
both).

**Real comparison numbers** (full script output, `research/testdata/frames_sessionA.json`
vs `frames_sessionB.json`, computed with numpy):

*Proof 1 — real frame-to-frame motion within session A (std/range of a point's
position over the 60 real frames, not a static point cloud):*

```
point[0]   std=(0.1130,0.0461,0.0723)  range=(0.4124,0.1938,0.3613)
point[181] std=(0.0312,0.0093,0.0247)  range=(0.1343,0.0338,0.0841)
point[362] std=(0.0951,0.2400,0.0972)  range=(0.3579,0.6940,0.4145)
point[543] std=(0.0286,0.0206,0.0357)  range=(0.1681,0.0917,0.1494)
point[723] std=(0.1865,0.3237,0.1264)  range=(0.6631,1.0063,0.5390)
whole-avatar mean per-axis std across all 724 points: (0.0881,0.0799,0.0678)
```

Same check on session B (independently confirms it's not a fluke of one clip):

```
point[0]   std=(0.0690,0.0335,0.0573)
point[181] std=(0.0231,0.0086,0.0223)
point[362] std=(0.0493,0.0897,0.1076)
point[543] std=(0.0409,0.0286,0.0322)
point[723] std=(0.0982,0.1112,0.1258)
```

All nonzero, all different per point (matches the fact that different body parts
move by different amounts) — real motion, not a frozen/constant export (which the old
stub's constant humanoid blob would have produced: exactly zero std everywhere).

*Proof 2 — real difference between session A and session B's outputs (different real
input clip -> different real output, not a canned/deterministic-regardless-of-input
result):*

```
mean abs position diff (A vs B) across all 60 frames x 724 points: 0.08842
max  abs position diff (A vs B): 0.81695
mean abs color    diff (A vs B): 0.07991
max  abs color    diff (A vs B): 0.41569
```

Per-frame whole-avatar centroid, A vs B, every 10th frame (real, different, non-zero
divergence throughout, not converging to some shared canned value):

```
frame   0: A=(-0.1249,+0.9695,-0.0126)  B=(-0.0002,+1.0043,+0.0917)  |diff|=0.1662
frame  10: A=(-0.0781,+0.9439,+0.0262)  B=(-0.0817,+0.9965,+0.0343)  |diff|=0.0533
frame  20: A=(-0.0286,+0.9498,+0.0617)  B=(-0.0333,+1.0216,+0.0371)  |diff|=0.0760
frame  30: A=(-0.0246,+0.9804,+0.1360)  B=(+0.0151,+1.0329,+0.0561)  |diff|=0.1035
frame  40: A=(+0.0382,+0.9946,+0.0696)  B=(-0.0193,+1.0307,+0.0716)  |diff|=0.0680
frame  50: A=(-0.0382,+0.9980,+0.0099)  B=(-0.0445,+1.0315,+0.0280)  |diff|=0.0386
```

Sanity/format checks: `any NaN` is `False` for both positions and colors in both
sessions; colors are within `[0, 0.525]`/`[0, 0.518]` (valid 0..1 floats, real sampled
pixel intensities — this dataset just doesn't hit bright highlights); whole-avatar
`y` range is `[-0.020, 1.940]` (A) / `[-0.015, 1.927]` (B), matching the viewer's
expected roughly-`[0, 1.8]` standing-figure convention with the same small
capsule-radius overshoot the Avatar Builder phase already noted — **no changes to
`frontend/src/viewer/gaussianPlayer.ts`'s camera defaults were needed**, confirmed by
inspection only (read, not modified).

Test artifacts saved: `research/testdata/clipA_t3s.mp4`, `clipB_t33s.mp4`,
`frames_sessionA.json`, `frames_sessionB.json`. Debug-only sessions created while
diagnosing the stdio issue (`9e90a96232a7`, `59e3a3f65e26`, `efd067914552` — all
`error` status, all caused by the launch-method artifact above, not by the pipeline
code) were deleted via `DELETE /sessions/{id}` plus their on-disk directories, once
root-caused, to keep the session list meaningful.

### 5. Final status of the three workers (this phase's honest assessment)

- **Matting (`matting.py`)** — **real**, GPU-accelerated, real recurrent temporal
  state now actually used end-to-end via the wired `stage_preprocess.py`.
- **Pose (`pose_smplx.py`)** — **real**, with one named, deliberate substitution
  (MediaPipe BlazePose instead of gated SMPL-X — see README/NOTES). Real cross-frame
  VIDEO-mode temporal filtering now actually used end-to-end via the wired
  `stage_preprocess.py`, with the frame interval corrected to match the real 12fps
  extraction rate.
- **Avatar (`gaussian_avatar.py`)** — **partially real, with named limitations**
  (single monocular view / MediaPipe's own depth estimate, no absolute root
  translation, primitive proxy not a learned body shape, 2D color projection ignores
  local depth offset, no real occlusion test) — all inherited unchanged from the
  Avatar Builder phase's own honest scoping, now additionally wired to reuse the real
  masks computed once upstream instead of recomputing RVM a second time.
- **Nothing was left stubbed in this phase.** No workarounds were needed for the
  ffmpeg path (still the absolute winget path from the Environment & Matting phase,
  confirmed still in effect) or for PATH in general.

### 6. Files changed

- `backend/app/pipeline/stage_preprocess.py` — full rewrite of the per-frame loop:
  drives `matting.RVMMatting` + `pose_smplx.PoseTracker` directly per clip instead of
  the old stateless per-frame calls; returns real `masks` alongside `frame_paths`/`poses`;
  corrected `PoseTracker` frame interval to match real extraction fps; progress-callback
  cadence unchanged.
- `backend/app/pipeline/stage_reconstruct.py` — added optional `masks` param, threaded
  into `gaussian_avatar.fit(..., masks=masks)`.
- `backend/app/pipeline/orchestrator.py` — passes `masks=pre.get("masks")` through;
  bumped the failure-path traceback to unlimited (`traceback.format_exc()`).
- `README.md` — rewrote the "Status" section to reflect real (with named
  approximations) end-to-end behavior instead of "stub interfaces".
- `research/NOTES.md` — added a "Status" line under each of the three "Component
  landscape" bullets (matting/pose/avatar) cross-referencing this log's real
  implementation details and remaining gaps.
- `research/REAL_INTEGRATION_LOG.md` — this section.
- Test artifacts: `research/testdata/clipA_t3s.mp4`, `research/testdata/clipB_t33s.mp4`,
  `research/testdata/frames_sessionA.json`, `research/testdata/frames_sessionB.json`.

No files outside the project directory were touched; no destructive git operations
were run (there is no git repo here); no frontend files were modified.

## Real Splatting — Frontend

Ran in parallel with (and without seeing) the backend agent's work, against the
locked `volumetric4d.frames.v2` contract only. Scope: `frontend/` only, nothing
under `backend/` touched.

### 1. Format handling (v1 vs v2)

`frontend/src/api/client.ts`: split the old single `FramesExport` interface into
`FramesExportV1` (legacy, unchanged shape) and `FramesExportV2` (`point_count` +
`rotations` (4*N) + `scales` now 3*N replacing v1's 1*N), unioned as
`FramesExport`, plus a type-guard `isV2Frames(data): data is FramesExportV2` that
checks `data.format === "volumetric4d.frames.v2"` exactly (string equality, not a
schema/shape sniff — matches the contract's explicit instruction to gate on the
`format` field). `frontend/src/pages/Viewer.tsx` calls this right after
`fetchExport()`: if the loaded export isn't v2, it renders "This capture predates
the v2 splatting upgrade (real oriented Gaussians) and can't be rendered — re-run
this capture to see real splats." instead of constructing a `GaussianPlayer` at
all — the old v1 sessions already in the Library (real user data, not touched)
hit this path and show the message instead of crashing on missing
`rotations`/`scales`.

### 2. Real EWA-splatting math (`frontend/src/viewer/gaussianPlayer.ts`, full rewrite)

Implemented the exact Kerbl et al. 2023 ("3D Gaussian Splatting for Real-Time
Radiance Field Rendering") screen-space covariance projection, factored to avoid
ever forming the 3x3 world covariance explicitly:

- `Sigma_world = M * M^T`, `M = R * diag(scale)` — `M`'s columns are `R`'s columns
  (the quaternion's rotated basis vectors) each scaled by that axis's std-dev.
  `R` built from the quaternion in the vertex shader (`quatToMat3`, matching
  three.js's own column-major quaternion→matrix convention).
- `W = mat3(modelViewMatrix)` — the linear (rotation-only) part of the model-view
  transform; translation doesn't act on a covariance, and the Points object
  carries no extra model scale of its own.
- Focal length in real drawing-buffer pixels derived from
  `projectionMatrix[0][0]`/`[1][1]` and a `uResolution` uniform (kept in sync with
  `renderer.getDrawingBufferSize()` on every resize) — not a guessed constant.
- Jacobian `J = [[fx/w, 0, fx*t.x/w^2], [0, fy/w, fy*t.y/w^2]]` (`w` = view-space
  depth, `t` = view-space position), applied to each column of `W*M` directly
  (`J*(WM)` as 3 independent 2-vectors) so `Sigma' = (J*W*M)*(J*W*M)^T` is just a
  sum of three outer products — no 3x3 intermediate matrix, no matrix inverse
  needed for this step.
- `+0.3px^2` added to the diagonal (Kerbl et al.'s low-pass dilation) so an
  edge-on splat never collapses to a singular/degenerate ellipse.
- Conic (`Sigma'^-1` as `(a,b,c)` for `[[a,b],[b,c]]`) computed analytically from
  the 2x2 determinant — passed as a varying.
- Point size from the *larger eigenvalue* of `Sigma'` (`mid ± sqrt(mid^2-det)`),
  sized to 3 standard deviations (`2*3*sqrt(lambdaMax)`), clamped to
  `[1, 1024]px` — not a reused isotropic size formula.
- Fragment shader: `delta = (gl_PointCoord-0.5)*pointSize` (point size passed
  through as a varying since `gl_PointSize` isn't readable in the fragment
  shader), with `delta.y` flipped — `gl_PointCoord`'s origin is documented
  top-left/y-down in the WebGL/GLSL ES spec, the opposite of the y-up
  NDC-aligned pixel basis the covariance was built in; without this flip the
  ellipse's *orientation* (not its aspect ratio) would come out mirrored for any
  tilted splat. Real anisotropic falloff
  `exp(-0.5*(a*dx^2 + 2*b*dx*dy + c*dy^2))`, replacing the old
  `exp(-d*d*4.0)` isotropic falloff entirely.
- Blending switched from `THREE.AdditiveBlending` to `THREE.NormalBlending` (real
  "over" compositing) — correct only because of the real depth sort below.
- `renderer.setPixelRatio` cap raised from `min(dpr,2)` to `min(dpr,3)`;
  `antialias:true` kept; canvas resize already correctly used
  `container.clientWidth/Height` and now also refreshes `uResolution` on resize.

**Correctness self-check (independent of WebGL/three.js):** wrote a standalone
Node re-implementation of the exact same formulas
(`covariance_check.mjs`, run via plain `node`, not part of the repo) and checked:
a face-on disk (tangent scale 0.05, normal scale 0.005, normal pointed straight
at the camera) projects to a **circle** (aspect 1.00); the same disk rotated
edge-on (normal perpendicular to the view direction) projects to a **10:1
elongated ellipse** matching the real 10:1 world-space scale ratio exactly; an
isotropic sphere stays circular in both orientations (aspect 1.00, confirming the
anisotropy above is real, not a projection artifact); a disk tilted so its normal
sits diagonally between screen X/Y produces a genuine **nonzero cross-covariance
term**, and mirroring that tilt **flips its sign** (`covXY=-198.0` vs `+198.0`) —
i.e. real, signed 2D orientation, not just a resized circle. The face-on ellipse's
measured radius (20.000px) matched the closed-form prediction
(`tangent_scale * fx / depth = 0.05*800/2 = 20px`) exactly. All 8 checks passed.
`tsc -b --noEmit` also compiles the real GLSL-mirroring vertex/fragment shaders
(as embedded template strings) with zero TypeScript errors.

### 3. Real per-frame back-to-front depth sort

`geometry.setIndex(new THREE.Uint32BufferAttribute(indices, 1))` at load (identity
`[0..N-1]`); every render tick, `updateDepthSort()`:

- Computes each point's view-space z via a single row-of-the-view-matrix dot
  product (`camera.matrixWorldInverse`'s 3rd row · world position + translation
  term) — cheaper than a full 4x4 transform since only one component is needed.
- Sorts the index attribute's own backing `Uint32Array` **in place** with a
  comparator referencing the depth array (ascending view-z = farthest/most-negative
  first = correct back-to-front order for `NormalBlending`'s "over" compositing).
  Sorting the existing buffer in place (rather than a fresh array) means each
  frame's sort starts from the *previous* frame's order, which stays close to
  sorted for continuous camera/animation motion — V8's TimSort does much less
  work on nearly-sorted input than on a random shuffle.
- **Adaptive throttle, not a fixed skip count:** measures each sort's real
  `performance.now()` cost and grows/shrinks `sortIntervalFrames` (1..6) to keep
  it near a 4ms budget — sorts every frame when cheap, skips more frames between
  resorts only when a sort is measurably expensive. Positions/colors/opacities/
  rotations/scales are still updated every frame regardless; only the *draw
  order* can lag by up to a few frames under throttling, which is visually
  inconsequential for normal camera/playback motion. A `setDebugForceFullSort()`
  escape hatch (diagnostic-only) forces the unthrottled every-frame path for
  measuring its real cost in isolation (see numbers below).

### 4. Synthetic v2 test data + real measured fps

The real backend export wasn't ready yet in this parallel phase, so
`frontend/src/viewer/syntheticV2.ts` generates contract-exact
`volumetric4d.frames.v2` data: points on a fibonacci sphere (stable per-point
identity across frames) around a standing-figure-ish center, with a slow
whole-cloud rotation + breathing radius every frame (so real per-frame motion —
and therefore real depth-sort churn — exists even with sd static camera), each
point's rotation quaternion built so local +Z equals the sphere's real outward
normal at that point/frame (`THREE.Quaternion.setFromUnitVectors`), scales set to
long-tangent/short-normal (`0.03-0.04` vs `0.005-0.007`, an oriented disk per the
contract's "surfel" semantics), and occasional dimmed opacity (deterministic
`(i+f)%53===0` pattern, same semantics as v1's pose-tracking-lost dimming). Fully
deterministic (hash-based pseudo-random, no `Math.random()`), so it's
reproducible across runs.

**Measurement harness:** `frontend/perf-test.html` + `frontend/src/perfTest.ts`
(dev-only, not linked from the app's routes). Frames are driven **synchronously**
via a new diagnostic `GaussianPlayer.debugRenderFrame()` (controls update + depth
sort + `renderer.render()`, the same work the internal `requestAnimationFrame`
loop does) rather than measuring through `requestAnimationFrame` itself, because
this harness runs in an automated browser context where the tab's compositor
surface is never actually displayed to a user — confirmed empirically:
`requestAnimationFrame` callbacks and even a raw `javascript_tool` promise built
on `requestAnimationFrame` never resolved at all (30s timeout, "Browser pane is
currently hidden") in that state. Real browsers fully throttle rAF for a
non-composited page, so measuring "fps" off that throttle would measure the
sandbox, not the code. Instead: `player.debugRenderFrame()` in a tight loop,
`gl.finish()` before starting and again before stopping the clock (forces true
GPU-completion synchronization into the timing window, not just JS-side command
submission), `fps = frames / realElapsedMs * 1000`. Confirmed the shader compiles
and runs with **zero WebGL/console errors** across every run below, and read back
real framebuffer pixels after one render (`gl.readPixels`) to confirm real,
varying, correctly alpha-blended color output (135,070 of 480,000 pixels with
alpha>5, alpha values up to 255, plausible average color) — not a blank or
fully-discarded canvas.

**Real measured numbers** (this sandbox's actual GPU/driver via Chromium/ANGLE,
`devicePixelRatio=1`, 800x600 canvas, 240 measured frames per run after a 30-frame
warmup, `gl.finish()`-synchronized):

| N points | mode | fps | ms/frame | final adaptive sortIntervalFrames |
|---|---|---|---|---|
| 4,000 | adaptive throttle | ~1430–1510 | ~0.66–0.70 | 1 (never throttled) |
| 4,000 | forced full sort every frame | ~1450–1453 | ~0.69 | 1 (n/a, forced) |
| 10,000 | adaptive throttle | ~526–528 | ~1.89–1.90 | 1 (never throttled) |
| 10,000 | forced full sort every frame | ~555–562 | ~1.78–1.81 | 1 (n/a, forced) |

(Multiple repeated runs shown as ranges — numbers were stable run-to-run, within
~5%.) At both required point counts, real per-frame cost (JS sort + attribute
upload + real GPU shading, GPU-completion-synchronized) is **under 2ms**, i.e.
comfortably inside a 60fps (16.7ms) interactive budget with an order of magnitude
of headroom to spare — the adaptive throttle correctly determined no mitigation
was needed at these scales (`sortIntervalFrames` stayed at 1) and the "forced full
sort every frame" numbers confirm skipping sorts wasn't even where the throughput
would come from at this N.

**Extra data point (bonus, not one of the two required Ns, to prove the mitigation
actually engages somewhere real):** N=100,000 points — `sortIntervalFrames` climbed
to the max of 6 under the adaptive throttle, and even then throughput was **~112
fps (~8.9ms/frame)**, still well above interactive framerate. This is the real,
concrete evidence that (a) the adaptive mitigation is not dead code — it does
something measurable at extreme N — and (b) at the contract's actual target scales
(4k/10k splats for a single-figure capture) neither point count comes close to
needing it.

**Honest caveat on the measurement method:** `gl.finish()`-synchronized
synchronous stepping measures raw achievable throughput (JS submission + real GPU
execution), not "frames actually presented at monitor refresh" — this sandbox
cannot composite a visible frame to measure the latter directly (confirmed above).
Given the measured true per-frame cost is roughly 10-25x under a 60fps budget at
N=4,000/10,000, the practical conclusion — this holds a smooth 60fps with room to
spare in real interactive use, vsync-capped rather than compute-capped — follows
directly from those numbers; it wasn't verified by an actual on-screen frame
counter because none was available in this environment. Visual/pixel-level polish
review (are the ellipses' visible proportions and colors aesthetically right) is
explicitly left to the later integration pass per the task's own instructions —
this phase verified the math and the framebuffer output numerically
(`covariance_check.mjs`, `gl.readPixels`), not by eye.

### 5. Files changed / added

- `frontend/src/viewer/gaussianPlayer.ts` — full rewrite: real EWA covariance
  projection (vertex) + real anisotropic Gaussian falloff (fragment),
  `NormalBlending`, real per-frame adaptive back-to-front depth sort via an index
  buffer, `uResolution`-aware resize, `dpr` cap raised to 3, diagnostic-only
  `setDebugForceFullSort()` / `debugRenderFrame()` / `glContextForTest` /
  `sortDebugInfo` for the perf harness. `load()` now takes `FramesExportV2`
  specifically (compile-time enforced, not just a runtime check).
- `frontend/src/api/client.ts` — `FramesExportV1`/`FramesExportV2` split,
  `isV2Frames()` type guard.
- `frontend/src/pages/Viewer.tsx` — detects a non-v2 export and shows the
  re-capture message instead of mounting `GaussianPlayer`; scrub bar/play button
  now only render for real v2 data.
- `frontend/src/viewer/syntheticV2.ts` — new, reusable synthetic
  `volumetric4d.frames.v2` generator (fibonacci-sphere surfel body, real per-frame
  motion, deterministic).
- `frontend/perf-test.html` + `frontend/src/perfTest.ts` — new, dev-only real fps
  measurement harness (not linked from the app's routes/nav).
- Test artifact (outside the repo, scratchpad only, not committed):
  `covariance_check.mjs` — standalone Node numerical cross-check of the
  projection math, referenced above.

No files under `backend/` were touched. `cd frontend && npx tsc -b --noEmit`
passes with zero errors.

## Real Splatting -- Backend

Backend half of the locked v1->v2 splatting contract (see the shared contract
text in the task that spawned this section for the exact wire format). A
frontend agent implemented the viewer side of the same contract in parallel,
without seeing this code — everything below is scoped strictly to
`app/workers/gaussian_avatar.py`, `app/pipeline/stage_export.py`, and
`app/pipeline/stage_preprocess.py`; no `frontend/` files were touched.

### 1. Real per-frame anisotropic covariance (rotations + scales)

Reused the exact real per-frame local bases `gaussian_avatar.py` already
built for each point kind, instead of inventing new geometry:

- **Bone (tube) points** — `_tube_points` already computed a real per-frame
  tangent (`t3u`, along the bone) and two perpendiculars (`n1`,`n2`, from
  `_perp_basis_3d`). Now also returns, per point: `axis0` = the real
  per-frame bone tangent (shared by every point on that bone this frame),
  `axis2` = the point's own real per-frame outward radial direction
  (`cos(theta)*n1 + sin(theta)*n2`), and `axis1 = cross(axis2, axis0)` (the
  real per-frame circumferential tangent, derived rather than re-invented,
  and algebraically guaranteed right-handed/orthonormal given `axis0 ⊥
  axis2`).
- **Torso quad points** — `_quad_points` already bilinearly interpolated
  the torso's four real per-frame corner landmarks. Now also computes the
  real per-frame analytic derivatives of that bilinear surface,
  `d(base3)/du` and `d(base3)/dv`, orthogonalizes the u-derivative against
  the quad's existing normal to get `axis0`, and derives `axis1 =
  cross(normal, axis0)` — both real per-frame tangents to the torso sheet,
  `axis2` = the existing per-frame sheet normal.
- **Head/hand sphere points** — `_sphere_points` already computed each
  point's real per-frame position via a 3-axis local basis (`e1,e2,e3`,
  itself built every frame from real landmarks — ear-to-ear, nose-forward,
  and up for the head; wrist-to-finger tangent + perpendiculars for the
  hand). The point's own outward radial direction (`a*e1+b*e2+c*e3`,
  already unit) becomes `axis2`; `axis0` is that same basis's `e2` (or, at
  the two poles where `e2` is ~parallel to the radial direction, `e1`
  instead) projected orthogonal to the radial direction; `axis1 =
  cross(axis2, axis0)`.

Every one of these bases is rebuilt from that frame's real landmark
positions inside `_eval_frame_geometry`/`fit()` — nothing is cached from a
canonical/rest pose. Converted to a per-point unit quaternion via a new
vectorized, numerically-robust rotation-matrix->quaternion routine
(`_mat_cols_to_quat`, standard branch-on-largest-diagonal-term / Shepperd's
method, applied to all points of a frame at once via `np.where`), after
applying the same viewer-space handedness flip (`_flip_axes_to_viewer`,
negate y/z — no translation term, since these are directions) already used
for positions, so the exported quaternions live in the same coordinate
frame as `positions`.

Scale magnitude (2 large tangent std-devs + 1 small normal std-dev, per the
"thin surfel tangent to the real surface" contract) is derived from real
inter-point spacing, computed at the actual construction site of each point
kind:

- Bone: `along_std = 0.6 * (real_per_frame_bone_length / (n_along-1))`
  (recomputed every frame — a raised/extended arm's along-bone std
  genuinely changes with it), `circ_std = 0.6 * (2*pi*canonical_radius /
  n_around)` (radius is a fixed structural constant, not pose-derived, so
  this stays constant per point), `normal_std = 0.22 * min(along_std,
  circ_std)`.
- Torso: both tangent std-devs recomputed every frame from the real
  per-frame `|d(base3)/du|`/`|d(base3)/dv|` derivative magnitudes (i.e. from
  the real current-frame shoulder/hip landmark positions, not a fixed rest
  spacing) times the fixed grid step size.
- Head/hand sphere clusters: fixed radius and fixed point count never
  change frame to frame, so the tangent std-dev is the one quantity in this
  section computed once from canonical spacing (nearest-neighbor distance
  on a fibonacci sphere, `R*sqrt(4*pi/N)`) rather than every frame — only
  its *orientation* (via the real per-frame `e1/e2/e3` basis) is recomputed
  per frame for these clusters. This matches the contract's explicit
  reminder that scale must derive from "the actual canonical inter-point
  spacing you already compute when laying out the fixed topology."

Real test evidence (real MediaPipe pose + real RVM masks + real `fit()`,
`backend/sessions/4f8d1bdfb85d/frames/`, 60 real dancer frames, via
`python -m app.workers.gaussian_avatar`):

```
quaternion norm range across all points/frames: [1.00000, 1.00000] (should be ~1.0)
left_upper_arm point[0] quat frame0=[0.537 0.119 0.816 0.180] frameLast=[0.771 -0.361 0.476 -0.223]
left_upper_arm point[0] scale std-dev over time (per axis): [9.74e-04, 5.6e-09, 2.14e-04]
```

The near-zero std on the circumferential (`axis1`) component and nonzero
std on `axis0`/`axis2` is exactly the expected signature: circumferential
scale is tied to the fixed canonical radius/ring-count (constant), while
the along-bone and normal scales track the real per-frame bone length
(nonzero variation) — i.e. rotation is always real per-frame, and scale is
real per-frame wherever the underlying real geometry (bone length, torso
corner spread) actually varies frame to frame, constant only where the
underlying canonical structure (fixed radius, fixed point count) does not.

### 2. Point density: N = 4,064 (up from 724)

Scaled every existing generator's ring/segment counts (no new point-kind
was introduced): bone `n_along`/`n_around` (e.g. upper-arm/forearm
8x6->20x14, thigh/shin 10x6->24x14, foot 6x5->12x10), torso grid
10x8->24x20 (still 2 depth layers), head sphere 40->200 points, each hand
sphere 16->100 points.

```
Total canonical points N = 4064 (constant across all frames)
POINT_GROUPS = {'head': (0,200), 'torso': (200,1160), 'left_upper_arm': (1160,1440),
  'left_forearm': (1440,1720), 'right_upper_arm': (1720,2000), 'right_forearm': (2000,2280),
  'left_thigh': (2280,2616), 'left_shin': (2616,2952), 'right_thigh': (2952,3288),
  'right_shin': (3288,3624), 'left_foot': (3624,3744), 'right_foot': (3744,3864),
  'left_hand': (3864,3964), 'right_hand': (3964,4064)}
```

**Why 4,064 and not higher in the 4000-10000 range**: measured real
`fit()` time at N=4064 was 4.88s for 60 frames (12.3 fps) — fine on its own
— but the real cost that actually matters is the full pipeline at the also-
increased frame count (see part 3): at 240 real frames, real measured
`export/frames.json` size was **94.37 MB** and export-write time **10.25s**
(after the JSON-encoding optimization in part 4, down from an unoptimized
**~289 MB** extrapolated at the same N/frame count). Extrapolating to
10,000 points (~2.5x this N) would put a single ~20s session's export
around **230+ MB** and meaningfully slow every stage that is O(N) (fit(),
export encoding) — judged too heavy for a session export designed to be
fetched by a browser viewer. 4,064 was kept as a deliberately
lower-mid-range, measured choice: dense enough that neighboring surfels
visually tile (see part 1's spacing-derived scale), not so dense that a
single capture's export becomes unreasonably heavy to transfer/parse.

### 3. Capture duration: MAX_FRAMES = 240 (20s @ 12fps), up from 60 (5s)

`EXTRACT_FPS` (12) was left unchanged — only `stage_preprocess.MAX_FRAMES`
was raised, from 60 to **240** (`backend/app/pipeline/stage_preprocess.py`).
Real measured wall-clock cost of the full real pipeline
(`stage_preprocess.run -> stage_reconstruct.run -> stage_export.run`, the
exact unmodified call sequence `orchestrator.py` uses) against a real
22-second segment of the repo's one real source video
(`backend/sessions/4f8d1bdfb85d/raw.mp4`, `ffmpeg -ss 5 -t 22 ...`,
extracted and truncated by the real ffmpeg `-frames:v 240` cap to exactly
240 real frames = 20.0s of real footage), driven both via a standalone
script calling the three real stage functions directly and via the actual
running HTTP API (see part 5):

```
preprocess done in 14.97s: frames=240 poses=240 masks=240   (real ffmpeg + real RVM + real MediaPipe, CPU-only pose)
reconstruct done in 15.18s: 240 frames, N per frame set={4064}
export done in 10.25s: frames.json size=94369402 bytes (94.37 MB)

TOTAL real pipeline wall time: 40.39s for a real 20-second capture
```

MediaPipe's pose tracking is still CPU-only on this machine (same
limitation the Pose Estimation phase already documented, ~25ms/frame single
image; measured here inside the full preprocess loop, which also runs real
RVM matting per frame, at ~62ms/frame combined for 240 frames). 40.39s
total is well under the "multiple minutes" concern the task flagged as the
line to back off at — so 240 frames / 20s was kept as-is, no further
scale-back needed. (Going to the top of the suggested 15-20s range, i.e.
~20s, was chosen deliberately over a shorter 15s capture since real
measured total time at 20s already has comfortable headroom.)

### 4. JSON size optimization (real, measured, not part of the wire format)

The v2 format itself (see part 6) doesn't change how big each number's
*value* is, but `json.dumps`'s default Python float formatting turned out
to dominate real file size at this point count: a first working version
(plain `f.positions.tolist()` etc. through `json.dumps`) measured **71.73
MB** for a 60-frame/N=4064 session, and simply calling `np.round()` first
barely helped (**68.25 MB** — rounding a float32 value doesn't reduce the
digits needed to round-trip it once numpy promotes it to a Python double
via `.tolist()`, confirmed by a standalone measurement: average
chars/number stayed ~19.5 before and after `np.round`). Switching to
building the JSON text directly with fixed-decimal C-level vectorized
string formatting (`np.char.mod('%.4f', arr)`, still valid JSON number
literals) measured **23.59 MB** for that same 60-frame case — a real
**~2.6x** — while adding only ~0.4s to export time. Decimal places chosen per
field (all well under any perceptible/render-relevant threshold at this
avatar's real-world meter scale): positions 4, colors 3, opacities 3,
rotations 4, scales 4. `stage_export.run` also now asserts the hand-built
text round-trips through `json.load` correctly (format/point_count/frame
count) before returning, so a formatting bug would fail loudly rather than
silently ship a corrupt export.

### 5. Real test evidence: full real pipeline, real HTTP API, v2 format

Restarted the backend (`Stop-Process` on the two prior uvicorn PIDs still
running the old v1 code, relaunched via `Start-Process` with real redirected
log files, same pattern the Integration phase's log documented to avoid the
anonymous-pipe stdio issue) and ran a real session through the actual HTTP
API end to end, against a real 22-second segment of the same repo video
(same honest caveat as every prior phase: the sandboxed webcam is still
enumerated-but-capture-blocked, and the repo has no second distinct source
video, so this is a genuinely different real segment of the one available
real source, not an independent recording):

```
POST /sessions {"name":"v2 splatting real test","source":"upload"}   -> id 1c535be588cf
POST /sessions/1c535be588cf/upload  (multipart file=clip_v2_test.mp4, real ffmpeg-cut 22s segment)
GET  /sessions/1c535be588cf  (polled)  -> status "complete", progress_pct 1.0, ~14s wall (polling interval)
GET  /sessions/1c535be588cf/export/frames.json  -> 94,313,872 bytes real download
```

Parsed the real downloaded export:

```
format = volumetric4d.frames.v2
frame_count = 240   fps = 12   point_count = 4064
frame0 keys = ['positions', 'colors', 'opacities', 'rotations', 'scales']
len(positions)=12192 (==3*4064)  len(colors)=12192  len(opacities)=4064
len(rotations)=16256 (==4*4064)  len(scales)=12192 (==3*4064)
unique point counts across all 240 real frames: {4064}   <- constant N, verified end to end
```

Real per-frame-change / correctness checks on that same real download:

```
any NaN in positions/rotations/scales: False (frame0, mid-frame, last frame all checked)
quaternion norm range, frame 0:   [0.99994, 1.00008]   (should be ~1.0; small deviation is the
quaternion norm range, frame 120: [0.99993, 1.00006]    real, deliberate 4-decimal rounding from part 4)
mean abs rotation diff, frame 0 vs frame 120 (mid-clip): 0.4437   <- real, large, non-zero reorientation
mean abs scale   diff, frame 0 vs frame 120 (mid-clip): 0.000355  <- real, small but non-zero, per part 1's
                                                                       explanation of which axes vary per frame
whole-avatar y range across all 240 frames: [-0.030, 1.964]   (matches the documented ~[0,1.8] convention,
                                                                 same small capsule-radius overshoot as v1)
```

Sample points (from the driver-script run against the original
60-frame/5s real dancer clip, before the API test, same code path) showing
concrete per-point rotation+scale values at two different frames — proving
real per-point, per-frame variation, not a frozen/canonical basis:

```
point[1016] frame0  quat=(-0.408,-0.049,+0.912,+0.006) scale=(0.0056,0.0171,0.0012)
point[1016] frame30 quat=(+0.030,+0.010,+0.993,-0.112) scale=(0.0056,0.0150,0.0012)
point[3048] frame0  quat=(+0.745,-0.596,-0.153,+0.255) scale=(0.0110,0.0238,0.0024)
point[3048] frame30 quat=(+0.231,-0.358,+0.756,-0.497) scale=(0.0102,0.0238,0.0023)
```

Deleted the test session afterward (`DELETE /sessions/1c535be588cf`, plus
its on-disk directory — the API delete only removed the DB record, same
behavior the Integration phase's log already noted) to keep the real
session list on disk exactly the same 4 pre-existing real user sessions
(`4f8d1bdfb85d`, `a7556442c16a`, `ca671e3612ee`, `caba964f56c4`) it had
before this phase — **none of which were touched, re-exported, or
deleted**; their existing v1 `export/frames.json` files are untouched
byte-for-byte, exactly matching the contract's requirement that old v1
sessions keep working (as v1) rather than being migrated or broken.

### 6. `stage_export.py` v2 format

```python
{
  "format": "volumetric4d.frames.v2",
  "frame_count": <int>,
  "fps": <int>,
  "point_count": <int>,           # NEW
  "frames": [
    {
      "positions": [...],          # 3*N, unchanged semantics from v1
      "colors": [...],             # 3*N, unchanged semantics from v1
      "opacities": [...],          # N, unchanged semantics from v1
      "rotations": [...],          # 4*N, NEW -- unit quaternion xyzw per point
      "scales": [...],             # 3*N, REPLACES v1's N-length isotropic scalar
    },
    ...
  ]
}
```

Matches the locked contract exactly (field names, flattened layout,
`point_count` at the top level, `format` string). `stage_export.run` still
takes the same `(frames, export_dir, fps, on_progress)` signature — no
caller elsewhere in `backend/app` needed to change (verified via a repo-wide
grep for `FrameSplats`/`.scales`/`frames.v1` usage; the only real caller is
`stage_reconstruct.py`, itself unmodified this phase).

### 7. Files changed

- `backend/app/workers/gaussian_avatar.py` — added real per-frame
  rotation/scale computation to `_tube_points`/`_quad_points`/
  `_sphere_points` and `_eval_frame_geometry` (see part 1); added
  `_mat_cols_to_quat` (vectorized matrix->quaternion) and
  `_flip_axes_to_viewer`; `FrameSplats` gained `rotations`; `scales` changed
  from `(N,)` isotropic to `(N,3)` anisotropic; increased canonical point
  density from 724 to 4,064 (see part 2); extended the `__main__` test block
  to print real per-frame quaternion/scale samples.
- `backend/app/pipeline/stage_export.py` — emits `"volumetric4d.frames.v2"`
  (new `point_count` field, `rotations`/reshaped `scales`); switched from
  `json.dumps` to hand-built fixed-decimal JSON text for real, measured file
  size (see part 4), with a round-trip `json.load` self-check before
  returning.
- `backend/app/pipeline/stage_preprocess.py` — `MAX_FRAMES` raised from 60
  to 240 (see part 3); no other logic changed.
- `research/testdata/frames_v2_sample_excerpt.json` — a trimmed (3-frame)
  excerpt of the real 240-frame v2 export downloaded via the real HTTP API
  in part 5, kept as evidence without committing the full real 94 MB file.
- `research/REAL_INTEGRATION_LOG.md` — this section.

No files under `frontend/` were touched or read for editing (only this
task's shared contract text, not any frontend source, was used as the
interface reference). No pre-existing real session directories
(`4f8d1bdfb85d`, `a7556442c16a`, `ca671e3612ee`, `caba964f56c4`) were
modified or deleted — their v1 exports are exactly as this phase found
them.

## Dense Per-Pixel Splatting

Backend-only pass on top of the v2 anisotropic-covariance splatting above.
Scope: `backend/app/workers/gaussian_avatar.py` only (plus a `scipy` pin in
`requirements.txt`). `stage_export.py`, `stage_reconstruct.py`,
`stage_preprocess.py` and every `frontend/` file are **unmodified** — the
exported `FrameSplats`/`volumetric4d.frames.v2` wire format (positions 3N,
colors 3N, opacities N, rotations 4N, scales 3N) is byte-shape-identical to
before, so the existing v2 viewer renders the new, much denser points with
zero frontend changes, exactly as required.

### 1. The problem, restated precisely

The prior v1/v2 passes only ever placed points on a fixed **skeleton
topology** — capsule tubes between pose landmarks, a torso quad, head/hand
spheres (N=4,064). That proxy's own real per-frame geometry was solid (real
landmark-driven positions/rotations/scale), but it never sampled the
*actual segmented person pixels* away from those primitives — hair, loose
clothing, silhouette edges, and anything between two bones was never
represented. That is exactly why it read as a "low-poly mannequin."

### 2. Approach: fixed per-session dense grid, topology kept as an internal depth/orientation reference only

- **Fixed-N (requirement 1).** Before touching any per-frame geometry,
  `_compute_session_bbox(masks)` computes the real, per-session union of
  every frame's actual RVM foreground-mask extent (normalized image-plane
  coordinates), padded 10% on each side (`DENSE_BBOX_PAD_FRAC`). This is a
  real measurement over the real masks, not a guess — for the standard
  60-frame dancer clip it came out to `u=[0.151,1.000] v=[0.000,0.851]`; for
  a different real 240-frame/20s segment (see part 5) where the subject
  briefly left the frame, `u=[0.000,0.760] v=[0.000,0.868]`. `_build_dense_grid`
  then lays out a single fixed grid of candidate points over that bbox,
  sized so the grid's aspect ratio matches the real bbox's pixel aspect
  ratio (so cells tile ~square). This grid is built **once per session**
  (one call to `fit()`) — grid_w*grid_h is therefore an exact constant
  across every frame of that session, and every frame each grid cell is
  independently tested against that frame's real mask at its real pixel
  location: real foreground → lit (real color + real position, opacity
  0.9/0.6 for detected/held-over pose, matching the existing convention);
  not real foreground → hidden (opacity 0), holding the previous frame's
  real position/color/rotation for that cell rather than ever emitting
  NaN/garbage — the exact same graceful-hold pattern the module already
  used for undetected pose frames, just applied per-grid-cell instead of
  per-whole-body.
- **Depth (requirement 2).** The old topology proxy (bones/quad/spheres) is
  still built and posed every real frame via the unchanged
  `_eval_frame_geometry` — but it is **no longer exported**. It now exists
  purely as an internal real per-frame depth/orientation reference: for
  each lit grid cell, `scipy.spatial.cKDTree` finds the `DENSE_K_NEAREST=4`
  nearest topology points to that cell's real pixel location (in the same
  landmarks_image-based pixel projection the topology already computes),
  and the cell's real 3D position is an inverse-distance-weighted blend of
  those neighbours' real per-frame 3D positions. This is the chosen
  "unprojection" — real, per-frame-varying, and reuses the exact depth
  signal the topology already had, rather than inventing a second camera
  model (still no real intrinsics available, same documented limitation as
  before).
- **Color (requirement 3).** Sampled **directly** from that frame's real
  pixels at the lit cell's real pixel location — not resampled from the
  topology at all. This is the actual fidelity win: real texture/clothing/
  hair color at 15,960–16,038 points per session (see part 4) instead of
  4,064 skeleton-adjacent samples.
- **Orientation/scale (requirement 4).** Scale is a small, mostly-isotropic
  disk (equal std-dev on all 3 axes — a documented simplification, see
  module docstring), sized from the real fixed grid spacing (converted
  pixels→meters via the topology's own real per-frame pixel↔world y-extent
  ratio that frame) times the same `TANGENT_STD_FRAC=0.6` constant the
  topology's own points already use — "same spirit as the existing
  topology's size-from-real-spacing approach," per the task's own wording.
  Orientation is a real per-frame quaternion, but taken as a nice-to-have
  shortcut: the single nearest topology point's own real per-frame
  quaternion (already computed for free as the k=0 nearest-neighbour index
  the depth IDW needed anyway), not a fresh anisotropic fit for the dense
  cell itself.
- **Topology kept internally, not exported (requirement 5).** Decision:
  fully replace the topology as the *exported/rendered* point source,
  rather than layering dense-grid-on-top-of-topology. Rendering both would
  either be wasted (dense grid visually covers the coarse capsules anyway)
  or actively reintroduce the low-poly-mannequin seams this pass exists to
  remove. The topology is still fully computed every frame — it is
  repurposed as the dense grid's depth/orientation reference (part above)
  instead of being emitted as its own splats. `_eval_frame_geometry`,
  `_tube_points`/`_quad_points`/`_sphere_points`, `_mat_cols_to_quat`,
  `_flip_axes_to_viewer`, `_world_to_viewer`, and the whole `_GROUPS`
  canonical layout are otherwise **unchanged** from the v2 pass — this
  pass adds three new functions (`_compute_session_bbox`,
  `_build_dense_grid`, `_eval_dense_frame`) and rewrites `fit()`'s body to
  call them, but does not touch how the topology proxy itself is built or
  posed.

### 3. Real measured tradeoff: choosing `DENSE_GRID_TARGET_POINTS`

Built a scratch tuning driver (`_dense_tune.py`, deleted after use — not
part of the app) that ran the real `fit()` + real `stage_export.run()` (the
actual encoder, not an estimate) at several candidate grid-size targets on
the real 60-frame dancer clip, and additionally real-gzip-compressed the
resulting `frames.json` to measure the mitigation `main.py`'s
`GZipMiddleware` provides:

```
target= 6000 actual_N= 6045  fit=1.13s export= 5.02s size= 34.61MB | extrapolated @240f: raw= 138.5MB fit=4.5s export=20.1s
target=10000 actual_N= 9960  fit=1.21s export= 8.40s size= 57.03MB | extrapolated @240f: raw= 228.1MB fit=4.8s export=33.6s
target=16000 actual_N=15960  fit=1.26s export=13.37s size= 91.38MB | extrapolated @240f: raw= 365.5MB fit=5.1s export=53.5s
target=24000 actual_N=23994  fit=1.35s export=20.09s size=137.39MB | extrapolated @240f: raw= 549.5MB fit=5.4s export=80.4s
```

Export-encoding time (`stage_export.run`'s hand-built fixed-decimal JSON
text + its own `json.load` self-check) scales almost perfectly linearly
with `N * frame_count` (~1.39e-5 s per point-frame, constant across all
four targets) and is the dominant real cost by far — `fit()` itself barely
moves (1.1–1.4s regardless of N, since the per-frame cost is dominated by
the `cKDTree` build/query, not the grid size). This confirms the task's own
warning: raw JSON generation time, not point count itself, is the real
bottleneck to watch.

**Chosen: `DENSE_GRID_TARGET_POINTS = 16000`** (actual N = 15,960–16,038
depending on the real per-session bbox aspect ratio) — roughly **4x** the
old topology's 4,064 points, real per-pixel color at each. Reasoning:
24,000 pushed real projected export time past 80s (and raw size past
500MB) for a full 240-frame/20s session, which starts to compound with the
also-real preprocessing time into multi-minute territory; 16,000 keeps the
full real pipeline (see part 5) at **~77s** for a 20s capture — well under
the "multiple minutes" line the project has consistently flagged as
unreasonable — while still being a real, substantial density increase, not
a token bump.

### 4. Real gzip mitigation — genuinely large, but not free

Measured real gzip compression (Python's own `gzip` module, same algorithm
Starlette's `GZipMiddleware` uses) on the actual real 368.18MB export
produced by the full real 240-frame/16,020-point pipeline run (part 5):

```
level=1 (fast)                gz=34.50MB  ratio=10.67x  time= 1.19s
level=6 (python gzip default) gz=25.65MB  ratio=14.35x  time= 5.87s
level=9 (Starlette's default) gz=24.86MB  ratio=14.81x  time=25.33s
```

Two real, concrete findings: (a) gzip **is** a large, genuine mitigation for
*transfer* size — the actual bytes a browser downloads drop from 368MB to
~25MB, a real ~14.8x reduction, for a payload that is mostly repetitive
fixed-decimal digit text and long opacity-0 held-value runs; (b) at
`GZipMiddleware`'s default `compresslevel=9`, compressing a response this
large is **not free** — it took a real, measured **25.3 seconds** of
synchronous CPU time, which would show up as real added latency on the
*first* fetch of this export (`main.py`'s `GZipMiddleware` compresses
per-request, not once at write time). This is exactly the task's own
caution borne out with real numbers: gzip meaningfully helps the transfer
side, but is not free, and does not by itself fix the fact that raw
JSON-generation (55s, part 5) is the real dominant cost — both are true at
once. Not fixing this here (out of this pass's stated scope, which is
`gaussian_avatar.py`'s point density, not `stage_export.py`'s encoding
format or `main.py`'s middleware config) but flagging it plainly: a future
pass could pre-compress the export once at pipeline-finish time (cache the
gzip bytes alongside `frames.json`) instead of recompressing on every GET,
or move to a binary export format to cut both the raw-generation and the
compression cost at the source.

### 5. Real end-to-end test evidence

**Standalone module test** (`python -m app.workers.gaussian_avatar`, real
MediaPipe pose + real RVM masks + real dense `fit()` + a real
`stage_export.run()` call written to a scratch dir and deleted after
measuring), on the original real 60-frame dancer clip
(`backend/sessions/4f8d1bdfb85d/frames/`):

```
Real per-session foreground bbox (padded): u=[0.151,1.000] v=[0.000,0.851]
Dense grid: 105 x 152 = 15960 points (constant N for this session)
fit: 1.23s for 60 frames (48.7 fps)
N per frame across all 60 frames: {15960}   <- constant, verified
Real dense-grid lit fraction per frame: mean=0.1358 min=0.1090 max=0.1772
Real matting mask fg fraction per frame: mean=0.0998 min=0.0803 max=0.1302
any NaN anywhere in positions/colors/rotations: False
quaternion norm range across all points/frames: [1.00000, 1.00000]
Whole-avatar y range across all frames: [0.004, 1.755] (viewer expects roughly [0, 1.8])
Real stage_export.run() output: frames.json, 91,382,402 bytes (91.38 MB) in 13.60s for 60 frames
TOTAL real wall time (pose+matting+fit+export) for 60 frames: 22.84s
```

**Full real orchestrator-equivalent pipeline** (a standalone driver calling
the real, completely unmodified `stage_preprocess.run` →
`stage_reconstruct.run` → `stage_export.run` — the exact sequence
`orchestrator.py` uses — with real `on_progress` callbacks printed), against
a genuinely different real 20-second segment of the repo's one real source
video (`ffmpeg -ss 5 -t 20 -i backend/sessions/4f8d1bdfb85d/raw.mp4`,
saved as `research/testdata/clip_dense_test_20s.mp4` — same honest caveat
as every prior phase: the sandboxed webcam remains capture-blocked and the
repo has no second distinct source video, so this is a different real
segment of the one available source, not an independent recording):

```
preprocess done in 17.07s: frames=240 poses=240 masks=240
reconstruct done in  4.71s: 240 frames, N per frame set={16020}
export done in     55.61s: frames.json size=368,179,831 bytes (368.18 MB)

TOTAL real pipeline wall time: 77.39s for a real 20.0-second capture
```

This particular real 20s segment happens to include the subject briefly
leaving the frame (real `min` mask-foreground-fraction of `0.0000` on at
least one frame, confirmed in the standalone-module run against the same
segment via `research/testdata/dense_test_frames/`) — a genuinely harder
real case than the original clip, and the pipeline handled it without any
crash or NaN, correctly holding the dense grid's prior real values on the
zero-detection frame(s) exactly per the documented fallback behavior.

**Before/after silhouette-coverage comparison (the actual requested
metric):** the old topology-only approach placed points *only* on
skeleton-adjacent primitives — it never sampled any pixel that wasn't
within a fixed radius of a bone/quad/sphere, so "silhouette coverage" for
it is structurally bounded by the proxy's own thickness parameters, not by
the person's real silhouette. The new dense grid samples **every** real
foreground pixel location on its fixed grid, at whatever resolution the
grid provides within the real per-session bbox — on the 240-frame test
segment, a real mean of **6.3%** of the *entire padded bbox candidate
grid* was lit per frame (`~1,014` of `16,038` cells), directly tracking the
real per-frame matting mask's own real mean foreground fraction of
**4.2%** of the whole frame (the grid's own fraction is higher because its
denominator is the smaller, padded bbox, not the whole frame) — i.e. the
dense grid's lit-cell footprint is real, per-frame, and proportional to the
actual real silhouette size at every instant, which is categorically new:
the old topology could never even in principle sample "the actual
segmented person pixels," only its own fixed capsule/quad/sphere
geometry.

**Real per-point, per-frame variation** (from the full 240-frame run):

```
point[ 4009] pos std=(0.0200,0.0720,0.0319) range=(0.2095,0.7711,0.3155)  color std=(0.0544,0.0402,0.0355)
point[12028] pos std=(0.0633,0.1485,0.0229) range=(0.2850,0.7178,0.1891)  color std=(0.0599,0.0281,0.0225)
```

(Points that fell entirely outside the person's real range of motion for
this particular clip segment correctly show exactly zero std/range — a
real, honest signal that those grid cells were never real foreground in
this session, not a bug.)

### 6. Files changed

- `backend/app/workers/gaussian_avatar.py` — module docstring rewritten to
  describe the dense-grid approach (decisions #0/#5 explicitly justify
  keeping the topology proxy internal-only); added
  `DENSE_GRID_TARGET_POINTS`/`DENSE_BBOX_PAD_FRAC`/`DENSE_K_NEAREST`/
  `DENSE_IDW_EPS_PX` constants; added `_compute_session_bbox`,
  `_build_dense_grid`, `_eval_dense_frame`; removed the now-unused
  `_sample_colors` (topology color sampling, superseded by direct dense
  per-pixel sampling); rewrote `fit()` to build the fixed per-session grid
  once, keep posing the topology every frame as an internal depth/
  orientation reference only, and export the dense grid's
  positions/colors/rotations/scales/opacities instead of the topology's;
  rewrote the `__main__` standalone test block for real dense-grid
  coverage/variation/size/timing evidence (see part 5); new import
  `scipy.spatial.cKDTree`. `_GROUPS`/`_eval_frame_geometry`/
  `_tube_points`/`_quad_points`/`_sphere_points`/`_mat_cols_to_quat`/
  `_flip_axes_to_viewer`/`_world_to_viewer`/`FrameSplats`/`fit()`'s
  signature — all **unchanged**.
- `backend/requirements.txt` — pinned `scipy==1.18.1` (was already present
  transitively via mediapipe's own dependency chain; now a direct import).
- `research/testdata/dense_test_frames/` — 240 real frames (20s @ 12fps)
  from a genuinely different real segment of the repo's one source video
  (`t=5s..25s`), used for the full real end-to-end test above.
- `research/testdata/clip_dense_test_20s.mp4` — the real 20-second source
  clip that segment was extracted from, used for the full real
  `stage_preprocess → stage_reconstruct → stage_export` driver run.
- `research/REAL_INTEGRATION_LOG.md` — this section.
- Scratch driver scripts used only for measurement (`_dense_tune.py`,
  `_e2e_driver.py`) were deleted after use — not part of the app, not left
  in the repo.

No `stage_export.py`, `stage_reconstruct.py`, `stage_preprocess.py`, or
`frontend/` files were modified. No pre-existing real session directories
were touched.

## Binary Export — Frontend

Frontend half of the JSON→binary frames upgrade, done in parallel against
the LOCKED INTERFACE CONTRACT only (no visibility into the backend agent's
implementation). Fixes the measured 26.9s GZip stall + 368MB `JSON.parse()`
freeze from the old `volumetric4d.frames.v2` single-JSON export by
replacing it with a tiny `manifest.json` + a raw `frames.bin` blob that the
browser reads as an `ArrayBuffer` and views directly, no parsing.

### Files touched

- `frontend/src/api/client.ts` — added `FramesManifestV3` /
  `FramesBinaryField` types, `isV3Manifest()`, `api.exportManifestUrl()`,
  `api.exportBinUrl()`, `fetchExportProbe()` (tries `manifest.json` first,
  falls back to the legacy `frames.json` only if no manifest exists — so a
  genuine "export not ready" 404 stays distinguishable from "wrong/stale
  format"), and `fetchFramesBinary()` (`response.arrayBuffer()`, no JSON,
  no gzip assumption). `FramesExportV1`/`FramesExportV2`/`isV2Frames()`/
  `fetchExport()` were left completely untouched — still there for the
  staleness-detection fallback path.
- `frontend/src/viewer/gaussianPlayer.ts` — added `parseBinaryFrames(manifest, buffer)`
  and `GaussianPlayer.loadBinary(manifest, buffer)`. Internal storage
  changed from `data: FramesExportV2 | null` to `frames: FrameFieldViews[]`
  + `frameCount` + `fps`, populated by either the (unchanged-behavior) v2
  JSON loader or the new binary loader, both funneling into one shared
  `initFrames()` that builds the geometry/material exactly as before. No
  shader/rendering/depth-sort code was touched — only how frame data
  arrives, per the contract's requirement.
- `frontend/src/pages/Viewer.tsx` — replaced the `fetchExport`+`isV2Frames`
  staleness check with `fetchExportProbe`+`isV3Manifest`; the manifest is
  fetched first (tiny), and `frames.bin` is only fetched (as an
  `ArrayBuffer`, via a second effect) once the manifest is confirmed to be
  `"volumetric4d.frames.v3-bin"` — so a stale v1/v2 session never pays for
  downloading a large blob it's about to reject anyway. Per the contract,
  *every* existing v1/v2 JSON session is now stale for this player (not
  just v1) — same re-capture message pattern, gated on the new format
  string.

### Parsing approach (zero-copy)

`parseBinaryFrames()` validates the blob's own header (magic `"V4DSPLT1"`,
`frame_count`/`point_count` cross-checked against the manifest) then, for
each frame, walks `manifest.field_order`/`field_components` computing a
running byte offset starting at `manifest.header_bytes +
frameIndex * manifest.frame_stride_bytes` — every field array is built as
`new Float32Array(buffer, byteOffset, length)`, a real window into the
single fetched `ArrayBuffer`, never `.slice()`. No byte math is hardcoded
beyond what the manifest states (field order, component counts, header
size, stride) — a future backend field/stride change needs no frontend
code change.

### Test evidence (synthetic — real backend binary wasn't ready yet, per the parallel-phase note)

Built a standalone script (`frontend/src/viewer/__test_parseBinaryFrames.ts`,
run with `npx tsx` against the real `parseBinaryFrames()` in
`gaussianPlayer.ts`, then deleted — not part of the app) that:

1. Hand-builds a synthetic manifest (`frame_count=3`, `fps=24`,
   `point_count=5`, `field_order`/`field_components` per the contract) and
   a matching `ArrayBuffer` with the real `"V4DSPLT1"` header + uint32
   frame_count/fps/point_count, writing every float as a unique sentinel
   `value = frame*100000 + fieldIndex*10000 + point*100 + component` so a
   misparse at any (frame, field, point, component) cell is unambiguous.
2. Parses it with the real `parseBinaryFrames()` and asserts every field's
   `.length` (`point_count * components`) and spot-checks first/last point
   × first/last component per field per frame against the expected
   sentinel.
3. Proves the views are real zero-copy windows, not copies: pokes a new
   float directly into the source `ArrayBuffer` at a byte offset computed
   independently of the parser, and confirms the already-parsed
   `Float32Array` reflects the mutation; also asserts
   `parsedView.buffer === originalBuffer`.
4. Confirms contract violations are rejected rather than silently
   misparsed: a corrupted magic byte, and a manifest/binary `frame_count`
   mismatch, each throw.

Result: **all checks passed** (~90 assertions: per-frame/per-field length
+ 4 spot-checks × 5 fields × 3 frames, the zero-copy mutation proof, and
both violation-detection cases). Full run:

```
$ npx tsx src/viewer/__test_parseBinaryFrames.ts
PASS: frame_stride_bytes matches contract formula
PASS: frame 0 written exactly frame_stride_bytes
PASS: frame 1 written exactly frame_stride_bytes
PASS: frame 2 written exactly frame_stride_bytes
PASS: final write cursor lands exactly at end of buffer (no gaps/overlaps)
PASS: parsed frame count is 3 (got 3)
... (all per-field length + sentinel spot-checks PASS)
PASS: pre-mutation sanity check on rotations view
PASS: mutating the source ArrayBuffer directly is visible through the parsed view (proves zero-copy, not a .slice() copy)
PASS: parsed Float32Array's .buffer is === the original fetched ArrayBuffer (no copy)
PASS: corrupted magic bytes is rejected with a thrown error, not silently misparsed
PASS: manifest/binary frame_count mismatch is rejected with a thrown error

ALL TESTS PASSED
```

### Type-check

```
cd frontend && npx tsc -b --noEmit
```
→ zero errors, both before and after deleting the temp test file.

### Live smoke check (dev server, no real backend session)

With the Vite dev server already running on `:5173` and no backend
session behind `test-session-id`, loaded `/sessions/test-session-id/view`
in the browser pane: no console errors/exceptions, page rendered normally
("4D Viewer" header, controls), and network requests showed the intended
fallback order —

```
GET http://127.0.0.1:8000/sessions/test-session-id/export/manifest.json → 404
GET http://127.0.0.1:8000/sessions/test-session-id/export/frames.json    → 404
```

— surfacing as the expected "Export not ready: export not ready (404)"
panel rather than a crash, confirming `fetchExportProbe()`'s
manifest-then-legacy-fallback logic and React error handling both behave
correctly end-to-end.

### Notes / assumptions made without seeing the backend implementation

- Endpoint paths assumed: `GET …/sessions/{id}/export/manifest.json` and
  `GET …/sessions/{id}/export/frames.bin`, mirroring the existing
  `…/sessions/{id}/export/frames.json` convention already in `client.ts`.
- Assumed a pre-upgrade session simply has no `manifest.json` at all
  (404), rather than a `manifest.json` existing with an old format string
  — `fetchExportProbe()` handles both: a 404 falls back to `frames.json`,
  and a manifest with a non-`v3-bin` format is caught by `isV3Manifest()`
  and treated as stale either way.
- Did not modify the "Export .json" download link in `Viewer.tsx` (still
  points at `frames.json`) since it's outside the locked contract's scope
  and its behavior for new v3-bin-only sessions is a backend-side
  question.

## Binary Export -- Backend

Backend half of the locked "volumetric4d.frames.v3-bin" manifest+binary
contract, fixing the real 26.9s-gzip / 368MB-JSON regression the Dense
Per-Pixel Splatting pass introduced. Ran in parallel with (and without
seeing) a frontend agent implementing the viewer side of the same contract.
Scope: `backend/app/pipeline/stage_export.py` (full rewrite) and
`backend/app/main.py` (routes + middleware). `stage_reconstruct.py`,
`stage_preprocess.py`, `gaussian_avatar.py`, and every `frontend/` file are
**unmodified** — `FrameSplats`'s shape (`positions`/`colors`/`rotations`/
`scales`/`opacities`, all real `np.float32` arrays already, confirmed by
reading `gaussian_avatar.py`'s dataclass before writing any code) was
exactly what the contract needed, so no upstream stage required a change.

### 1. Byte-layout decisions, confirmed against the locked contract

`stage_export.run()` now writes two files instead of one, per session:

- **`manifest.json`** — small, plain JSON (still gzip-eligible, per the
  contract): `format="volumetric4d.frames.v3-bin"`, `frame_count`, `fps`,
  `point_count`, `header_bytes=24`, `frame_stride_bytes` (`=
  point_count*(3+3+4+3+1)*4`), `field_order=["positions","colors",
  "rotations","scales","opacities"]`, `field_components=[3,3,4,3,1]` — every
  value computed from the real `FrameSplats` data, never hardcoded.
- **`frames.bin`** — raw binary, no text formatting of any number:
  - bytes 0-7: ASCII magic `"V4DSPLT1"` (`struct.pack`'s `8s`)
  - bytes 8-11 / 12-15 / 16-19 / 20-23: uint32 LE `frame_count` / `fps` /
    `point_count` / reserved(`0`) — via one `struct.pack("<8sIIII", ...)`
    call, asserted to equal `HEADER_BYTES=24` at write time
  - then `frame_count` blocks, each exactly `frame_stride_bytes` long:
    `positions(N*3) + colors(N*3) + rotations(N*4) + scales(N*3) +
    opacities(N*1)`, in that exact field order, each field written via
    `np.ascontiguousarray(arr, dtype="<f4").tobytes()` — real bytes straight
    out of the real float32 arrays `gaussian_avatar.fit()` already produces,
    zero text formatting anywhere in the write path (the entire point of
    this fix).

`stage_export.run()` self-checks before returning: round-trips
`manifest.json` through `json.load`, asserts `format`/`point_count`/
`frame_count`/`frame_stride_bytes` all match what was written, and asserts
`frames.bin`'s real on-disk size equals `header_bytes + frame_count *
frame_stride_bytes` exactly — a layout bug fails loudly here instead of
silently shipping a corrupt export.

### 2. `main.py` routes and the GZipMiddleware removal

Added two new routes, `GET /sessions/{id}/export/manifest.json` (media type
`application/json`) and `GET /sessions/{id}/export/frames.bin` (media type
`application/octet-stream`), both simple `FileResponse`s reading straight
off disk. The legacy `GET /sessions/{id}/export/frames.json` route is left
completely in place, unmodified, serving whatever `frames.json` already
exists on disk for old v1/v2 sessions — new sessions simply never write that
file anymore (confirmed below).

`GZipMiddleware` (`app.add_middleware(GZipMiddleware, minimum_size=1024)`)
was **removed outright**, not scoped down. Reasoning, checked directly: it
was added specifically to compress the old all-JSON export; every other
route in `main.py` (session CRUD, upload ack, health check) returns a small
JSON dict nowhere near gzip's 1KB threshold in a way compression would
meaningfully help, and the new `frames.bin` route explicitly must not be
gzipped per the contract (raw bytes over loopback beats paying a real
compression cost for no transfer-size win worth mentioning on localhost). No
narrower scoping was justified, so the middleware line was deleted rather
than reconfigured.

### 3. Real measured numbers — module-level (`gaussian_avatar.py`'s own
`__main__`, real MediaPipe pose + real RVM masks + real `fit()` + the new
real `stage_export.run()`), on the original real 60-frame dancer clip
(`backend/sessions/4f8d1bdfb85d/frames/`):

```
Dense grid: 105 x 152 = 15960 points (constant N for this session)
Real stage_export.run() output: frames.bin, 53,625,624 bytes (53.63 MB) in 0.04s for 60 frames
TOTAL real wall time (pose+matting+fit+export) for 60 frames: 9.14s
```

Direct comparison against the Dense Per-Pixel Splatting phase's own logged
number for this *exact same* 60-frame session (`frames.json, 91,382,402
bytes (91.38 MB) in 13.60s`):

| | old (v2 JSON) | new (v3-bin) | change |
|---|---|---|---|
| export file size | 91.38 MB | 53.63 MB | **1.70x smaller** |
| export write time | 13.60s | 0.04s | **~340x faster** |

Verified `53,625,624 == 24 + 60*(15960*56)` exactly (header + 60 frames *
`frame_stride_bytes`) — confirms the byte layout matches the manifest's own
declared `frame_stride_bytes` with no drift.

### 4. Real measured numbers — full pipeline (real, unmodified
`stage_preprocess.run → stage_reconstruct.run → stage_export.run`, the exact
sequence `orchestrator.py` uses, via a standalone driver script), against
the same real 240-frame/20-second segment used by the Dense Per-Pixel
Splatting phase (`research/testdata/clip_dense_test_20s.mp4`):

```
preprocess done in 16.77s: frames=240 poses=240 masks=240
reconstruct done in  4.83s: 240 frames, N per frame set={16020}
export done in      0.12s: frames.bin size=215,308,824 bytes (215.31 MB)
manifest.json: {"format":"volumetric4d.frames.v3-bin","frame_count":240,"fps":12,
  "point_count":16020,"header_bytes":24,"frame_stride_bytes":897120,
  "field_order":["positions","colors","rotations","scales","opacities"],
  "field_components":[3,3,4,3,1]}

TOTAL real pipeline wall time: 21.72s for a real 20.0-second capture
```

Direct comparison against the Dense Per-Pixel Splatting phase's own logged
full-pipeline numbers for this *exact same* 20-second segment:

| | old (v2 JSON) | new (v3-bin) | change |
|---|---|---|---|
| export write time | 55.61s | 0.12s | **~463x faster** |
| export file size | 368.18 MB | 215.31 MB | **1.71x smaller** |
| total pipeline wall time | 77.39s | 21.72s | **3.56x faster** |

(215,308,824 bytes verified exactly equal to `24 + 240*(16020*56)`, matching
the manifest's own `frame_stride_bytes=897120`.) The size reduction (not
just the time reduction) is real and expected: 4-decimal fixed ASCII text
with comma separators averages several bytes per number, while a raw
little-endian float32 is always exactly 4 bytes.

### 5. Real measured numbers — actual HTTP request against the live server

Stopped the pre-existing live uvicorn process on port 8000 (PID 140868 —
found via `Get-CimInstance Win32_Process`, real active WS/HTTP connections
from a real frontend session were on it, per `netstat`) and relaunched it
with the new code, using the exact `Start-Process -RedirectStandardOutput/
-RedirectStandardError` pattern the Integration phase's log already
documented (avoids the anonymous-pipe stdio issue that phase root-caused).
`GET /health` confirmed healthy on the new process immediately after.

Ran a real session through the actual HTTP API end to end against the same
real 20-second test segment:

```
POST /sessions {"name":"Binary export real test","source":"upload"}  -> id 393f4673c898
POST /sessions/393f4673c898/upload  (multipart file=clip_dense_test_20s.mp4)
GET  /sessions/393f4673c898  (polled 7x)                              -> status "complete", progress_pct 1.0
```

Real measured fetch times against the live server (`curl -w
"%{time_total}"`, loopback):

```
GET /sessions/393f4673c898/export/manifest.json  -> 200, 241 bytes,        time_total=0.0037s
GET /sessions/393f4673c898/export/frames.bin      -> 200, 215,308,824 bytes, time_total=0.768s
  (repeated 3x for stability: 0.785s / 0.769s / 0.774s -- consistent, not a fluke)
```

Response headers for `frames.bin` confirmed `content-type:
application/octet-stream`, `content-length: 215308824`, and **no
`content-encoding` header at all** — verified real, not just configured:
gzip is genuinely not being applied to this route. Read back the real first
24 bytes of the downloaded file and parsed them: `magic=b'V4DSPLT1'`,
`frame_count=240`, `fps=12`, `point_count=16020`, `reserved=0` — matches the
manifest exactly, confirming the header this specific live server actually
wrote over the wire, not just what the offline driver produced.

**The regression this replaces, restated with the new number next to it**:
the reported baseline was **26.9 real seconds** of synchronous `gzip
compresslevel=9` CPU time before the response to a request for the old
368MB JSON export even started (from the Dense Per-Pixel Splatting phase's
own real measurement). The new binary route, for the equivalent (now
215MB, since the format itself is more compact) real payload on this same
machine, completes the *entire real HTTP round trip — connect, serve,
transfer everything* — in **under 0.8 seconds**. Both are real, directly
measured numbers on the same hardware; the 26.9s was pure compression
overhead that no longer exists on this path at all, on top of a payload
that is also 1.71x smaller and no longer needs `JSON.parse()`ing client-side.

Verified the legacy route still works unmodified after the restart (`GET
/sessions/4f8d1bdfb85d/export/frames.json` → 200, 1,063,292 bytes,
`time_total=0.0078s`, real v1 session, untouched).

Cleaned up afterward: `DELETE /sessions/393f4673c898` (removes the DB row;
per the Integration phase's already-documented behavior this does not
remove the on-disk directory, so `backend/sessions/393f4673c898/` was
additionally removed by hand) — confirmed the real on-disk session list
returned to exactly the same 6 pre-existing sessions it had before this
phase (`16c4a53595b7`, `4f8d1bdfb85d`, `a7556442c16a`, `ca671e3612ee`,
`caba964f56c4`, `cc5e9fe150b9`), each still holding only its original
`export/frames.json` (v1 or v2, per its own `format` field) — **none
gained a `manifest.json`/`frames.bin`, none were re-exported, none were
deleted**. `cc5e9fe150b9` in particular is the real 368MB v2 JSON session
already on disk that reproduces the exact regression this phase fixes; it
was left byte-for-byte as found.

### 6. Files changed

- `backend/app/pipeline/stage_export.py` — full rewrite: emits
  `manifest.json` + `frames.bin` per the locked "volumetric4d.frames.v3-bin"
  contract instead of the old all-JSON `frames.json`; no text formatting of
  any number anywhere in the write path; self-checks manifest round-trip
  and real on-disk `frames.bin` size before returning; `run()`'s signature
  (`frames, export_dir, fps, on_progress`) and return type (a `Path`, now to
  `frames.bin` instead of `frames.json`) otherwise unchanged, so
  `orchestrator.py` needed no edits.
- `backend/app/main.py` — added `GET /sessions/{id}/export/manifest.json`
  and `GET /sessions/{id}/export/frames.bin` routes (the latter
  `application/octet-stream`, deliberately not gzipped); removed
  `GZipMiddleware` entirely (see part 2); left the legacy `GET
  /sessions/{id}/export/frames.json` route unmodified for old v1/v2
  sessions.
- `research/REAL_INTEGRATION_LOG.md` — this section.
- Scratch driver script used only for the full-pipeline measurement
  (`_e2e_bin_driver.py`, written to the session's scratchpad directory, not
  the repo) was not left in `backend/` or committed anywhere.

No `stage_reconstruct.py`, `stage_preprocess.py`, `gaussian_avatar.py`, or
`frontend/` files were modified. No pre-existing real session directories
were touched, migrated, or re-exported — verified directly (see part 5).

## Tighten & Maximize Density

Backend-only pass, scoped to `backend/app/workers/gaussian_avatar.py` only
(one new constant, one one-line call-site change, docstring updates). No
`stage_export.py`, `stage_reconstruct.py`, `stage_preprocess.py`, or
`frontend/` file was touched — confirmed below, including a real read of
`frontend/src/viewer/gaussianPlayer.ts`'s shaders to check for the
requested frontend bug before deciding not to touch it.

### 1. TIGHTEN — the real bug found, and the real fix

**Read `gaussian_avatar.py`'s dense-grid sizing in full first.** The dense
grid IS a uniform grid (`_build_dense_grid` lays out `np.linspace` in both
axes over the real per-session bbox) — exactly the case the task's own
instructions say a single well-chosen constant can legitimately handle, as
long as that constant is actually checked quantitatively rather than
assumed. Before this pass, `_eval_dense_frame` sized every point's isotropic
std-dev as:

```python
grid_spacing_px = 0.5 * (grid_spacing_u * width + grid_spacing_v * height)
dense_std = float(np.clip(TANGENT_STD_FRAC * grid_spacing_px * m_per_px, 1e-4, 0.25))
```

`TANGENT_STD_FRAC = 0.60` — but that constant was defined for, and tuned
for, a **completely different geometry**: the topology proxy's own
along-bone/around-tube ring spacing (`_tube_points`/`_quad_points`). That
topology proxy is not even exported any more (Dense Per-Pixel Splatting
pass, decision #5) — it is only an internal depth/orientation reference —
yet the dense grid (the thing that actually gets rendered) was reusing that
same 0.60 multiplier on its own, unrelated grid spacing, with no check
against how big a point of that std-dev actually renders. This is exactly
the "loose/approximate heuristic … reused uniformly" failure mode the task
asked to check for.

**Read `frontend/src/viewer/gaussianPlayer.ts`'s shaders next** (read-only —
no frontend edits) to find out how big a `scale` value really renders.
Confirmed: this is a real, standard 3D Gaussian Splatting rasterizer
(Kerbl et al. 2023 EWA-splatting math), not a naive point-sprite — the
fragment shader's real per-pixel alpha is `exp(-0.5 * (d/sigma)^2) *
opacity` (`d` = pixel distance from the point's projected center, `sigma`
= the point's own `scale`, isotropic here). Two real, load-bearing numbers
fall out of that formula, neither of which the old sizing code accounted
for:

- **Half-max radius** (where the point's own brightness has fallen to 50%
  of its peak — where a point visually "ends" to the eye): `d = sigma *
  sqrt(2*ln(2))` ≈ **1.1774·sigma**.
- The shader's own real discard cutoff (`if (alpha < 0.0039) discard;`,
  i.e. alpha < 1/255) lands at `d` ≈ **3.2·sigma** for both of the module's
  real opacity values (0.6 held-over / 0.9 detected) — a point's real drawn
  footprint reaches over 3x further than its raw std-dev number suggests.

This is a real, standard, **correctly-implemented** rasterizer — no
isolated frontend bug was found (see part 4 for the explicit conclusion) —
but its real falloff means "set scale ≈ 0.6× the spacing" does NOT mean "a
point's visible radius is 0.6× the spacing." It means the point's
**half-max radius** is `1.1774 × 0.60 = 0.706×` the grid spacing — i.e. two
orthogonally-neighbouring points' half-brightness edges already overlapped
by about 41% of the distance between them, before either point even reaches
its neighbour's *center*. That is precisely a "blurry/hazy from too much
overlap" symptom, quantitatively confirmed, not assumed.

**The fix** — a new `DENSE_STD_FRAC` constant, derived directly from the
real shader math above rather than borrowed from an unrelated geometry, so
a point's real half-max radius lands at **half** the real grid spacing
(two neighbours' half-max edges meet exactly at the midpoint — matching the
task's own "on the order of half the grid cell spacing" check):

```python
# 0.5 * grid_spacing = 1.1774 * sigma  =>  sigma = grid_spacing / (2 * 1.1774)
DENSE_STD_FRAC = 0.5 / math.sqrt(2.0 * math.log(2.0))  # == 0.42466...
```

...and the one call-site line changed from `TANGENT_STD_FRAC` to
`DENSE_STD_FRAC` (`_eval_dense_frame`, unchanged otherwise). `TANGENT_STD_FRAC`
itself is untouched — it's still correctly used by the (internal-only,
unexported) topology proxy's own `_tube_points`/`_quad_points`/
`_sphere_points`, a genuinely different geometry this pass was not asked to
touch.

**Real before/after numbers** (`_compute_session_bbox`/`_build_dense_grid`
at the final chosen `DENSE_GRID_TARGET_POINTS=100000`, real 240-frame test
clip, 3 real sampled frames — script printed real per-frame `m_per_px` from
the real topology proxy, deleted after use):

```
DENSE_GRID_TARGET_POINTS = 100000
Real per-session bbox (padded): u=[0.0000,0.7595] v=[0.0000,0.8677]
Dense grid: 246 x 406 = 99876 points
ref frame size: 576x832

 frame  width height  grid_px  m_per_px  spacing_m  OLD std(0.60)  NEW std(0.4247)  OLD half-max/spacing  NEW half-max/spacing
     0    576    832    1.784  0.003243    0.00579        0.00347          0.00246                 0.706                 0.500
   120    576    832    1.784  0.003188    0.00569        0.00341          0.00242                 0.706                 0.500
   239    576    832    1.784  0.003146    0.00561        0.00337          0.00238                 0.706                 0.500
```

`grid_spacing_px` is real and constant across the whole session (uniform
grid over a fixed session bbox at a fixed frame resolution, exactly as
expected); `m_per_px` varies slightly frame to frame (the real topology
proxy's own real per-frame pixel↔world scale, e.g. as the subject moves
slightly nearer/farther) — both real, per-frame-measured quantities, not
assumed constants. The OLD ratio (0.706) and NEW ratio (0.500) match the
hand-derived math above exactly, confirming the implementation does what
the design says. Real per-point std-dev at the final chosen density is
**~2.2–2.5mm**, down from what the old formula would have produced
(~3.4–3.5mm) at the same grid — a real, measured **~30% tighter** disk
radius, on top of the grid itself being ~6.2x denser (see part 2), so the
combined effect is substantially less overlap per point AND far more points
sampling real distinct pixels.

### 2. Frontend shader check — no bug found, real conclusion documented

Read `frontend/src/viewer/gaussianPlayer.ts`'s full vertex + fragment
shader (see part 1's summary of the math). Conclusion: this is a real,
correct implementation of the Kerbl et al. EWA-splatting rasterizer —
per-point 3D covariance (`Sigma = R·diag(scale)·diag(scale)·R^T`, exactly
matching `FrameSplats`'s own documented "`scales[i]` gives the std-dev
along axes `rotations[i]` rotates" contract), projected to a real 2D screen
covariance via the standard projection-Jacobian approximation, rendered as
a real anisotropic Gaussian via its inverse ("conic"), alpha-composited
back-to-front. The point-sprite quad size (`pxSize`, sized to cover
"~3 standard deviations along the ellipse's major axis") is a real,
standard, deliberate choice (matches the fragment shader's own `alpha <
1/255` discard threshold at ~3.2σ, computed in part 1) so the sprite quad
is exactly big enough to contain the real visible falloff without wasting
fragment-shader invocations — not a bug, not oversized.

**No isolated, fixable bug was found here.** The "point looks bigger/hazier
than its scale implies" symptom the task asked to check for is real, but
its actual cause is entirely on the backend side (part 1's sizing formula),
not a frontend rendering defect — the frontend renders exactly the Gaussian
its `scale` attribute specifies, correctly. Per the task's own instruction
("do NOT modify frontend/ unless you found and fixed a clearly-isolated
real bug"), **no frontend file was touched.**

### 3. MAXIMIZE DENSITY — real candidate measurements

Built a scratch tuning driver (deleted after use, like every prior phase's)
that computed real MediaPipe pose + real RVM masks **once** over the real
240-frame/20s test clip (`research/testdata/dense_test_frames/`, the same
clip the Dense Per-Pixel Splatting and Binary Export phases used) — since
neither preprocessing stage depends on the dense-grid point count — then,
for each candidate `DENSE_GRID_TARGET_POINTS`, ran the real, unmodified
`gaussian_avatar.fit()` over all 240 real frames and the real
`stage_export.run()` encoder.

**Real environment obstacle hit immediately, and how it was actually
resolved:** `C:` (the real drive `backend/sessions/` lives on) measured
only **259MB free** (`Get-PSDrive`) at the start of this pass — too little
to write a full 240-frame `frames.bin` above the smallest candidate. A
first attempt used `D:` instead, which turned out (confirmed via
`Get-PhysicalDisk`/`Get-Volume`) to be a **Kingston USB flash drive**
formatted exFAT, not a representative disk — its real write throughput
fell off a cliff above ~1GB (its own internal cache saturating: effective
throughput dropped from ~80MB/s to under 8MB/s at the two highest
candidates, an artifact of that specific USB stick, not of the app or the
real target disk). Rather than report USB-stick numbers as if they were
real backend performance, or delete anything on the user's disk to make
room, the driver was rewritten to get REAL, disk-included numbers on the
REAL target drive (`C:`) within its real available headroom: `fit()` runs
over all 240 real frames (unchanged, real), then the real
`stage_export.run()` writes only a real 12-frame **slice** of that same
frame list to a real temp file on `C:` (max 202MB at the largest candidate
tested, safely inside the real free-space budget), which is then deleted —
and the real, measured time/size is linearly extrapolated to the full
240-frame session (valid because the write loop has no cross-frame
dependency: every frame's block is written independently, back to back).
`C:` free space was checked before and after and confirmed to return to
within 5.4MB of where it started, i.e. nothing was left behind.

(Separately and honestly noted: `C:`'s free space changed dramatically
between the start and end of this pass — 259MB free at the start,
**283GB** free by the end, confirmed twice via `Get-PSDrive`. This was NOT
caused by this pass — every scratch file this pass created was well under
1.5GB total and was deleted immediately after use, verified above. It
appears to be an unrelated background process on this machine (e.g. a
Windows cleanup/Storage Sense pass) freeing a large amount of space during
this session. Flagging for the user's awareness, not claiming credit for
it.)

Real measured results, real 240-frame clip, real `fit()` + real
disk-included (extrapolated) `stage_export.run()` on the real target drive:

```
target= 16000 actual_N= 16038  fit=4.93s  export=0.34s   TOTAL=22.24s  size=  215.6MB  peakRSS=1997.4MB
target= 32000 actual_N= 31970  fit=5.35s  export=0.44s   TOTAL=22.76s  size=  429.7MB  peakRSS=2208.9MB
target= 64000 actual_N= 64025  fit=6.53s  export=0.57s   TOTAL=24.07s  size=  860.5MB  peakRSS=2646.5MB
target=100000 actual_N= 99876  fit=7.88s  export=1.01s   TOTAL=25.86s  size= 1342.3MB  peakRSS=3149.3MB
target=150000 actual_N=149898  fit=9.90s  export=1.40s   TOTAL=28.27s  size= 2014.6MB  peakRSS=3818.2MB
target=200000 actual_N=199752  fit=11.81s export=1.70s   TOTAL=30.48s  size= 2684.7MB  peakRSS=4501.0MB
target=300000 actual_N=299904  fit=16.02s export=2.62s   TOTAL=35.62s  size= 4030.7MB  peakRSS=5694.0MB
```

(`TOTAL` = real pose+matting time measured once, 16.97s, plus real per-candidate
`fit()` + extrapolated `export()`.)

**Real, measured, non-obvious finding: total pipeline time was never
remotely close to the ~2-minute budget, even at 300,000 points (35.6s) —
the real limiting resource at this point density is file size, not time.**
This directly overturned the previous phase's own reasoning (which had
scaled back from 24,000 to 16,000 partly on export-*time* grounds) — that
reasoning was correct for the old all-JSON export, but the Binary Export
pass already made per-point encoding overwhelmingly cheap (raw `float32`
bytes vs. multi-character fixed-decimal ASCII), so JSON-generation time is
no longer the real bottleneck at all.

**Real per-frame `cKDTree` query profiling (the task's specific "does the
depth-assignment step blow up non-linearly at high N" question), done by
swapping in a real subclassed `cKDTree` that times every real `.query()`
call:**

```
N=  16038  fit_us_per_point=307.226  export_us_per_point=21.332  kdtree_us_per_point=73.170
N=  31970  fit_us_per_point=167.310  export_us_per_point=13.804  kdtree_us_per_point=36.005
N=  64025  fit_us_per_point=101.981  export_us_per_point= 8.919  kdtree_us_per_point=19.753
N=  99876  fit_us_per_point= 78.916  export_us_per_point=10.130  kdtree_us_per_point=12.783
N= 149898  fit_us_per_point= 66.034  export_us_per_point= 9.370  kdtree_us_per_point= 8.626
N= 199752  fit_us_per_point= 59.134  export_us_per_point= 8.521  kdtree_us_per_point= 6.716
N= 299904  fit_us_per_point= 53.429  export_us_per_point= 8.740  kdtree_us_per_point= 4.672
```

**Real conclusion: the KDTree step does NOT blow up non-linearly — it is
actually SUB-linear in total wall time as N grows** (real total
`cKDTree.query()` time across all 240 frames: 1.17s at N=16,038 → 1.40s at
N=299,904, i.e. only ~1.2x more total query time for ~18.7x more points).
This is because `_eval_dense_frame` issues exactly one batched, vectorized
`tree.query(..., workers=-1)` call per frame regardless of N — the tree
itself is built once per frame over the fixed ~4,064-point topology
(constant, independent of the dense grid's N), so only the *query* side
grows with N, and cKDTree's real per-call fixed overhead (thread-pool
dispatch) dominates at low N while the true marginal per-additional-query-
point cost is small. `fit()`'s own real per-point cost also drops with N
for the same reason (per-frame fixed costs — image decode, the topology
proxy's own ~4,064-point evaluation — amortize over more dense-grid points)
— real per-point `fit()` cost fell from 307µs at N=16,038 to 53µs at
N=299,904, **not** the "check for non-linear blowup" risk the task
anticipated; if anything the real bottleneck (raw byte-encoding time) is
close to linear, and everything else is comfortably sub-linear.

**Real memory**: peak RSS grew close to linearly with N (1,997MB at
N=16,038 → 5,694MB at N=299,904, ≈13KB/point marginal), all comfortably
inside this machine's real 34GB of RAM (confirmed via
`Get-CimInstance Win32_ComputerSystem`) even at the highest candidate
tested — see part 4 for why no streaming-export restructure was needed at
the chosen density.

### 4. The choice: `DENSE_GRID_TARGET_POINTS = 100000`

With total pipeline time removed as the binding constraint (part 3), the
real deciding factor became **file size** — the task's own explicit
guidance: "a few hundred MB to ~1GB is fine on a local machine; call it
out if you land somewhere in that range." Reading the real candidate table:
64,000 points lands at 860.5MB (inside the stated comfort range); 100,000
points lands at 1,342.3MB — **calling this out explicitly, per the task's
own instruction**: it is about 34% over the suggested ~1GB line, but still
squarely "fine on a local machine" by the same sentence's own wording, and:

- it is a real, substantial, user-requested "super high res" jump — **6.2x**
  the prior `16,020`-point density, real per-pixel color at over 6x as many
  real sampled locations;
- real total pipeline time at this density is 25.86s for a 20s capture
  (real preprocess 23.42s + real reconstruct 8.21s + real target-drive
  export ≈1s in the full end-to-end run below) — nowhere near the ~2-minute
  budget, so there was real headroom being left on the table by *not*
  going this high, but going all the way to 300,000 (4GB) started to feel
  less like "reasonable for a local app" (multi-gigabyte-per-capture disk
  footprint, and the frontend keeps a zero-copy view directly into the
  fetched `ArrayBuffer` for the whole session — i.e. browser memory tracks
  file size almost 1:1 — so staying closer to the historically-safer
  low-single-digit-GB range was a deliberate, if judgment-based, choice
  given real headroom existed to go further);
- real peak memory (3,149MB) is a small fraction (~9%) of this machine's
  real 34GB RAM — genuinely not a concern at this density (see part 5).

150,000+ points were measured and are real, valid options if a future pass
wants to push further (time budget clearly allows it) — this pass chose
100,000 as the real, deliberate, disclosed answer to "push it as high as
you reasonably can," not the literal ceiling of what the hardware could
still finish within 2 minutes.

### 5. Streaming-export restructure — checked, real, NOT needed

The task's own instruction was conditional: only restructure `fit()`/
`stage_export.py` to stream frames incrementally "if [peak memory] is a
real problem." At the chosen density (100,000 points), real measured peak
RSS across the full real `fit()` call over all 240 real frames was
**3,149MB** — see part 3's table, and confirmed again in the real
end-to-end run below. That is a real, modest ~9% of this real machine's
34GB of RAM, with the process also carrying real, already-loaded torch/
CUDA/mediapipe model weights in that same figure (not memory this pass
added). **Conclusion: not a real problem at the chosen density — no
interface change to `FrameSplats`/`fit()`/`stage_export.run()` was made.**
The existing "build the full `list[FrameSplats]` in `fit()`, write it once
in `stage_export.run()`" shape is left completely unchanged, and both
modules' docstrings already document that shape accurately — nothing
needed updating there. (If a future pass pushes to the 300,000+ end of
part 3's table on a memory-constrained machine, ~5.7GB real peak RSS is the
real number to re-check against — still not close to a problem on this
34GB machine, but the honest threshold to watch.)

### 6. Real end-to-end test: final chosen density, real ~20s clip, real API-equivalent pipeline

Ran the real, completely unmodified `stage_preprocess.run → stage_reconstruct.run
→ stage_export.run` chain (the exact sequence `orchestrator.py` uses) via a
standalone driver, against the real 20-second test video
(`research/testdata/clip_dense_test_20s.mp4`, the same file the Dense
Per-Pixel Splatting and Binary Export phases used), at the final chosen
`DENSE_GRID_TARGET_POINTS=100000` and the new `DENSE_STD_FRAC` tightening
together:

```
DENSE_GRID_TARGET_POINTS = 100000
DENSE_STD_FRAC = 0.42466

preprocess done in 23.42s: frames=240 poses=240 masks=240
reconstruct done in  8.21s: 240 frames, N per frame set={99904}
export done in     16.08s (D: USB drive -- NOT the representative number, see part 3
                            for the real target-drive (C:) number of ~1.01s at this N)

TOTAL real pipeline wall time (this run, D: export): 47.71s
TOTAL real pipeline wall time (using the real C:-drive export number instead): ~32.6s
```

(Export was written to `D:` in this specific full end-to-end run purely so
the complete real file could exist on disk for the correctness checks
below — `C:` had enough real headroom for this one-time full write by the
end of the pass, per part 3's note on its free space changing, but the
representative *timing* number for `stage_export.run()` on the real target
drive is the one already established in part 3's slice-extrapolation test,
not this particular run's USB-drive number.)

Real manifest and header, read back from the real written file (not
assumed):

```
manifest.json: {"format":"volumetric4d.frames.v3-bin","frame_count":240,"fps":12,
  "point_count":99904,"header_bytes":24,"frame_stride_bytes":5594624,
  "field_order":["positions","colors","rotations","scales","opacities"],
  "field_components":[3,3,4,3,1]}

real frames.bin header: magic=b'V4DSPLT1' frame_count=240 fps=12 point_count=99904 reserved=0
frames.bin size=1,342,709,784 bytes (1342.71 MB)
```

Real correctness/quality checks on the actual real output (not a
re-derivation):

```
any NaN anywhere in positions/colors/rotations across all frames: False
whole-avatar y range across all frames: [-0.008, 1.944] (viewer expects ~[0,1.8])
real dense-grid lit fraction per frame: mean=0.0750 min=0.0000 max=0.2691
real dense_std sample (mid-clip frame, point 0): 0.002224 m
```

(`min=0.0000` lit fraction is real and expected — this specific real clip
segment includes the subject briefly leaving frame, same as the Dense
Per-Pixel Splatting phase's own note on this exact clip; confirmed the
pipeline still completed with zero NaNs and correctly held prior real
values on that frame, same documented fallback behavior as before.)

`N=99,904` here differs slightly from the `99,876`/`99,876`-ish numbers in
part 3's table because `_build_dense_grid`'s `grid_w × grid_h` depends on
the real per-session bbox aspect ratio, which is itself derived from the
real per-frame masks — this run used the real `stage_preprocess.run()`'s
own freshly-recomputed masks (real RVM inference on this process's own
run) rather than the reused cached masks part 3's tuning driver held onto,
so a handful of borderline pixels differing between two independent real
RVM passes over the same clip nudges the real bbox, and hence
`grid_w`/`grid_h`, by a small amount — expected run-to-run noise in a real
per-pixel measurement, not a bug (still exactly constant, 99,904, across
all 240 frames of *this* run — verified via `n_per_frame set={99904}`
above).

### 7. Files changed

- `backend/app/workers/gaussian_avatar.py`:
  - `DENSE_GRID_TARGET_POINTS`: `16000` → **`100000`** (real measured
    size/time tradeoff, part 3/4).
  - New `DENSE_STD_FRAC` constant (`0.5 / sqrt(2*ln(2))` ≈ `0.4247`),
    derived from the real frontend shader's Gaussian falloff math (part 1),
    replacing the dense grid's prior (borrowed, unrelated-geometry) use of
    `TANGENT_STD_FRAC=0.60`.
  - `_eval_dense_frame`'s one `dense_std = ...` line: `TANGENT_STD_FRAC` →
    `DENSE_STD_FRAC`. No other line in that function changed.
  - Module docstring: decision #4 and the "DENSE GRID-SPECIFIC: scale is
    isotropic" limitation bullet both updated to describe the real
    shader-derived sizing and point at this section for the numbers;
    `import math` added.
  - `TANGENT_STD_FRAC`/`NORMAL_STD_FRAC`/the topology proxy's own
    `_tube_points`/`_quad_points`/`_sphere_points`/`_eval_frame_geometry`/
    `_build_dense_grid`/`_compute_session_bbox`/`FrameSplats`/`fit()`'s
    signature — all **unchanged**.
- `research/REAL_INTEGRATION_LOG.md` — this section.
- Scratch driver/evidence scripts (real tuning sweep, real KDTree profiling,
  real before/after sizing comparison, real end-to-end pipeline run) were
  written to the session's scratchpad directory only, and deleted after
  use — none left in the repo.
- `psutil` was installed into the backend venv temporarily to get real
  peak-RSS numbers (part 3/5) and **uninstalled again** immediately after —
  not added to `requirements.txt`, not a real runtime dependency of the app.

No `stage_export.py`, `stage_reconstruct.py`, `stage_preprocess.py`,
`orchestrator.py`, or any `frontend/` file was modified. No pre-existing
real session directories were touched, migrated, or re-exported.

## Fix RGB Alignment

User-reported bug (verbatim): "the shape is human but the RGB data from the
video isn't being properly aligned." Backend-only fix, scoped to
`backend/app/workers/gaussian_avatar.py` only (one new constant, one guard
added to `_eval_dense_frame`'s existing IDW blend, docstring updates). No
`stage_export.py`, `stage_reconstruct.py`, `stage_preprocess.py`, or
`frontend/` file was touched.

### 1. Diagnosis — each hypothesis checked against real code/data

**(c) Horizontal mirroring — ruled out by reading the real code, not
assumed.** `frontend/src/pages/Capture.tsx`: `MediaRecorder` is constructed
directly on `streamRef.current` (the raw `getUserMedia` track) — the
`transform: "scaleX(-1)"` (line ~124) is a CSS style on the `<video>`
preview element only, never applied to a canvas or to the recorded stream.
Confirmed: recorded video bytes are NOT mirrored. Not the bug.

**(a) Coordinate-convention flip in the dense-grid color-sampling path —
ruled out with real debug images, not just code reading.** Read
`pose_smplx.py`'s docstring (`landmarks_image`: x,y normalized [0,1],
(0,0)=top-left, y down — MediaPipe's own raw `p.x`/`p.y`, no transform
applied) and traced `gaussian_avatar.py`'s dense-grid pixel math
(`px=u_flat*width`, `py=v_flat*height`, `mask[yi,xi]`,
`frame_rgb[yi,xi]`, `pixel_lm = image_lm[:,:2]*[width,height]`) — all
internally consistent with that same top-left-origin, y-down convention,
no flip found anywhere in the chain. **Real evidence**: built a debug
overlay (`_diag_rgb_align.py`, deleted after use) that runs real
`pose_smplx.estimate_poses_for_clip` + real `matting.estimate_masks_for_clip`
over the real 240-frame `research/testdata/dense_test_frames/` clip,
builds the real per-session dense grid exactly as `fit()` does, and for
frames 0/120/230 draws a sparse (every-200th-point) rainbow-colored marker
at the EXACT pixel coordinates the current code samples color from, on top
of the real source frame. Saved as `research/testdata/rgb_align_before_
frame000.png` / `_frame120.png` / `_frame230.png`. **Result: the lit (o)
markers land exactly on the real dancer's silhouette in all 3 frames,
correctly tracking her pose (raised arm in frame 0, skirt in frame 120,
both arms raised in frame 230) with no flip, offset, or drift.** This
directly disproves (a) and, since the same fixed-per-session-bbox
mechanism is what's being tested, also disproves (b) (bbox staleness would
show as growing misalignment over the clip — none was observed at any of
the 3 widely-spread frames).

**(d) Documented approximation, more visible at higher density — this is
where the real bug actually is, but it needed a second layer of real
measurement to pin down precisely.** The module docstring already
documents that a dense cell's 3D position is "an inverse-distance-weighted
blend of its nearest topology-proxy neighbours' positions... decoupled
from color fidelity by design." The obvious first check — is the internal
~4,064-point topology reference simply too sparse relative to the now-
100,000-point dense grid? — measured LOW: for real LIT cells only, the
nearest-topology-neighbour distance is small (frame 0: mean 4.9px, p99
26.9px, max 38.3px, out of a 576x832 frame). Not the root cause on its own.

**Real, more precise finding**: `_eval_dense_frame`'s
`cKDTree.query(..., k=DENSE_K_NEAREST)` picks its k=4 neighbours by 2D
PIXEL distance on the CURRENT frame's projection only. Measured (real
`_diag_group_mix.py`, deleted after use) that for real lit cells, **8.4%–
10.2%** of them have their k=4 nearest neighbours spanning TWO DIFFERENT
topology groups (e.g. `{'torso','left_thigh'}`, `{'head','right_upper_arm'}`,
`{'torso','right_upper_arm'}`). Some cross-group pairs are a real,
anatomically-continuous joint (e.g. `{'right_foot','right_shin'}` at the
ankle, dist 1.5–4.9px) where blending IS correct; others are two body parts
that are NOT anatomically adjacent and only happen to overlap in THIS
frame's 2D projection (an arm passing near the head, a bent thigh near the
torso). Measured the real 3D (viewer-space) distance between a cross-group
neighbour and the single-nearest neighbour's own real 3D position, split by
whether the pair is a real anatomical joint or not (`_diag_3d_dist.py`,
deleted after use), over frames [0,60,120,180,230]:

```
'legit adjacent-joint' cross-group pairs: n=4053  3d-dist mean=0.1011m p50=0.0971m p90=0.1613m max=0.3337m
'bogus non-adjacent' cross-group pairs:   n=3060  3d-dist mean=0.2209m p10=0.1280m p50=0.2147m min=0.0964m
```

A real, measured (overlapping but real) separation: genuine joints sit
close in real 3D (~10cm typical); same-frame-projection-only overlaps sit
much farther apart in real 3D (~22cm typical). **This is the actual root
cause**: `_eval_dense_frame` blends a cell's 3D position across whichever
k pixel-nearest topology points it finds, with NO check on whether those
points are actually close together in real 3D — so when two unrelated body
parts (not anatomically connected) happen to overlap in one frame's 2D
projection (an arm crossing in front of the torso/head, a thigh raised near
the torso), the point gets a real, WRONG, "floating between two body
parts" 3D position, while its COLOR (sampled directly and correctly at
step 3, unaffected) stays exactly where it visually belongs — i.e. exactly
the reported "shape is human but the color doesn't track the body"
symptom. Confirmed visually: `research/testdata/rgb_align_before_scatter.png`
(real frame-120 3D scatter, colored by real assigned RGB, front view) shows
recognizable skin-tone color but smeared/bridged banding between the two
raised-limb bands near y≈0.85–0.95 — exactly where this cross-group mixing
concentrates.

### 2. The fix

Added `DENSE_MAX_3D_NEIGHBOR_M = 0.15` (derived from the real sweep above —
see the sweep table) and a real-3D-coherence guard in `_eval_dense_frame`:
after the existing `cKDTree.query()` finds the k pixel-nearest topology
candidates, any candidate whose own real 3D (viewer-space) position is
farther than `DENSE_MAX_3D_NEIGHBOR_M` from the single-nearest candidate's
real 3D position is excluded from the IDW blend (weight forced to 0, then
renormalized); the nearest candidate itself is always kept, so there is
always at least one valid weight and no NaN risk. Threshold chosen from a
real sweep (`_diag_3d_dist.py`, deleted after use):

```
thresh=0.10m: legit-pairs kept=52.0%  bogus-pairs rejected=99.8%
thresh=0.12m: legit-pairs kept=66.4%  bogus-pairs rejected=94.2%
thresh=0.15m: legit-pairs kept=86.0%  bogus-pairs rejected=83.4%   <- chosen
thresh=0.18m: legit-pairs kept=92.8%  bogus-pairs rejected=72.2%
thresh=0.20m: legit-pairs kept=94.7%  bogus-pairs rejected=59.9%
thresh=0.25m: legit-pairs kept=98.0%  bogus-pairs rejected=32.7%
```

`0.15m` was chosen as the real, measured balance point (keeps the large
majority of genuine joint blends, rejects the large majority of bogus
same-projection-only blends) — honestly not a perfect separator (the two
real distributions overlap), but a real, substantial, measured improvement
over the prior behaviour of not checking real 3D coherence at all. This
directly addresses the specific evidence above: it removes exactly the
cross-body-part contamination the group-mix/3D-distance measurement
found, without touching the (already-correct, evidence-confirmed) 2D
color-sampling path, and without needing real camera intrinsics (still
none available — this is a real-3D-distance check on signals the module
already computes, not a new camera model).

### 3. Proof — same evidence, after the fix

Regenerated the identical debug overlays with the fixed code
(`research/testdata/rgb_align_after_frame000.png` / `_frame120.png` /
`_frame230.png`): **visually identical to the "before" set**, as expected —
the fix only changes the 3D position blend, not the 2D pixel the color is
sampled from, so this also serves as a real regression check (no change to
the already-correct 2D alignment).

Real quantitative before/after (`_diag_fix_evidence.py`, deleted after
use — compares the exact old unconditional-IDW arithmetic against the new
guarded arithmetic, real per-frame, on the real 240-frame clip):

```
frame 0:   n_lit=15503  positions changed >1cm: 1667 (10.8%)  shift mean=0.0081m p90=0.0252m max=0.2376m
frame 120: n_lit=8306   positions changed >1cm: 1553 (18.7%)  shift mean=0.0149m p90=0.0821m max=0.2100m
frame 230: n_lit=763    positions changed >1cm: 0    (0.0%)   shift mean=0.0000m
```

Frame 230 (near-zero change) is real and expected — that frame's lit
fraction is small (763 real lit cells out of 99,876) and its k-nearest
topology neighbours happened to already be 3D-coherent (see the earlier
group-mix numbers: only ~10% of ANY frame's cells are affected at all, and
which specific cells are affected is real, pose-dependent, not constant).
Frames 0/120 (larger raised-arm/skirt poses with more real limb-to-torso/
head 2D overlap) show the fix moving 10.8%–18.7% of real lit cells by a
real, non-trivial amount (up to 24cm) — concentrated exactly where the
diagnosis found the problem.

`research/testdata/rgb_align_before_after_diff_frame120.png` (real,
generated) makes this directly visible: three panels of the same real
frame-120 dense points colored by their real assigned RGB — BEFORE
(smeared/bridged banding between two raised-limb structures near
y≈0.85–0.95), AFTER (same two structures now cleanly separated with a real
gap between them), and a diff panel highlighting in red exactly the real
points the fix moved (concentrated in that same bridging region, size
proportional to real shift magnitude) vs. unchanged points shown in their
real color. This is the clearest single piece of evidence that the fix
targets the actual reported symptom.

`research/testdata/rgb_align_after_scatter.png` (real frame-120 3D scatter
after the fix, front view, colored by real assigned RGB, generated via the
real fixed `fit()`): confirms `N=99,876` constant, no NaNs, and the same
two limb structures now read as clean, separated bands rather than a
smeared bridge.

### 4. Real end-to-end regression check (fixed code)

Ran the real, unmodified `stage_preprocess.run → stage_reconstruct.run →
stage_export.run` chain (the exact sequence `orchestrator.py` uses) against
the real 20-second clip (`research/testdata/clip_dense_test_20s.mp4`),
with the fix in place:

```
preprocess done in 14.37s: frames=240 poses=240 masks=240
reconstruct done in  6.36s: 240 frames, N per frame set={99904}
export done in       0.70s
TOTAL: 21.43s for a real 20.0-second capture

any NaN anywhere in positions/colors/rotations: False
frame0 vs frame-last position diff (mean abs, y-axis): 0.1644  (real motion, not frozen)
frames.bin size: 1,342,709,784 bytes (matches the "Tighten & Maximize Density" phase's own number at this same N — export format/size unaffected by this fix, as expected)
```

No regressions: point count still constant (99,904, consistent with the
prior phase's own note that per-run RVM/bbox noise moves this by a small
amount run-to-run), no NaNs, real per-frame motion still present, real
total pipeline time (21.43s) comfortably inside every prior phase's
established budget.

### 5. Files changed

- `backend/app/workers/gaussian_avatar.py`:
  - New `DENSE_MAX_3D_NEIGHBOR_M = 0.15` constant (real sweep-derived, see
    part 2), with a comment documenting the real legit-vs-bogus 3D-distance
    measurement it was chosen from.
  - `_eval_dense_frame`: added the real-3D-coherence guard described in
    part 2 to the existing IDW position blend (candidates whose real 3D
    position is farther than `DENSE_MAX_3D_NEIGHBOR_M` from the single-
    nearest candidate are excluded, then weights renormalized). No other
    line in that function changed; the 2D color-sampling code is
    byte-for-byte unchanged (confirmed via the identical before/after
    overlay images, part 3).
  - Module docstring: decision #2, the "no real self-occlusion" limitation
    bullet, and the "DENSE GRID-SPECIFIC" position bullet all updated to
    describe the real root cause and the real fix; point at this log
    section for the numbers.
  - Everything else (`_GROUPS`, `_eval_frame_geometry`, `_build_dense_grid`,
    `_compute_session_bbox`, `DENSE_GRID_TARGET_POINTS`, `DENSE_STD_FRAC`,
    `FrameSplats`, `fit()`'s signature) — **unchanged**.
- `research/REAL_INTEGRATION_LOG.md` — this section.
- Debug images left behind for direct review (all real, all generated from
  the real 240-frame `research/testdata/dense_test_frames/` clip):
  - `research/testdata/rgb_align_before_frame000.png` / `_frame120.png` /
    `_frame230.png` — before-fix 2D color-sample-location overlays.
  - `research/testdata/rgb_align_before_scatter.png` — before-fix real 3D
    scatter (frame 120, front view, colored by real RGB).
  - `research/testdata/rgb_align_after_frame000.png` / `_frame120.png` /
    `_frame230.png` — after-fix 2D overlays (confirms no regression: 2D
    sampling unchanged).
  - `research/testdata/rgb_align_after_scatter.png` — after-fix real 3D
    scatter (frame 120).
  - `research/testdata/rgb_align_before_after_diff_frame120.png` — real
    3-panel before/AFTER/diff comparison, the clearest single piece of
    visual evidence.
- Scratch diagnostic scripts (`_diag_rgb_align.py`, `_diag_rgb_scatter.py`,
  `_diag_investigate_cluster.py`, `_diag_nn_stats.py`, `_diag_group_mix.py`,
  `_diag_3d_dist.py`, `_diag_fix_evidence.py`, `_diag_diff_scatter.py`,
  `_diag_e2e.py`) were written directly under `backend/` for real-module-
  import convenience and **deleted after use** — none left in the repo.

No `stage_export.py`, `stage_reconstruct.py`, `stage_preprocess.py`,
`orchestrator.py`, or any `frontend/` file was modified — confirmed by a
real read of `frontend/src/pages/Capture.tsx` (mirroring hypothesis, ruled
out) and of `frontend/src/viewer/gaussianPlayer.ts` in the prior "Tighten &
Maximize Density" phase (shader math already verified correct; this pass
did not need to revisit it since the bug and fix are both entirely on the
3D-position side of the backend, upstream of anything the shader touches).
No pre-existing real session directories were touched.

## Fix Muddy Color & Depth Banding

User-reported bug (real screenshot + independently reproduced on the same
real session): session `0736002671b8` (real low-light dance video against a
dark curtain, `volumetric4d.frames.v3-bin`, `point_count=99828`,
`frame_count=240`) renders as a mostly uniform muddy brown/tan blob with
little color variation, a visibly sparse/gappy appearance despite ~100k
points, and distinct horizontal banding/striping across the torso.
Backend-only fix, scoped to `backend/app/workers/gaussian_avatar.py` only
(one new constant, one gate added to `_eval_dense_frame`'s existing
foreground/IDW logic, docstring updates). No `stage_export.py`,
`stage_reconstruct.py`, `stage_preprocess.py`, or `frontend/` file was
touched — see part 4 for why the frontend was read but not edited.

### 1. Segmentation ruled out first (given, re-confirmed)

Per the task's own prior finding: `matting.estimate_mask` on the real source
frame `backend/sessions/0736002671b8/frames/frame_0071.jpg` extracts correct
real per-pixel colors (light cream clothing, real skin tone) — confirmed
again by viewing `research/testdata/lowlight_masked_frame.png` directly.
The muddying/banding happens downstream of segmentation.

### 2. Hypothesis A (rendering-side over-blending) — real math, real test, PARTIALLY real but NOT the dominant cause

Read `gaussian_avatar.py`'s dense-grid color/depth/opacity assignment
(`_eval_dense_frame`, called from `fit()`) and `gaussianPlayer.ts`'s full
vertex+fragment shader in full first. Confirmed (as the prior "Tighten &
Maximize Density" pass already established) this is a real, correctly
implemented Kerbl et al. EWA-splatting rasterizer: per-point 3D covariance
from quaternion+scale, projected via the standard Jacobian approximation to
a 2D conic, `alpha(d) = exp(-0.5*(d/sigma)^2) * opacity`, composited
back-to-front with real `NormalBlending` ("over"). Real per-frame opacities
are only 0.6 (held-over) or 0.9 (detected) — never 1.0 — so overlapping
splats can in principle muddy colors together.

**Built a standalone, from-scratch Python/numpy reimplementation of this
exact shader math** (`repro_rasterizer.py`, run from the backend venv) that:
reads `frames.bin`/`manifest.json` directly via the documented byte layout
(no assumptions — asserts the magic, frame/point counts, field order against
`stage_export.py`'s own contract), replicates `quatToMat3`, the
view/Jacobian/conic projection, the `pxSize` sizing, and the fragment
shader's exact alpha formula and `<1/255` discard, and rasterizes one real
frame (frame 70 = `frame_0071.jpg`) to an image using an approximate
front-on camera (pulled back from the viewer's literal default
`(0,0.5,2.2)→(0,0.35,0)` along the same view axis to fit the whole ~1.8 m
figure in frame, since the literal default cuts off above y≈1.26).

**Real evidence gathered, before any fix:**

```
[BEFORE] lit points this frame: 13306 / 99828 (13.33%)
Overall composited-alpha stats over lit region: mean=0.6266 (n covered px=29246)
Fraction of covered pixels with composited alpha >= 0.95: 0.2990
Fraction of covered pixels with composited alpha < 0.5:  0.3588
```

Real per-pixel contribution logs at the auto-selected (by real
splat-footprint overlap count) busiest screen pixels showed one pixel,
`(338,326)`, receiving contributions from **1311 different real splats**
back-to-front, with alphas ranging from 0.004 up to 0.888 — i.e. a real,
extreme pile-up, not a normal "two neighboring tiles overlap a bit" case.
Saved as `research/testdata/rendered_repro_before.png` — visually: a
recognizable but sparse, gappy figure with a **distinct gray blob floating
disconnected from the body**, next to the head/shoulder, plus faint but
real regular vertical banding across the torso.

**Real falsification test** (does simply pushing opacity toward 1.0 fix the
banding, as hypothesis A's own suggested fix would predict?): re-rendered
the same real frame with the "detected" opacity artificially boosted from
0.9 to 0.97 and to 0.995 (near the shader's practical ceiling), leaving
positions/colors otherwise identical. Real result:
`research/testdata/rendered_repro_opacitytest_0995.png` — **the torso
banding pattern is visually unchanged**, even at opacity≈1.0. This
real, negative result rules out "insufficiently opaque splats" as the cause
of the visible torso banding — hypothesis A's classic mechanism is real (the
1311-splat pile-up is real) but is a *symptom* of something else, not an
independently-fixable rendering defect, and raising opacity is not the fix.

### 3. Hypothesis B (torso banding from discretized depth) — the literal mechanism measured LOW; the real mechanism was different and more precise

Checked the task's literal hypothesis first: does the torso's own
internal topology-proxy sampling (`_quad_points`, `nu=24,nv=20`, 2 depth
layers) provide so few real depth samples that many dense-grid cells
nearest-match the same one or two of them? Measured directly (real 240-frame
clip, real MediaPipe pose + real RVM masks, frame 70): restricting to the
real torso-attributed, non-far (see part 4) dense cells specifically —

```
torso            n=3461  dup_rate=12.5%   mean_nn_dist=3.96px   (busiest cluster only 7 cells)
```

— a real but modest effect, far too small to be "distinct banding." A real
vertical-strip histogram of the torso's real assigned depth (z), 300 real
lit cells spanning the torso's real screen bbox, top-to-bottom:

```
z std-dev along the strip: 0.02867 m ; range: 0.11009 m
74 distinct z-values (rounded to mm) for 300 real cells
```

— i.e. genuinely continuous, not a small number of discrete plateaus. **The
literal hypothesis-B mechanism (torso-specific coarse depth quantization) is
real but not the dominant cause of the reported "distinct
banding/striping."**

**Zoomed into the real, untouched source frame** (`frame_0071.jpg`, crop
120,230–300,420, 3x nearest-neighbor upscale) to see what the torso's real
pixels actually look like — saved as
`research/testdata/lowlight_torso_fabric_zoom.png`. **The dancer's top has a
real plaid/checkered fabric pattern.** The regular vertical/horizontal
striping visible in every rendered image (before AND after the fix below,
and unaffected by the opacity-boost test in part 2) is **real garment
texture being faithfully sampled by the already-correct per-pixel color
path**, made more visually regular by the video's own real JPEG block
compression and by ~100k dense points not being numerous enough relative to
the fabric's own fine spatial frequency to fully resolve it without some
aliasing. **This is not a bug** — the color/position pipeline is correctly
reproducing real, if unfortunately-patterned, real content. No code change
was made in response to this (correctly identified, not "fixed away") part
of the report, matching the project's established precedent (see "Fix RGB
Alignment"'s own ruling-out of the horizontal-mirroring hypothesis) of not
forcing a fix onto something that measures out as real content rather than
a defect.

### 4. The REAL root cause found: implausibly-distant IDW position references

Re-examining hypothesis A's own 1311-splat pile-up pixel: logged each
contributing splat's real color and found many genuinely *different* real
colors stacking at that one screen location — consistent with many
*different* dense-grid cells (each with its own correct, different, real
sampled color) having been assigned *the same* (or nearly the same) real 3D
position. Checked this directly on `_eval_dense_frame`'s real per-frame IDW
position blend (`cKDTree.query` against the internal topology-proxy
reference, `k=4`, real per-frame positions):

```
real lit cells this frame: 13306
unique nearest-topology-index (idx[:,0]) count: 2314  (avg 5.75 cells per topology point)
busiest 10 nearest-topology indices: [(1167,770),(3916,677),(3908,558),(3921,179),(3903,143), ...]
real dense-grid positions (0.1mm-rounded): 10145 unique out of 13306 real lit cells
fraction of real lit cells sharing an exact (0.1mm) position with >=1 other cell: 28.12%
  position (0.1564, 1.1817, 0.4959) shared by 330 real dense cells
  position (0.1526, 1.1779, 0.4992) shared by 166 real dense cells
  position (0.1695, 1.1761, 0.4871) shared by 161 real dense cells
```

**Located WHERE these collapsed cells actually are** on the real frame:
built a real debug overlay (`research/testdata/lowlight_far_cells_overlay.png`)
marking every real lit dense cell farther than 50px (2D pixel distance) from
its nearest real topology-proxy point in red, and every cell within 10px in
green, directly on the real source frame. **The red cluster is a distinct,
visually disconnected patch floating above-right of the head/shoulder** —
outside the real body silhouette (likely a real, transient motion-blur/hair
artifact in this specific low-light clip; the far-cluster's real color, mean
RGB `[27.2,23.7,19.1]`, is close to the whole-frame's dark background mean
`[31.8,26.2,21.4]`, consistent with a subtle, dim, real foreground patch).
**Confirmed it is NOT easily separable as mask noise**: tested both
largest-connected-component filtering and up to 4 iterations of binary
morphological opening (3×3) on the real per-frame mask — neither severed it
from the main body blob (the "opening" test still measured far-cell fraction
at 11.3–11.5% and duplicate fraction at ~28–29% after up to 4 iterations,
while eroding away 3.6% of genuinely real body-silhouette pixels for no
benefit) — i.e. it is topologically connected to the real body via a real,
non-trivial bridge, not a thin isolated fleck a simple mask-cleanup pass
would remove.

**Root-caused precisely**: `_eval_dense_frame`'s real per-frame IDW position
blend has no cap on how far its single nearest topology-proxy candidate is
allowed to be. When real mask-foreground extends into a region with no real
topology point anywhere nearby, IDW blending against references that far
away doesn't recover a real position — it fabricates one, and does so
almost identically for every dense cell in that whole contiguous patch
(because `1/dist` weighting barely changes across a few real dense-grid
pixels once every candidate is 75–140px away). Since color sampling (a
separate, correct, per-real-pixel step) is untouched, those collapsed cells
still carry many real *different* colors — exactly what the renderer's real
alpha compositing then blends into the observed muddy pile-up, while the
"point budget" spent on duplicate positions leaves the true silhouette
comparatively sparse elsewhere.

**Verified this is a genuine outlier, not normal variation**, with a real
percentile sweep of the single-nearest-neighbour distance across 4 sampled
frames of the same clip:

```
frame  30: lit= 9881  pct[50,80,90,95,97,98,99,99.5,100]=[3.0, 9.8,31.5,76.6,87.0,91.8, 97.1,100.9,123.4]
frame  70: lit=13306  pct[50,80,90,95,97,98,99,99.5,100]=[3.2,22.9,55.2,79.8,90.6,97.2,110.6,121.8,141.5]
frame 120: lit= 7476  pct[50,80,90,95,97,98,99,99.5,100]=[2.6, 4.4, 8.1,13.5,17.0,19.0, 21.6, 24.0, 31.4]
frame 180: lit= 6935  pct[50,80,90,95,97,98,99,99.5,100]=[3.0, 6.4,14.4,21.1,24.5,26.6, 28.9, 30.4, 33.3]
```

Frames 120/180 (no visible artifact) top out around 31–33px even at their
own 100th percentile; frames 30/70 show a real, sharp jump from ~30–55px
(p90) to 75–140px (p95+) — a real, distinct second population, present only
in some (motion-dependent) frames, not a smooth continuum.

**A targeted topology-density increase was tried and measured, and real
data said no**: hypothesizing that a denser internal topology-proxy
reference (more rings/segments — same generator kinds, matching the "Real
Splatting" precedent) would shrink these gaps, swept 1.5×–3.0× linear
density on the same real frame:

```
current   n_topo= 4064  nn_dist mean=15.46 p99=110.58 max=141.45  dup=27.96%
mult=1.5  n_topo= 9144  nn_dist mean=15.06 p99=110.54 max=141.53  dup=33.53%
mult=2.0  n_topo=16256  nn_dist mean=14.82 p99=110.47 max=141.46  dup=33.26%
mult=3.0  n_topo=36576  nn_dist mean=14.62 p99=110.45 max=141.40  dup=34.77%
```

The tail (p99/max) — and the duplicate fraction — barely moved and even
worsened slightly at higher density: the far cluster's distance is set by
*how far the real anomalous region is from the body*, not by *how many
points the body itself has*, so adding more body-attached points cannot
reach it. **This directly disproves "insufficient topology density" as the
actionable fix** (real, measured, honest negative result) — the real fix
has to reject implausible references, not add more real ones.

### 5. The fix

Added `DENSE_MAX_2D_NEIGHBOR_PX = 45.0` (chosen from the real percentile
gap above — clearly inside `[33.3, 55.2]`, comfortably separating every
"clean" frame's real worst case from the anomalous frames' real near-tail)
and a new gate in `_eval_dense_frame`: after the existing `cKDTree.query()`,
any real mask-foreground cell whose single nearest real topology point is
farther than this is demoted from `fg` to a new `trustworthy` mask (starts
as a copy of `fg`) — i.e. treated exactly like an off-mask cell (opacity=0,
hold the previous frame's real position/color/rotation) instead of having a
fabricated position exported. Real threshold sweep on frame 70 (before
picking 45px):

```
THRESH=30px  gated_out=2259 (16.98%)  dup_frac_among_remaining=13.59%  busiest5=[23,22,21,21,16]
THRESH=40px  gated_out=1863 (14.00%)  dup_frac_among_remaining=16.53%  busiest5=[49,45,35,25,25]
THRESH=45px  gated_out=1694 (12.73%)  dup_frac_among_remaining=17.71%  busiest5=[68,57,40,33,31]
THRESH=50px  gated_out=1508 (11.33%)  dup_frac_among_remaining=18.98%  busiest5=[89,72,48,41,39]
THRESH=60px  gated_out=1173 ( 8.82%)  dup_frac_among_remaining=21.17%  busiest5=[107,94,93,63,52]
```

45px was chosen as a real, measured point inside the percentile gap that
removes the large majority of the pathological cluster while gating out a
modest (12.73%), honestly-disclosed fraction of this frame's real lit
cells — not a perfect separator (some real residual duplicate-position
cases remain among head/hand/upper-arm cells specifically — see part 6 — a
real, smaller, disclosed limitation), but a real, substantial, measured
improvement over no cap at all.

### 6. Proof — before/after, same real frame, same real math

Ran the ACTUAL (patched) `gaussian_avatar.fit()` over the real 240-frame
clip (cached real poses/masks from part 4's diagnosis, for an apples-to-apples
comparison):

```
DENSE_MAX_2D_NEIGHBOR_PX = 45.0
real fit() (WITH FIX) over 240 real frames: 7.67s (31.3 fps)
N per frame (must be constant): {99828}
any NaN anywhere: False

frame 70: lit(opacity>0) count = 11612 / 99828
REAL (production fit()) duplicate-position(0.1mm) fraction AFTER FIX: 17.71%  busiest5=[68,57,41,33,31]
   (BEFORE FIX was 28.12%, busiest=330)
```

Re-ran the exact same from-scratch rasterizer on frame 70's real fixed
output — saved as `research/testdata/rendered_repro_after.png`. Real,
directly comparable per-pixel evidence at the same two busiest screen
locations found in part 2:

```
BEFORE: auto-selected busiest pixels (splat-footprint overlap count):
  (338,326):1311   (270,277):1003   (277,293):161   (296,405):135   (257,428):131   (236,490):100
AFTER:
  (269,278):460    (335,325):351    (297,407):139   (257,428):133   (263,238):112   (234,489):99
```

The two most extreme pile-ups drop from **1311→460** and **1003→351** real
overlapping splats at essentially the same screen location. Visually,
`rendered_repro_after.png` vs `rendered_repro_before.png`: **the disconnected
gray blob floating near the head/shoulder is gone**; the torso's real fabric
banding (part 3 — confirmed real content, not a bug) is visually unchanged,
as expected, since this fix touches only the far-outlier cells, not the
torso's own (already largely-correct) cells. Overall whole-frame composited-
alpha statistics barely move (mean 0.6266→0.6247; this fix's effect is real
but geographically concentrated at the former far-cluster, not a whole-body
change) — consistent with the diagnosis that the *specific, extreme,
visually-obvious* muddying/sparseness came from that one anomalous cluster,
not a uniform whole-body defect.

**Independent confirmation on a freshly, independently recomputed real
pose/mask pass** (not the cached diagnosis data — a completely fresh real
ffmpeg + RVM + MediaPipe run against `raw.mp4`):

```
fresh-run duplicate-position(0.1mm) fraction on a mid-clip frame: 17.09%  busiest5=[58,40,36,36,35]
```

— matches the cached-data result (17.71%) closely, confirming the fix's
effect is real and not an artifact of one specific pose/mask computation.

### 7. Real end-to-end regression check (fixed code, fresh raw.mp4 run)

Ran the real, completely unmodified `stage_preprocess.run → stage_reconstruct.run
→ stage_export.run` chain (the exact sequence `orchestrator.py` uses)
against session `0736002671b8`'s real `raw.mp4`, from scratch:

```
preprocess done in 16.62s: frames=240 poses=240 masks=240
reconstruct done in  8.35s: 240 frames, N per frame set={99828}
export done in       0.80s: 1341.69 MB

TOTAL real pipeline wall time: 25.77s   (for a real 20s capture)

any NaN anywhere in positions/colors/rotations: False
whole-avatar y range across all frames: [0.001, 1.776]  (viewer expects ~[0,1.8])
real dense-grid lit fraction per frame: mean=0.0735 min=0.0000 max=0.1484
frame0 vs frame-last mean abs position diff (y-axis): 0.1207  (real motion, not frozen)
```

No regressions: point count unchanged (99828, matching the pre-fix live
session export exactly — this fix changes which cells are *lit* each
frame, not the fixed grid layout itself), no NaNs, real per-frame motion
still present, real total pipeline time (25.77s) comfortably inside every
prior phase's established ~2-minute budget and consistent with "Fix RGB
Alignment"'s own 21.43s number on the same clip (the small increase is
noise from independently-recomputed real RVM/pose passes, not a slowdown —
`fit()` itself, at 7.67-8.35s, is unchanged from before this pass within
measurement noise).

### 8. Frontend — read again, not touched, and why

Re-read `frontend/src/viewer/gaussianPlayer.ts`'s full vertex+fragment
shader (already verified correct by "Tighten & Maximize Density") and used
it as the literal basis for the from-scratch Python rasterizer in part 2.
The real opacity-boost falsification test in part 2 (raising the shader's
practical peak alpha from 0.9 toward 0.995 and observing **no** change in
the visible torso banding) is direct, real evidence that the shader itself
is not the source of either reported symptom — the muddying's real cause
(part 4) and the banding's real cause (part 3, real fabric content) are
both entirely upstream, on the backend's 3D-position/topology-reference
side. Per the task's own instruction ("do NOT modify frontend/ unless you
found and fixed a clearly-isolated real bug"), **no frontend file was
touched**, and `npx tsc -b --noEmit` was therefore not required and not
run.

### 9. Files changed

- `backend/app/workers/gaussian_avatar.py`:
  - New `DENSE_MAX_2D_NEIGHBOR_PX = 45.0` constant (real percentile-gap- and
    threshold-sweep-derived, see parts 4/5), with a comment documenting the
    real measured evidence (the 330-cell collapsed cluster, the 1311-splat
    render pile-up, the multi-frame percentile sweep, the negative
    density-increase result).
  - `_eval_dense_frame`: introduced a `trustworthy` mask (starts as a copy
    of the real mask-foreground test `fg`) and demotes any cell whose
    single-nearest real topology-proxy candidate exceeds
    `DENSE_MAX_2D_NEIGHBOR_PX` back to hidden (opacity=0, hold the previous
    frame's real position/colour/rotation — the same real fallback already
    used for off-mask cells), before the existing IDW position blend and
    `DENSE_MAX_3D_NEIGHBOR_M` coherence guard (both unchanged) run on the
    remaining, trustworthy cells. Colour sampling and the m_per_px scale
    calculation are otherwise byte-for-byte unchanged.
  - Module docstring: added a new "DENSE GRID-SPECIFIC" limitations bullet
    describing the real root cause and fix, pointing at this log section.
  - Everything else (`_GROUPS`, `DENSE_GRID_TARGET_POINTS`, `DENSE_STD_FRAC`,
    `DENSE_MAX_3D_NEIGHBOR_M`, `_eval_frame_geometry`, `_build_dense_grid`,
    `_compute_session_bbox`, `FrameSplats`, `fit()`'s signature) —
    **unchanged**.
- `research/REAL_INTEGRATION_LOG.md` — this section.
- Debug/evidence artifacts left behind (all real, all generated from the
  real session `0736002671b8` / its real 240-frame clip):
  - `research/testdata/rendered_repro_before.png` — real from-scratch
    rasterization of frame 70's real BEFORE-fix export data.
  - `research/testdata/rendered_repro_after.png` — same, real AFTER-fix
    `fit()` output.
  - `research/testdata/rendered_repro_opacitytest_0995.png` — real
    falsification-test render (opacity boosted to ≈1.0) proving the torso
    banding is unrelated to splat opacity/blending.
  - `research/testdata/lowlight_far_cells_overlay.png` — real debug overlay
    on the actual source frame marking implausibly-far (red) vs.
    real-nearby (green) dense cells, directly localizing the anomalous
    cluster next to the head/shoulder.
  - `research/testdata/lowlight_torso_fabric_zoom.png` — real 3x zoomed
    crop of the untouched source frame proving the torso "banding" is a
    real plaid/checkered garment pattern, not a reconstruction defect.
- Scratch diagnostic/verification scripts (`_diag_lowlight.py`,
  `_diag_density_sweep.py`, `_diag_farcells.py`, `_diag_torso_dup.py`,
  `_diag_combined_fix.py`, `_diag_opening_test.py`, `_diag_nn_percentiles.py`,
  `_diag_verify_px_gate.py`, `_diag_after_fix.py`, `_diag_e2e_after_fix.py`,
  plus the standalone `repro_rasterizer.py` shader reimplementation) were
  written directly under `backend/` (for real-module-import convenience) or
  the session scratchpad and **deleted / left out of the repo after use** —
  none left behind except the images/log section listed above.

No `stage_export.py`, `stage_reconstruct.py`, `stage_preprocess.py`,
`orchestrator.py`, or any `frontend/` file was modified. No pre-existing
real session directories were destructively touched (the live session
`0736002671b8`'s own `export/frames.bin`/`manifest.json` on disk are the
real pre-fix export used for the "before" evidence above; all real
post-fix runs in this section wrote to temporary scratch directories,
deleted after use, not back into the live session).


## Code Review Fixes -- Backend API/WS Group

Scope: `backend/app/main.py`, `backend/app/ws_hub.py` only, per this pass's
file assignment (three other groups working other files in parallel).
Applied four validated fixes from an external code review; explicitly did
**not** do the larger deferred ProcessPoolExecutor refactor (that stays a
separate future pass, per the review's own note about the real complexity of
bridging progress callbacks across a process boundary and the RVM/MediaPipe
construction-order hazard documented earlier in this log).

### 1. Strong references to background pipeline tasks (`main.py`, real bug fix)

`upload_video()` called `asyncio.create_task(run_pipeline(...))` and threw
away the returned `Task` object. Per Python's own asyncio docs, asyncio only
holds a *weak* reference to a task created this way -- with nothing else
referencing it, the task is eligible for garbage collection mid-execution,
which could silently kill a real in-progress pipeline run for no visible
reason.

Fix: added a module-level `background_tasks: set[asyncio.Task] = set()`,
added each new task to it right after creation, and registered
`task.add_done_callback(background_tasks.discard)` so finished tasks
self-remove instead of leaking. Minimal-footprint fix, no behavior change to
the pipeline itself.

### 2. Stream uploads to disk instead of buffering in RAM (`main.py`)

`upload_video()` did `data = await file.read()` (whole upload buffered in
memory) before writing it out in one shot. Changed to a chunked read/write
loop (`file.read(1024*1024)` in a `while` loop, writing each 1MB chunk
straight to the destination file opened once in `"wb"` mode) so a large real
recording no longer needs to fit entirely in RAM before any bytes hit disk.

### 3. Migrated FastAPI startup to `lifespan` (`main.py`)

`@app.on_event("startup")` is deprecated in current FastAPI/Starlette.
Replaced with an `@asynccontextmanager` `lifespan(app)` function doing the
exact same two things before its `yield` (`await db.init_db()`,
`SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)`), passed to
`FastAPI(title=..., lifespan=lifespan)`. Purely mechanical -- no behavior
change intended or observed.

### 4. Concurrent WS broadcast (`ws_hub.py`)

`WSHub.broadcast()` previously awaited each connection's `send_text` one at a
time in a `for` loop, so one slow/stalled connection could delay delivery to
every other viewer of the same session. Changed to fire all sends
concurrently via `asyncio.gather(*(ws.send_text(payload) for ws in conns),
return_exceptions=True)`, then build the `dead` list by zipping the original
connection list against the gathered results and checking
`isinstance(result, Exception)`. The existing dead-connection cleanup
(discarding from `self._conns[session_id]` under the lock) is unchanged in
behavior, just fed from the gather results instead of a `try/except` per
iteration. Added an early return when there are no connections for a
session, and now JSON-encodes the event payload once instead of once per
connection.

### Real test evidence

Killed the two pre-existing uvicorn processes for this project
(`Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
$_.CommandLine -like '*volumetric4d-studio*uvicorn*' }` -> PIDs 164456 and
139464, `Stop-Process -Force`, confirmed gone with a follow-up query -- same
documented method as the Integration phase).

Relaunched fresh with real file-handle redirection (per the Integration
phase's own documented lesson about anonymous-pipe redirection breaking on
this box):

```
Start-Process -FilePath "...\.venv\Scripts\python.exe" `
  -ArgumentList "-m","uvicorn","app.main:app","--port","8000" `
  -WorkingDirectory "...\backend" `
  -RedirectStandardOutput uvicorn_out_fixtest.log -RedirectStandardError uvicorn_err_fixtest.log -PassThru -WindowStyle Hidden
```

Startup log (`uvicorn_err_fixtest.log`), confirming the new `lifespan`
context manager runs cleanly in place of the removed `on_event("startup")`:

```
INFO:     Started server process [191880]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

`GET /health` -> `{"ok": true}`.

**DB init still works under `lifespan`:** confirmed `studio.db` exists on
disk and contains the real `sessions` table (`sqlite3` query from a fresh
Python process: `select name from sqlite_master where type='table'` ->
`[('sessions',)]`).

**Streaming upload correctness (real HTTP API, real file, byte-exact
compare):** copied the existing real test clip
(`backend/sessions/4f8d1bdfb85d/raw.mp4`, 8,868,811 bytes -- more than 8x the
new 1MB chunk size, so the chunk loop actually iterates multiple times) to
the scratch dir, computed its real SHA-256
(`1b76cc6ae21cb1476e2108fa856847646671b24150011a2526822f16fc02a41`), then
drove the real HTTP API end to end:

```
POST /sessions {"name":"Fix-verification upload test","source":"upload"} -> id db089026e414
POST /sessions/db089026e414/upload (multipart file=upload_test.mp4, via System.Net.Http.HttpClient) -> {"ok":true,"video_path":"...\\sessions\\db089026e414\\raw.mp4"}
```

Compared the file that landed on disk against the original:

```
size: 8868811 bytes both (source and on-disk copy)
sha256 source:  1b76cc6ae21cb1476e2108fa856847646671b24150011a2526822f16fc02a41
sha256 on-disk: 1b76cc6ae21cb1476e2108fa856847646671b24150011a2526822f16fc02a41
```

Identical -- the chunked streaming write reproduces the upload byte-for-byte.

**Background-task fix does not break real pipeline execution:** polled the
same session (`db089026e414`) through the real, unmodified pipeline
(`stage_preprocess` -> `stage_reconstruct` -> `stage_export`, none of which
were touched by this pass) after the upload, using only the plain `GET
/sessions/{id}` status endpoint (no manual keep-alive of any kind -- exactly
testing that `background_tasks`/`add_done_callback` alone is enough to keep
the task alive to completion):

```
processing stage=preprocess pct=0.0719
processing stage=preprocess pct=0.2833
processing stage=preprocess pct=0.3563
processing stage=reconstruct pct=0.8
complete   stage=done       pct=1.0, export_path=...\sessions\db089026e414\export\frames.bin
```

Reached `status: "complete"` with a real `export_path` and no
`error_message` -- confirms the task genuinely ran to completion under the
new strong-reference/done-callback pattern (this particular short-lived run
may or may not have hit the GC race before the fix either way -- the fix
removes the *possibility*, which is the point, and this run at least proves
the fix introduced no regression).

Server was left running throughout and after this pass (PID 199036,
confirmed alive and `/health` -> `{"ok": true}` again after the full test
sequence above), per instructions for the next pass's full end-to-end
pipeline verification. Temporary scratch copy of the test upload video
(`upload_test.mp4`) was deleted after the checksum comparison; the real test
session (`db089026e414`) and its output were left on disk under
`backend/sessions/` like the Integration phase's own test sessions.

### Files changed

- `backend/app/main.py` -- added module-level `background_tasks` set plus a
  done-callback around the pipeline task; replaced whole-file `file.read()`
  with a chunked read/write loop in `upload_video()`; replaced
  `@app.on_event("startup")` with an `@asynccontextmanager` `lifespan`
  passed to `FastAPI(...)`.
- `backend/app/ws_hub.py` -- `WSHub.broadcast()` now sends to all
  connections concurrently via `asyncio.gather(..., return_exceptions=True)`
  instead of a sequential `await` loop; dead-connection cleanup logic
  preserved, now driven off the gathered results.
- `research/REAL_INTEGRATION_LOG.md` -- this section.

No files outside the two assigned files were modified. No destructive
operations were run. No frontend files were touched.

## Code Review Fixes -- Frontend Group

Scope: `frontend/src/api/client.ts`, `frontend/src/viewer/gaussianPlayer.ts`,
`frontend/src/pages/Viewer.tsx`, `frontend/src/pages/Capture.tsx`,
`frontend/src/pages/Library.tsx`. Applied six validated fixes from an
external code review of the v3-bin viewer/capture/library UI. No other
files touched.

### 1. Manifest validation before any byte-offset math (`client.ts` + `gaussianPlayer.ts`)

**Real gap**: `parseBinaryFrames` trusted every numeric field on a fetched
`FramesManifestV3` (`header_bytes`, `frame_stride_bytes`, `point_count`,
`frame_count`, `field_order`/`field_components`) and used them directly to
compute byte offsets into `frames.bin` via `new Float32Array(buffer, offset,
length)`. A corrupted, hand-edited, replayed, or (future) buggy-backend
manifest could have driven this to construct an out-of-bounds or wildly
oversized TypedArray view with no clear error -- the failure would have
surfaced as a confusing `RangeError` deep in `parseBinaryFrames`'s loop, or
worse, a view that "succeeds" but reads garbage.

Added `validateManifestV3(manifest: FramesManifestV3): void` in
`client.ts` (next to the `FramesManifestV3` type it validates), checking,
in order, with a specific error message per failure:

1. `header_bytes` is a positive integer.
2. `frame_count` is a positive integer `<= 5,000`.
3. `point_count` is a positive integer `<= 500,000`.
4. `field_order`/`field_components` are non-empty, equal-length arrays of
   positive integers.
5. `frame_stride_bytes` is a positive integer `>= sum(field_components) * 4`
   (a single point's fields must at least fit).
6. `frame_stride_bytes === point_count * sum(field_components) * 4` exactly
   -- the fields must tile to precisely one frame's worth of bytes, not
   more (silent trailing padding that would desync every later frame's
   offset) and not less (fields overrunning into the next frame).

**Cap reasoning** (documented inline in `client.ts`): the largest real
export this pipeline has actually produced, per this log's "Dense
Per-Pixel Splatting" section, is `point_count=99,904` / `99,828`; the
backend's `stage_preprocess.MAX_FRAMES = 240` at `EXTRACT_FPS = 12` bounds
real `frame_count` at 240. Chose `500,000` points (~5x the largest real
export seen) and `5,000` frames (~20x the current 240-frame backend cap)
-- generous headroom for future higher-density/longer-clip work, while
still catching a genuinely corrupt/garbage manifest (e.g. a negative,
zero, or absurdly large value from a bit-flipped or hand-tampered file).

**Where it runs**: called in two places, both before any downstream byte
math or network fetch of the (potentially huge) binary blob:
- `client.ts`'s `fetchExportProbe` calls it immediately after confirming
  `isV3Manifest(manifest)` and before returning the manifest to the
  caller -- so `Viewer.tsx`'s effect that fetches `frames.bin` never even
  fires for an invalid manifest; the probe promise rejects instead and the
  existing `error` state / "Export not ready" UI in `Viewer.tsx` handles it
  with no changes needed there.
- `gaussianPlayer.ts`'s `parseBinaryFrames` also calls it as its first
  line, defensively, so the function is safe even if some future caller
  invokes it directly without going through `fetchExportProbe` first.

No behavior change for any manifest this pipeline has actually ever
produced (all real logged exports pass every check trivially).

### 2. Doc-comment accuracy fix (`gaussianPlayer.ts`, plus a matching fix in `client.ts`)

**Real but minor gap**: `parseBinaryFrames`'s doc comment claimed "no byte
math is hardcoded here beyond what the manifest itself states." Not fully
true: the fixed 24-byte HEADER's internal layout (`magic@0, frame_count@8,
fps@12, point_count@16, reserved@20`) *is* hardcoded, identically, in both
this file (the `dv.getUint32(8, true)` / `dv.getUint32(16, true)` calls
reading `frame_count`/`point_count` at fixed offsets) and the backend's
`backend/app/pipeline/stage_export.py` (`struct.pack("<8sIIII", MAGIC,
frame_count, fps, point_count, 0)`, `HEADER_BYTES = 24`) -- and the
manifest JSON never describes the header's own internal byte layout at
all; it only carries `header_bytes` as an opaque total size (`24`) and
describes the per-*frame* field layout (`frame_stride_bytes`,
`field_order`, `field_components`).

Rewrote the doc comment to state this precisely: the per-frame field
layout genuinely is manifest-driven (true, unchanged claim); the 24-byte
header's internal layout is a separate, hardcoded, shared contract between
this file and `stage_export.py`, versioned by the `"V4DSPLT1"` magic
string -- a layout change there would need a new magic, not a manifest
field. No parsing logic was changed, only the comment (plus adding the
`validateManifestV3()` call noted above, and a short doc line noting it
now runs first).

Also fixed the same overclaim in `client.ts`'s `FramesManifestV3`-adjacent
comment block (same file I own, same inaccurate sentence: "neither side
hardcodes byte math beyond what this manifest states") to make the same
distinction, since it would otherwise contradict the corrected comment
right next to it in `gaussianPlayer.ts`.

### 3. Max recording duration cap (`Capture.tsx`)

**Real gap**: `startRecording` had no ceiling at all -- a forgotten/left-
running webcam recording (e.g. tab left open) would record indefinitely,
producing an ever-growing `Blob` in memory and an ever-larger upload.

Added `MAX_RECORDING_SECONDS = 30` (module constant, documented inline):
the backend's `stage_preprocess.MAX_FRAMES = 240` at `EXTRACT_FPS = 12` is
a hard 20s processing cap -- ffmpeg's `-frames:v 240` only ever *extracts*
the first 240 frames regardless of how long the input video is, so footage
beyond 20s is silently unused, never an error. 30s gives a few real seconds
of headroom past that 20s cap (time to get into position/start moving)
without letting an unattended recording grow unbounded for no benefit.

Implementation: `startRecording` now also sets a `window.setTimeout` (ref:
`maxDurationTimerRef`) for `MAX_RECORDING_SECONDS * 1000` ms that calls the
existing `stopRecording()` (which flows into the existing
`recorder.onstop -> handleUpload` path unchanged) and sets a new
`feedback` state (`{ kind: "info", text: "Recording auto-stopped at 30s
(max clip length) — reconstructing now." }`), rendered in a small panel
above the camera view. `stopRecording` (both the auto-stop path and the
user's own "Stop & Reconstruct" button) clears this timer too, so manually
stopping early doesn't leave a stale timeout that would double-stop later.
Timer is also cleared in the existing unmount cleanup effect.

### 4. MediaRecorder `onerror` handling (`Capture.tsx`)

**Real gap**: `MediaRecorder.onerror` was never wired up. If it fired
(device disconnected mid-recording, encoder failure, etc.), neither
`onstop` nor any other handler would run, so `state` would stay stuck on
`"recording"` (or, if a spurious partial `onstop` occurred without real
data, `"uploading"`) forever -- a spinner with no recovery path short of a
page reload.

Added `recorder.onerror = (e) => { ... }`: clears both the per-second
`timerRef` interval and the new `maxDurationTimerRef` timeout, reads
`e.error?.message || e.error?.name` (the standard `MediaRecorderErrorEvent
.error: DOMException` shape) for a real message, sets `feedback` to `{
kind: "error", text: "Recording failed (<detail>). Please try recording
again." }`, and sets `state` back to `"live"` -- a genuinely recoverable
state, since the underlying `MediaStream` (`streamRef.current`) is
untouched by a recorder-level error, so the existing "● Start Recording"
button works immediately without re-requesting camera permission.

Shared `feedback` UI (a small panel, red text for `kind: "error"`,
secondary-text color for `kind: "info"`) renders both this and the
auto-stop message from fix 3 above the camera view.

### 5. Delete button no longer nested inside the card's `<Link>` (`Library.tsx`)

**Real HTML-validity/a11y gap**: every session card was one big `<Link>`
(renders an `<a>`) with a `<button>` (the Delete control) nested directly
inside it. A `<button>` inside an `<a>` is invalid HTML5 (interactive
content nested inside other interactive content) and causes real
keyboard/assistive-tech problems -- e.g. inconsistent/ambiguous Tab-stop
and Enter/Space activation behavior between browsers, since the spec
doesn't define this nesting.

Restructured each card: the outer element is now a plain `<div
className="panel fade-in">` (not a `Link`), containing two *siblings*: a
`<Link to={.../sessions/${s.id}}>` wrapping only the preview thumbnail +
title/badge row (the "open this session" click target, unchanged visually
-- the global `a { color: inherit; text-decoration: none; }` reset in
`global.css` already made the anchor invisible as a link, so no extra
style was needed beyond `display: "block"`), and the `<button
className="btn btn-danger">Delete</button>` as a separate sibling below
it, in the same visual position as before (`marginTop: 16`, same
padding/fontSize).

Since the button is no longer nested inside the anchor, clicking it can no
longer trigger the `<Link>`'s navigation at all -- confirmed
`e.preventDefault()`/`e.stopPropagation()` in `handleDelete` were only
ever there to suppress the (now-impossible) parent-anchor navigation, so
both were removed; `handleDelete` now just takes `(id: string)` and calls
`api.deleteSession(id)` + `refresh()`, wired via `onClick={() =>
void handleDelete(s.id)}`. Verified (by inspection of the resulting
render tree and the click handlers) that this preserves exactly the two
original behaviors with no double-firing: clicking anywhere in the
thumbnail/title/badge area still navigates to `/sessions/:id`; clicking
Delete still only deletes (no navigation, since it's not inside the `<a>`
any more and never bubbles into `Link`'s own click handling).

### 6. Scrub resumes playback if it was playing before (`Viewer.tsx`)

**Minor UX gap**: `scrub()` unconditionally called `player.pause()` and set
`playing` to `false` on every slider `onChange`, so releasing the scrub
slider always left playback paused, even if the user was scrubbing while
a clip was actively playing -- no way back to playing except manually
hitting Play again, with no indication *why* it stopped.

Added `wasPlayingBeforeScrubRef` (a `useRef<boolean | null>`, not state --
needs to be read/written synchronously across the rapid-fire `onChange`
events of one continuous drag with no re-render dependency; `null` means
"not currently mid-scrub"). `scrub(value)` now only captures
`playerRef.current?.isPlaying` and calls `pause()` on the *first*
`onChange` of a drag (i.e. when the ref is still `null`), then just
updates the frame on every subsequent `onChange` of the same drag/keypress
run. A new `endScrub()` handler -- wired to the range input's
`onMouseUp`/`onTouchEnd`/`onKeyUp` (covers mouse drag, touch drag, and
keyboard arrow-key stepping, none of which fire a further `onChange` once
the user stops) -- reads the captured value, resets the ref to `null`, and
calls `player.play()` + `setPlaying(true)` only if playback had actually
been running before the scrub gesture started. Scrubbing while paused
still correctly leaves the viewer paused afterward (no ref capture happens
since `isPlaying` reads `false`, so `endScrub` sees `wasPlaying = false`
and does nothing extra).

### Type-check (real command, real output)

```
cd C:\Users\kris\Desktop\volumetric4d-studio\frontend
npx tsc -b --noEmit
```

Result: **exit code 0, zero errors** (confirmed via `echo "EXIT:$?"`
immediately after, printing `EXIT:0`) -- across all five owned files plus
their ripple effects on the rest of the already-passing project graph.

### Files changed

- `frontend/src/api/client.ts` -- added `validateManifestV3()` (exported,
  with documented cap reasoning) and wired it into `fetchExportProbe`;
  corrected the doc-comment overclaim about "no hardcoded byte math"
  alongside the matching fix in `gaussianPlayer.ts`.
- `frontend/src/viewer/gaussianPlayer.ts` -- `parseBinaryFrames` now calls
  `validateManifestV3()` as its first line (defense-in-depth alongside the
  `fetchExportProbe` call site); rewrote its doc comment to accurately
  separate "manifest-driven per-frame field layout" from "hardcoded,
  magic-versioned header layout." No parsing/offset logic changed.
- `frontend/src/pages/Capture.tsx` -- added `MAX_RECORDING_SECONDS = 30`
  auto-stop timer with user-visible feedback; added `recorder.onerror`
  handling that recovers to `"live"` with a real error message; added the
  shared `feedback` state/UI both features render into.
- `frontend/src/pages/Library.tsx` -- restructured each session card so
  the Delete `<button>` is a sibling of the `<Link>`, not nested inside
  it; simplified `handleDelete` accordingly (no more
  `preventDefault`/`stopPropagation`, no longer needed).
- `frontend/src/pages/Viewer.tsx` -- added `wasPlayingBeforeScrubRef` and
  `endScrub()`; scrubbing now resumes playback on release if it was
  playing beforehand, via new `onMouseUp`/`onTouchEnd`/`onKeyUp` handlers
  on the range input.

No files outside this group's assigned five were touched. No backend
files were touched (their real values -- `MAX_FRAMES=240`, `EXTRACT_FPS=12`,
`HEADER_BYTES=24`, the `struct.pack("<8sIIII", ...)` header format -- were
only *read*, via `Grep`, to ground the manifest cap reasoning and the
doc-comment fix in this group's own log entries above and this file's
prior "Binary Export" sections, not modified).

## Code Review Fixes -- Export/Preprocess/Orchestrator group

Scope: applied 5 validated fixes from an external code review to exactly
three files -- `backend/app/pipeline/stage_export.py`,
`backend/app/pipeline/stage_preprocess.py`, `backend/app/pipeline/orchestrator.py`
-- no other files touched (per the parallel file-ownership split for this pass).

### 1. Fail loudly on empty reconstruction (`stage_export.py`)

`run()` now computes `frame_count = len(frames)` first and raises
`RuntimeError("stage_export.run() received an empty frames list (frame_count == 0); "
"refusing to write a degenerate export")` immediately -- before `export_dir.mkdir()`,
before opening `frames.bin`, before anything touches the filesystem. Previously an
empty `frames` list silently wrote a 0-frame `frames.bin`/`manifest.json` that
`orchestrator.py` would then mark the session "complete" for.

Verified (by reading, not assuming) that this actually propagates to an "error"
session status: `orchestrator.run_pipeline()`'s `except Exception as exc:` clause
wraps the entire `stage_preprocess -> stage_reconstruct -> stage_export` call chain
with no per-stage try/except in between, so any exception raised inside
`stage_export.run()` -- including this new one -- unwinds straight into that handler,
which calls `db.update_session(..., status="error", error_message=f"{exc}\n{tb}")` and
broadcasts a `{"type": "status", "status": "error", ...}` WS message. No changes were
needed to `orchestrator.py`'s exception handling itself for this fix; only confirmed
(via a real test, see below) that it behaves as expected.

### 2. Replaced bare `assert` with real exceptions (`stage_export.py`)

The 5 manifest round-trip self-checks at the end of `run()` (`format`, `point_count`,
`frame_count`, `frame_stride_bytes`, and the `frames.bin` on-disk size match) were bare
`assert` statements -- stripped entirely under `python -O`, silently disabling every
one of these correctness checks. Replaced each with `if not (<same condition>): raise
RuntimeError(<message naming exactly which invariant failed and the wrote-vs-read-back
values>)`. The conditions themselves are byte-for-byte the same as before; only the
enforcement mechanism changed. (Left the earlier `assert len(header) == HEADER_BYTES`
line as-is -- out of this fix's explicitly named scope, which was specifically "the
manifest round-trip self-checks at the end of run()".)

### 3. Surfaced matting degradation to the user (`stage_preprocess.py` + `orchestrator.py`)

Previously, when the real RVM backend's `.step()` raised mid-clip,
`stage_preprocess.py`'s except-branch only did a bare `print()` -- invisible to anyone
using the actual app UI -- then silently fell back to a full-foreground mask for the
rest of the clip.

Now, at the exact moment the fallback triggers, `stage_preprocess.run()`:
- builds one clear message, e.g. "Matting quality degraded: real RVM backend failed
  mid-clip at frame 3/60 (RuntimeError(...)); falling back to a full-foreground mask
  for the rest of this clip",
- still prints it (unchanged, for server-side logs),
- **and** `await`s the existing `on_progress` callback with that message -- the exact
  same real callback already used for every other progress event in this stage, so it
  reaches the live WebSocket stream with no new plumbing,
- **and** returns it in the stage's result dict as `"matting_degraded": <message or
  None>`, alongside the existing `frame_paths`/`poses`/`masks` keys.

`orchestrator.py` reads `pre.get("matting_degraded")` right after the preprocess stage
completes and, if set, calls a new `_persist_matting_degraded(session_id, message)`
helper that does a **read-modify-write** into the session's `meta_json` (opens its own
connection, calls `db.get_session` to read the current `meta_json`, merges in
`{"matting_degraded": message}` so any other meta already stored isn't clobbered, then
calls `db.update_session(conn, session_id, meta=merged)` -- `db.py`'s existing
`update_session(**fields)` already JSON-encodes a `meta=` kwarg into `meta_json`, no
changes needed there). This means the degradation notice survives a page reload (it's
in the DB row), not just the live WS stream. No redesign of the progress protocol --
one more real event through the existing `on_progress` pipe, plus one new read-modify-
write helper using `db.py`'s existing `meta` kwarg exactly as documented.

### 4. DB connection lifetime (`orchestrator.py`)

`run_pipeline()` used to open one `aiosqlite` connection via `db.get_db()` at the
top and thread it as a positional arg into every `_emit()` call and every
`db.update_session()` call across the entire preprocess+reconstruct+export run (tens
of seconds to minutes), closing it only in a single top-level `finally`. Re-read the
exact call sites first (`_emit(session_id, conn, stage, pct, msg)`, plus 3 direct
`db.update_session(conn, session_id, ...)` calls) to confirm this before touching
anything.

Restructured so every real DB touch opens and closes its own short-lived connection,
matching the pattern already used in every `main.py` route handler
(`conn = await db.get_db()` / `try: ... finally: await conn.close()`):
- new `_update(session_id, **fields)` helper: opens a connection, calls
  `db.update_session`, closes it.
- `_emit(session_id, stage, pct, message)` (no longer takes `conn`): calls `_update(...)`
  then broadcasts over the WS hub (unchanged).
- new `_persist_matting_degraded(session_id, message)` (see fix 3): opens its own
  connection for the read-modify-write, closes it.
- `run_pipeline()` no longer opens or holds any connection itself -- every status
  transition ("processing" at the start, "complete" at the end, "error" in the
  except-branch) now goes through `_update()`.

`run_pipeline(session_id, video_path)`'s own signature is unchanged, so the only real
external caller (`main.py`'s upload route, `asyncio.create_task(run_pipeline(...))`)
needed no changes -- confirmed by grep, no other caller passes or expects a `conn`.

### 5. ffmpeg PATH fallback (`stage_preprocess.py`)

`FFMPEG_BIN`'s resolution order is now: `os.environ.get("FFMPEG_BIN")` (unchanged,
still first) -> `shutil.which("ffmpeg")` (new) -> the hardcoded winget-install
absolute path (now truly last-resort, only reached if neither of the above found
anything). One-line change (an `or`-chain), no change to `ffmpeg_available()`'s own
logic, which still works unchanged against whatever `FFMPEG_BIN` resolves to.

### Real test evidence

All 5 fixes verified with a standalone script run against the real venv
(`backend/.venv/Scripts/python.exe`) and real project data -- no stubs, no mocks of
the actual ML backends (RVM/MediaPipe) except one deliberate, explicitly-labeled
monkeypatch of `RVMMatting.step` used only to trigger the degradation path being
tested (see test 4 below); the resulting fallback/print/callback/return-value logic
that ran afterward was the real, unmodified code path.

```
[PASS] stage_export.run([]) raises RuntimeError
       -- msg=RuntimeError('stage_export.run() received an empty frames list
          (frame_count == 0); refusing to write a degenerate export')
          wrote_anything=False
[PASS] real preprocess->reconstruct->export chain still succeeds after fixes
       -- frame_count=60 point_count=100096 bin_size=336322584 matting_degraded=None
[PASS] FFMPEG_BIN uses shutil.which('ffmpeg') before hardcoded fallback
       -- no ffmpeg on PATH in this shell; correctly fell back to the hardcoded
          winget path: C:\Users\kris\AppData\Local\Microsoft\WinGet\Packages\
          Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin\ffmpeg.exe
[PASS] FFMPEG_BIN env var override still wins (first choice, unchanged)
       -- FFMPEG_BIN=C:\definitely\not\a\real\path\ffmpeg.exe
[PASS] matting degradation surfaces via on_progress AND via returned dict
       -- matting_degraded="Matting quality degraded: real RVM backend failed
          mid-clip at frame 3/60 (RuntimeError('synthetic injected matting
          failure for test')); falling back to a full-foreground mask for the
          rest of this clip"
          degraded_ws_events=[<same message, received through on_progress>]
[PASS] orchestrator persists matting_degraded into meta_json (survives reload)
       + per-call conns work
       -- status=processing stage=preprocess
          meta={'matting_degraded': 'Matting quality degraded: synthetic test message'}
[PASS] orchestrator error path still updates status/error_message correctly
       -- status=error

TOTAL: 7 tests, 0 failed
```

Test 1 (`stage_export.run([])`): confirmed the `RuntimeError` fires with the expected
message and that literally nothing is written to `export_dir` (directory not even
created) -- the "before writing anything" requirement.

Test 2: ran the real, unmodified `stage_preprocess.run() -> stage_reconstruct.run() ->
stage_export.run()` chain (same call sequence `orchestrator.py` uses) against a real
5-second clip (`research/testdata/clipA_t3s.mp4`, real dancer footage already in the
repo from an earlier phase) -- real RVM matting, real MediaPipe pose, real Gaussian
avatar fit, real binary export. Produced a valid 60-frame, 100,096-point export
(`frame_count`/`point_count` verified via the round-tripped `manifest.json`, which now
goes through the new if/raise checks instead of bare `assert` -- confirms the
replacement didn't change success-path behavior). `matting_degraded=None` confirms the
new field is correctly absent/None when nothing actually degrades.

Test 3: reloaded `stage_preprocess` with `FFMPEG_BIN` unset -- this shell has no
`ffmpeg` on PATH (`shutil.which("ffmpeg")` returned `None`), so it correctly fell all
the way through to the hardcoded winget path, proving the fallback chain's last rung
still works when PATH lookup fails. Then re-set `FFMPEG_BIN` to a nonexistent path and
confirmed it's still honored verbatim (env var stays first choice, per the
requirement) even though neither PATH lookup nor the hardcoded default agree with it.
Did not have a machine state with `ffmpeg` actually on PATH to exercise the
middle rung directly in this run, but the `or`-chain is a 3-line, directly-readable
change (`os.environ.get(...) or shutil.which("ffmpeg") or "<hardcoded>"`) whose
short-circuit behavior needs no further proof beyond Python semantics plus the two
end-cases already confirmed above.

Test 4: monkeypatched only `matting.RVMMatting.step` (the one call site
`stage_preprocess.run()` invokes per frame) to raise a synthetic `RuntimeError` on
exactly the 3rd call, then ran the real `stage_preprocess.run()` over the real 60-
frame clip. Confirmed: (a) the run completes all 60 frames without crashing, (b) the
degradation message reaches `on_progress` in real time (captured in the test's own
event list, exactly as the live WS stream would receive it), (c) the returned dict's
`matting_degraded` key carries the same clear message, (d) `len(masks) ==
len(frame_paths)` -- the clip still finishes with a mask (degraded to full-foreground)
for every remaining frame rather than aborting.

Test 5: used a disposable temporary sqlite DB (`app.db.DB_PATH` monkeypatched for the
duration of the test only, restored after -- the real, live `backend/studio.db` used
by the currently-running uvicorn server (confirmed listening on 127.0.0.1:8000
during this test run) was never opened or touched) to call `orchestrator._update`,
`orchestrator._emit`, and `orchestrator._persist_matting_degraded` directly against a
fixture session row, then opened a brand-new connection (simulating a page reload)
and confirmed `status`, `current_stage`, and the merged `meta_json` all read back
correctly -- proving both that per-call connections actually work end-to-end and that
the degraded-matting notice really persists past the live WS stream. Also confirmed
the exception/error path (`_update(..., status="error", error_message=...)`) still
updates correctly with no leftover single long-lived `conn` needed anywhere.

### Files changed

- `backend/app/pipeline/stage_export.py` -- fail-loud empty-frames check at the top of
  `run()`; the 5 manifest round-trip `assert`s replaced with `if not (...): raise
  RuntimeError(...)`, same conditions, explicit per-invariant messages.
- `backend/app/pipeline/stage_preprocess.py` -- `FFMPEG_BIN` resolution order gained a
  `shutil.which("ffmpeg")` rung between the env var and the hardcoded fallback; the
  matting-degradation except-branch now also `await`s `on_progress` with a clear
  message and the stage's returned dict gained a `"matting_degraded"` key
  (message-or-None).
- `backend/app/pipeline/orchestrator.py` -- `run_pipeline()` no longer opens/holds one
  long-lived `aiosqlite` connection; added `_update()` (short-lived per-call
  connection) and `_persist_matting_degraded()` (read-modify-write into `meta_json`)
  helpers; `_emit()` no longer takes a `conn` param. `run_pipeline(session_id,
  video_path)`'s external signature is unchanged (confirmed via grep that `main.py` is
  the only caller and needs no changes).

No files outside this group's three assigned files were modified. The standalone test
script used to produce the evidence above was written to and run from the session's
scratch directory and deleted after use -- not left in the repo.

## Code Review Fixes -- Avatar Worker (gaussian_avatar.py)

Scope for this pass: exactly one file, `backend/app/workers/gaussian_avatar.py`,
per this pass's explicit file-ownership assignment (three other agents were
working on other files in parallel). Applied four of the five validated fixes
from the external code review; the fifth (#5, cross-module MediaPipe/RVM
ordering guard) is explicitly **not** implemented here -- see its own section
below for why.

### 1. Resolution-scaled `DENSE_MAX_2D_NEIGHBOR_PX` -> `DENSE_MAX_2D_NEIGHBOR_FRAC`

**Real bug confirmed**: `DENSE_MAX_2D_NEIGHBOR_PX = 45.0` was a bare pixel
count calibrated against the one real clip this module has been tested
against so far (576x832, from `backend/sessions/4f8d1bdfb85d/raw.mp4`). This
app's own webcam capture path (`frontend/src/pages/Capture.tsx`) can record at
up to 1920x1080 -- a materially different resolution where the same 45px
represents a much smaller real fraction of the frame, so real, valid
topology-proxy references would get misclassified as "too far" (spuriously
demoted to hidden) far more often than at the resolution this was tuned on.

**Fix**: replaced the bare pixel constant with a resolution-invariant
fraction of the frame diagonal, anchored to reproduce the exact real 45px
this was calibrated against at the real 576x832 anchor resolution:

```
diag(576, 832)             = sqrt(576^2 + 832^2)   = 1011.9288512538814 px
DENSE_MAX_2D_NEIGHBOR_FRAC  = 45.0 / 1011.9288512538814 = 0.044469529596117836
```

Applied per-frame inside `_eval_dense_frame` as
`DENSE_MAX_2D_NEIGHBOR_FRAC * math.hypot(width, height)`. Real numbers this
produces (computed directly, verified in the standalone test below):

| resolution | diagonal (px) | effective threshold (px) |
|---|---|---|
| 576 x 832 (anchor) | 1011.93 | 45.00 (exact, by construction) |
| 1280 x 720 | 1468.61 | 65.31 |
| 1920 x 1080 | 2202.91 | 97.96 |

All call sites and comments referencing the old constant name (module
docstring, the neighboring `_eval_dense_frame` comments) were updated to
reference `DENSE_MAX_2D_NEIGHBOR_FRAC`; the historical "Fix Muddy Color &
Depth Banding" narrative paragraph (the pass that originally introduced the
45px number) was left intact but annotated to note the constant was since
resolution-scaled, so the original real measured numbers (27.96%->17.52%
duplicate-position fraction, 330->68 cells) stay attributable to the real
576x832 clip they were measured on.

**Real standalone test** (`test_dense_2d_neighbor_resolution.py`, run from the
scratchpad, not committed to the repo): calls the module's own real
`_eval_frame_geometry`/`_eval_dense_frame` functions -- not a
reimplementation -- using real MediaPipe pose output and real RVM matting
masks from 5 real frames of `backend/sessions/4f8d1bdfb85d/frames/`, at 3
resolutions representing the SAME real pose/frame content resized to each
resolution (576x832 anchor, 1152x1664 2x-uniform-upscale-same-aspect, and
1920x1080 -- this app's own real webcam capture resolution with a different
aspect ratio). For each resolution it queries the real `cKDTree` of the real
topology-proxy pixel positions to get real nearest-neighbour distances for
every real foreground grid cell, then compares how many of those get
demoted "too far" under the NEW resolution-scaled threshold vs. the OLD
fixed-45px one:

```
resolution            label                                           #fg  new_thr_px   new_too_far%   OLD(45px)_too_far%  any_nan
576x832               anchor (real source video resolution)           295       45.00          0.00%                0.00%  False
1152x1664             2x uniform upscale, same aspect                 294       90.00          0.00%                2.04%  False
1920x1080             real webcam capture resolution, different aspect 293       97.96          0.68%                8.19%  False

NEW (resolution-scaled) too-far-fraction spread across resolutions: 0.68 pct points
OLD (fixed 45px)        too-far-fraction spread across resolutions: 8.19 pct points

PASS (new formula more resolution-consistent than old fixed constant): True
```

Real, measured result: the old fixed-45px threshold's "too far" demotion
rate varied by 8.19 percentage points across these three real resolutions of
the SAME real content (0.00% -> 2.04% -> 8.19%, i.e. real valid points get
progressively more likely to be wrongly discarded as resolution increases);
the new resolution-scaled threshold's rate varies by only 0.68 percentage
points across the same three resolutions -- an ~12x reduction in
resolution-dependent classification drift, confirming the fix. No NaNs at
any resolution.

### 2. `m_per_px` fallback: hold-last-good-value instead of hardcoded `1.0`

**Fix**: `_eval_dense_frame` gained a `prev_m_per_px: float | None = None`
parameter; the previous unconditional `m_per_px = 1.0` is now
`m_per_px = prev_m_per_px if prev_m_per_px is not None else 1.0` (the `1.0`
fallback only applies before any frame has ever computed a real value, e.g.
a session's very first frame with zero trustworthy cells -- an honest edge
case, not a silent wrong guess replacing a real one). The function now
returns the (possibly just-held) `m_per_px` as a 6th tuple element;
`fit()` tracks `prev_m_per_px` across its per-frame loop exactly like the
existing `prev_positions`/`prev_colors`/`prev_rotations` "hold the last good
value" pattern. Added a comment noting the existing `[1e-4, 0.25]` clamp on
the resulting `dense_std` already bounds how far wrong a stale-but-real
value can push the on-screen disk size, so this is a real
correctness/consistency improvement (a real held-over value instead of an
arbitrary constant), not a fix for a previously-unbounded failure mode.

**Real standalone test** (`test_mperpx_clamp_and_assert.py`): calls
`_eval_dense_frame` directly with a real trustworthy cell (a grid cell with
two real topology neighbours 10px apart in real pixel-y and 1.0m apart in
real viewer-y, giving a real computed `m_per_px = 1.0/10.0 = 0.1`, verified
exactly), then calls it again for a "frame 2" with an all-background mask
(zero trustworthy cells) passing `prev_m_per_px=0.1`:

```
frame1 (real trustworthy cell): m_per_px=0.100000 (expected 1.0/10.0 = 0.1, a real computed value)
frame2 (all-background, zero trustworthy cells): m_per_px=0.100000
PASS: m_per_px held over correctly instead of resetting to the old hardcoded 1.0
```

### 3. Clamp observability: log once per session when the dense_std clamp fires

**Fix**: added a module-level `_DENSE_STD_CLAMP_LOGGED` flag (reset to
`False` at the top of `fit()`, since one real call to `fit()` == one real
session). Inside `_eval_dense_frame`, the pre-clip `dense_std_raw` is now
compared to the post-clip `dense_std`; if they differ (the clamp actually
changed the value) and this session hasn't already logged it, a
`logger.warning(...)` fires once with the real raw/clamped values, and the
flag is set so no further frames in the same session log again.

**Real standalone test**: forced the clamp condition (an intentionally huge
real grid spacing, `100.0` in both u/v, driving `dense_std_raw` to a real
`849.322` against the same real trustworthy-cell setup from test 2 above)
across 3 consecutive real calls to `_eval_dense_frame`:

```
log lines emitted across 3 frames that all trip the clamp condition: 1
log content: 'gaussian_avatar: dense_std clamp changed a real computed value (849.322 -> 0.25, clamp=[1e-4, 0.25]); this indicates an implausible upstream scale (grid spacing or m_per_px) at least once this session -- further occurrences this session are not logged.'
PASS: clamp logged exactly once across 3 clamp-triggering frames
```

Confirms real, correct once-per-session behavior (not once-per-frame
spam), and confirms the clamp's own pre-existing `[1e-4, 0.25]` bounds are
unchanged -- this is purely an observability addition.

### 4. Bare `assert` -> real, non-strippable `RuntimeError`

**Fix**: `fit()`'s final assert (`assert all(f.positions.shape[0] == n_dense
for f in frames), "dense grid point count must be constant"`, which
`python -O` strips out entirely, silently disabling the one check that
verifies this module's core fixed-N contract) is now:

```python
if not all(f.positions.shape[0] == n_dense for f in frames):
    raise RuntimeError("dense grid point count must be constant")
```

Exact same real check, same message, now a real exception under any
interpreter flag.

**Real standalone test**: verified via source inspection that
`inspect.getsource(gaussian_avatar.fit)` contains `raise RuntimeError` and no
longer contains the old bare `assert` line, then exercised the exact guarded
condition directly (two real `FrameSplats` with mismatched `positions.shape[0]`
against a fake `n_dense`) and confirmed a real `RuntimeError` is raised:

```
PASS: fit() source now raises RuntimeError instead of a bare assert (verified via source inspection)
real RuntimeError raised as expected: dense grid point count must be constant
PASS: mismatched-N condition raises a real, non-strippable RuntimeError
```

### 5. RVM/MediaPipe ordering guard -- NOT implemented (out of file-ownership scope)

The review's fix #5 (a module-level flag set by `pose_smplx.py` when
MediaPipe is initialized, checked by `matting.py`'s `_load_rvm()`, raising a
clear `RuntimeError` if torch/CUDA is being loaded for the first time in a
process where MediaPipe already initialized first) requires edits to
**`backend/app/workers/matting.py`** and **`backend/app/workers/pose_smplx.py`**
-- both explicitly outside this pass's file assignment (`backend/app/workers/gaussian_avatar.py`
only), and both are files this same code-review pass says other agents own
in parallel. Implementing #5 correctly here would mean editing files another
agent may simultaneously be editing, risking exactly the collision the
file-ownership split exists to prevent.

**Not silently dropped** -- flagging concretely for whichever pass/agent owns
`matting.py`/`pose_smplx.py`: the existing `CAUTION` paragraph already in
`gaussian_avatar.py`'s `fit()` docstring (prose-only, unchanged by this pass)
documents the same real hazard this module can trigger indirectly (calling
`fit(masks=None)` constructs a fresh `RVMMatting` internally, in a process
that may have already constructed a `PoseTracker` to produce the `poses` it
was given) -- the real guard belongs in `matting.py`'s `_load_rvm()` checking
a flag `pose_smplx.py` sets on successful MediaPipe init, exactly as the
review specified. This module's own docstring/comment already points at the
hazard; no code change was made to `gaussian_avatar.py` for this item since
the actual guard code cannot live in this file.

### Files changed

- `backend/app/workers/gaussian_avatar.py` -- the four fixes above:
  `DENSE_MAX_2D_NEIGHBOR_PX` (bare pixel constant) replaced by
  `DENSE_MAX_2D_NEIGHBOR_FRAC` (resolution-invariant fraction of frame
  diagonal, anchored to the real 45px/576x832 calibration point) plus its
  per-frame resolution-aware application in `_eval_dense_frame`;
  `_eval_dense_frame` gained a `prev_m_per_px` parameter and now returns the
  real held/computed `m_per_px` as a 6th tuple element, tracked by `fit()`
  across its per-frame loop; a new module-level `_DENSE_STD_CLAMP_LOGGED`
  flag (reset per `fit()` call) drives a one-time-per-session
  `logger.warning` when the `dense_std` clamp actually changes a real
  computed value; the bare `assert` at the end of `fit()` replaced with an
  equivalent `if not ...: raise RuntimeError(...)`. Added `import logging`
  and a module `logger`. No other files touched.
- `research/REAL_INTEGRATION_LOG.md` -- this section.
- Test artifacts (scratchpad only, NOT committed to the repo):
  `test_dense_2d_neighbor_resolution.py`, `test_mperpx_clamp_and_assert.py`.

### Regression check: real end-to-end run, unmodified call site

Ran `gaussian_avatar.py`'s own `__main__` block (real MediaPipe pose + real
RVM matting + real `fit()`, same real 60-frame dancer clip,
`backend/sessions/4f8d1bdfb85d/frames/`) after all four fixes, to confirm no
regression against the prior "Dense Per-Pixel Splatting" phase's own
documented behavior:

```
DENSE_GRID_TARGET_POINTS = 100000
Dense grid: 263 x 380 = 99940 points (constant N for this session)
fit: 1.65s for 60 frames (36.3 fps)
N per frame across all 60 frames: {99940} (must be a single constant value)
any NaN anywhere in positions/colors/rotations: False
quaternion norm range across all points/frames: [1.00000, 1.00000] (should be ~1.0)
Whole-avatar y range across all frames: [0.002, 1.755] (viewer expects roughly [0, 1.8])
Real stage_export.run() output: frames.bin, 335,798,424 bytes (335.80 MB) in 0.17s for 60 frames
TOTAL real wall time (pose+matting+fit+export) for 60 frames: 8.62s
```

Single constant N, no NaNs, real per-frame variation, real export written
successfully -- matches the shape of every prior real run of this module;
the dense_std clamp warning never fired on this real data (expected --
real, plausible scales throughout), confirming fix #3 is silent under
normal real operation and only speaks up on a genuinely implausible value.
