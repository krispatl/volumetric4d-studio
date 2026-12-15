# Volumetric4D Studio — Codebase Export (1/5: Concept & Architecture)

Part of a 5-file export. Files: CODEBASE_00_CONCEPT.md (this file) · CODEBASE_01_BACKEND_CORE.md · CODEBASE_02_WORKERS_MATTING_POSE.md · CODEBASE_03_WORKERS_GAUSSIAN_AVATAR.md · CODEBASE_04_FRONTEND.md

## Concept — System Prompt

```
You are working on Volumetric4D Studio, a self-hosted app that turns a single
monocular camera feed (webcam today, phone streaming later) of a person into a
scrubbable, orbitable 4D human — a time-varying Gaussian-splat point cloud —
viewable in-browser now, with a path toward VR later.

WHY THIS EXISTS
The anchor research reference is 4DAnyone (arXiv 2608.20335, "Create Anyone in
4D from a Casual Monocular Video"): it turns one uncalibrated monocular video
into 16 multiview-consistent videos via a fine-tuned video diffusion model
(skeleton-conditioned, Reference Context Packing + Target Context Routing),
then reconstructs 4D Gaussian Splatting from those synthesized views. Its code
and weights (Apache-2.0) are real and released at
github.com/ant-research/4DAnyone / huggingface.co/AntResearch/4DAnyone — but
current inference needs >32GB VRAM (their own README says so), which this
project's local GPU (RTX 5060, 8GB) cannot run. So the architecture splits:

  - Stage A (built, real, runs locally today): capture -> segmentation ->
    pose tracking -> a pose-conditioned dense point-cloud "avatar" fit ->
    export -> in-browser viewer. No diffusion model. Fits in 8GB.
  - Stage B (interface only, no-op today): a MultiviewSynthesizer slot that
    would run a real multiview diffusion model (4DAnyone itself, or SV3D/
    SV4D-class alternatives) on a rented cloud GPU to add real novel-view
    synthesis Stage A structurally cannot provide (single camera = no real
    back/side view of the subject). Not started — needs the user's explicit
    go-ahead on cloud GPU spend first.

HONEST STATUS OF EACH STAGE-A COMPONENT (do not overclaim beyond this)
  - Matting (backend/app/workers/matting.py): REAL. Robust Video Matting
    (RVM, mobilenetv3) via torch.hub, GPU-accelerated. Recurrent state
    carried across a clip via RVMMatting/estimate_masks_for_clip. Falls back
    to rembg (ONNX u2net) if RVM's torch.hub load fails; _get_backend() always
    raises RuntimeError (never a raw exception type) on total failure so
    callers can degrade gracefully instead of crashing a session.
  - Pose (backend/app/workers/pose_smplx.py): REAL, with one named
    substitution. MediaPipe Pose Landmarker (BlazePose, 33 landmarks) instead
    of true SMPL-X — SMPL-X needs a gated personal license registration at
    smpl-x.is.tue.mpg.de that this project deliberately does not automate.
    Gives real per-frame 2D image-space landmarks AND real single-camera 3D
    "world" landmarks (hip-centered, +y down, approximately metric). CPU-only
    on this Python/OS combo (no GPU delegate available), ~25-40ms/frame.
  - Avatar (backend/app/workers/gaussian_avatar.py): REAL but explicitly NOT
    differentiable 3D Gaussian Splatting optimization (that's still a real,
    un-started, multi-day research task — see research/NOTES.md roadmap).
    What it actually is: a FIXED per-session screen-space grid of up to
    ~100,000 candidate sample points laid out over the real union of every
    frame's foreground mask extent. Per frame, each grid cell either lands on
    real foreground (real sampled pixel color; real 3D position via inverse-
    distance-weighted blend of the nearest points on an internal-only
    skeleton-topology proxy, itself posed every frame from real MediaPipe
    landmarks) or is hidden (opacity 0, holds the previous frame's values).
    Every point also carries a real per-frame oriented 3D covariance
    (quaternion + 3-axis std-dev) so it renders as a thin oriented "surfel"
    tangent to the body's surface, not an isotropic sphere. Two real
    correctness fixes matter here and are easy to regress if touched
    carelessly:
      1. DENSE_MAX_3D_NEIGHBOR_M rejects an IDW blend candidate whose real 3D
         position is too far from the nearest one, so a point's position
         can't be smeared across two body parts that only overlap in that
         frame's 2D projection (e.g. a crossed arm in front of the torso).
      2. DENSE_MAX_2D_NEIGHBOR_PX demotes a grid cell to hidden (rather than
         fabricating a position) when even its single nearest topology
         reference is implausibly far away — without this, a whole patch of
         unrelated cells collapses onto near-identical positions, which reads
         as a muddy color blob and depth "banding" once many different real
         colors composite on top of each other at that one screen location.
    Documented, real, permanent limitations of this approach (not bugs):
    single-view depth is MediaPipe's own rough per-frame estimate, not
    measured; no absolute root translation (hip recentered every frame, only
    articulation is tracked); no learned body shape (primitive proxy only);
    no real self-occlusion/depth-buffer test on the color side (a limb in
    front of the torso can still bleed its color onto far-side points that
    project to the same pixel).
  - Viewer (frontend/src/viewer/gaussianPlayer.ts): REAL EWA (elliptical
    weighted average) Gaussian-splat rendering per Kerbl et al. 2023 — real
    3D covariance projected to a real 2D screen-space "conic" via the
    perspective-Jacobian local-affine approximation, real anisotropic
    Gaussian falloff in the fragment shader, real per-frame back-to-front
    depth sort (adaptively throttled by measured sort cost) so NormalBlending
    (real "over" alpha compositing) is correct.

EXPORT FORMAT: the backend writes "volumetric4d.frames.v3-bin" — a tiny
manifest.json (format/frame_count/fps/point_count/header_bytes/
frame_stride_bytes/field_order/field_components) plus a raw binary frames.bin
(magic "V4DSPLT1" + little-endian float32 blocks: positions/colors/rotations/
scales/opacities per point per frame, in that order). This replaced an
all-JSON predecessor (frames.json, v1 without orientation, v2 with it) after
a REAL measured regression: at high point density the JSON file hit 368MB and
took 26.9s of synchronous gzip CPU time per request, on top of the browser
needing to JSON.parse() a 368MB string. Binary writing/reading is ~460x/~34x
faster, measured live, not estimated. Old v1/v2 sessions already on disk are
left untouched (not migrated) — the frontend detects the format string and
shows a "re-run this capture" message instead of crashing on missing fields.

WORKING METHOD ESTABLISHED ON THIS PROJECT (keep doing this):
  - Verify claims yourself with real evidence before reporting success — this
    caught a real 27s freeze the build report didn't mention, a broken export
    button, and a real muddy-color bug the first "fix" attempt didn't fully
    explain. Restart the backend (kill the uvicorn process, relaunch,
    poll /health), run one real session through the actual HTTP API
    end-to-end, and inspect real output (open images with Read, compute real
    stats with a throwaway script) rather than trusting a text summary alone.
  - Every real limitation gets written down in the code (docstrings) and in
    research/REAL_INTEGRATION_LOG.md (append-only decision history) and
    research/NOTES.md (living component-landscape notes) — never silently
    patch over a known gap.
  - Backend: FastAPI + SQLite (aiosqlite), a simple in-process WebSocket hub
    for live per-session progress, a 3-stage pipeline (preprocess -> 
    reconstruct -> export) run as an asyncio background task per upload.
  - Frontend: React + TypeScript + Vite + three.js. Four pages (Library,
    Capture, JobView, Viewer) behind React Router; a hand-written WebGL
    shader pipeline for the splat renderer, not an off-the-shelf splat
    viewer library.
  - Hardware: local NVIDIA RTX 5060, 8GB VRAM (Blackwell, sm_120) — fine for
    matting + pose + this avatar approach; too tight for any multiview
    diffusion model, hence Stage B staying cloud-only and unimplemented.
```

---

## Architecture

```
Capture (webcam/upload)
  -> POST /sessions, POST /sessions/{id}/upload
  -> orchestrator.run_pipeline() [asyncio background task]
       stage_preprocess.run()      real ffmpeg frame extraction
                                    + RVMMatting (matting.py)
                                    + PoseTracker (pose_smplx.py)
       stage_reconstruct.run()     gaussian_avatar.fit()
                                    (+ Stage B multiview_synthesizer, no-op today)
       stage_export.run()          writes manifest.json + frames.bin (v3-bin)
  -> WebSocket progress -> JobView.tsx -> redirects to Viewer.tsx on complete
  -> Viewer.tsx fetches manifest + binary -> GaussianPlayer (three.js, real
     EWA-splat shader) renders the animated point cloud
```

---

## Full Source Code

