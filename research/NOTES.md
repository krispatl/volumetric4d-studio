# Research notes — monocular → 4D human

Living document. Update as we swap stub stages for real models.

## The anchor paper

**4DAnyone** — "Create Anyone in 4D from a Casual Monocular Video," arXiv 2608.20335
(Jin, Xie, Zhang, Shen, Xu, Shen, Bao, Zhou, Xu). Full paper read 2026-08-23 (PDF supplied
by the user), superseding the earlier abstract-only summary below with real detail.

- Problem: video diffusion models lose consistency across the dozens of novel viewpoints
  needed for 4D Gaussian Splatting — the "bounded-attention-context problem."
- Method: a 3D skeleton (from GVHMR, a monocular HMR/SMPL-X estimator) is rendered as
  depth-buffered skeleton videos and used to condition a fine-tuned **Wan2.2-TI2V-5B**
  video diffusion DiT to generate 16 reconstruction-grade multiview-consistent videos from
  one uncalibrated monocular clip, which **FreeTimeGS** then lifts into a 4D Gaussian model.
  - **Reference Context Packing (RCP)** — multi-scale patchify compresses the growing set
    of previously-generated reference views into a fixed-length, mixed-resolution context
    (O(N)→O(1)), so appearance guidance doesn't blow up as references accrue.
  - **Target Context Routing (TCR)** — cyclically rotates which 4 target views are grouped
    together at high denoising noise (to propagate global structure across the whole view
    set under a fixed per-group attention budget), then fixes adjacent groups at low noise
    (to stabilize local detail) — a scheduled regrouping, not a static split.
  - Keypoint conditioning uses a compact 40-point subset of the 308-point Goliath skeleton
    (17 body + 6 foot + 10 palm-level hand points), z-buffer-rendered so front/back
    ambiguity is resolved without needing dense depth or camera parameters.
- Training: 3-stage curriculum on Wan2.2-TI2V-5B, ~3.5 GPU-days total on **128 H20-3E
  GPUs**. Training data: DNA-Rendering + SynCamVideo (public multi-view sets) + their
  in-house-game-engine **MVGameHuman** (38k videos, NOT public) + monocular Pexels/TedTalk
  clips for in-the-wild generalization.
- Inference cost (their own numbers): ~2 min (GVHMR + skeleton rendering) on an RTX 4090,
  ~7 min for 16-view generation on an **H20 GPU** (~96GB class; 10-step denoising instead
  of 20 nearly halves this with minimal quality loss), ~30 min FreeTimeGS training on an
  RTX 4090 — **≈40 min per capture end-to-end**, and the generation step specifically needs
  datacenter-class VRAM, not a consumer 8GB card.
- Documented failure modes (from their own paper): loose/flowing garments (skeleton doesn't
  track fabric motion → inconsistent across views) and HMR pose errors (e.g. en-pointe
  ballet misread as flat feet) propagate straight into every generated view.
- **Status as of 2026-08-23: code and weights are REAL and released** — Apache-2.0,
  `github.com/ant-research/4DAnyone` (real inference script + `fdanyone/` implementation,
  auto-downloading weights via `scripts/download_model.py`; the README's own todo list
  includes "low-memory inference (<32GB)", confirming current VRAM needs exceed that) and
  `huggingface.co/AntResearch/4DAnyone`. FreeTimeGS also has real (if community/unofficial)
  implementations on GitHub. This upgrades Stage B from "wait for a release" to "genuinely
  buildable via a rented cloud GPU" — tracked as the real `MultiviewSynthesizer`
  implementation (see `backend/app/pipeline/multiview_synthesizer.py`), pending a decision
  on cloud provider/budget.
- Ethics note from the paper (worth carrying into this project's own docs): the authors
  flag deepfake/identity/copyright misuse risk and ask that generated results be disclosed
  as synthetic and made only with the depicted subject's consent.

## Why the pipeline is split into Stage A / Stage B

This machine's GPU is an **RTX 5060, 8GB VRAM**. Multiview/4D diffusion models
(SVD/SV3D/SV4D-class, and presumably 4DAnyone) are typically 12–24GB-class workloads.
Rather than block the whole project on that budget, or on 4DAnyone's unreleased code,
the pipeline is split:

- **Stage A (local, today):** matting → SMPL-X pose tracking → pose-conditioned dynamic
  Gaussian avatar fit, from the single monocular view. No diffusion. Fits in 8GB because
  the scene is human-only and small.
- **Stage B (pluggable, optional):** a multiview synthesizer can hand Stage A extra
  synthesized views before reconstruction, improving completeness/quality. Needs more
  VRAM than this box has spare, so it's designed to run on rented cloud GPU when enabled.

## Component landscape (for Stage A upgrades)

- **Video matting**: Robust Video Matting (RVM) — small, real-time, temporal recurrent
  state gives stable mattes frame-to-frame. Good fit for 8GB. SAM2-video is an alternative
  with better mask quality but heavier per-frame cost.
  **Status: implemented and real** (see `research/REAL_INTEGRATION_LOG.md`,
  "Environment & Matting" + "Integration & Test") — RVM mobilenetv3 via `torch.hub`,
  GPU-accelerated, real per-frame recurrent state carried across a whole clip.
- **Monocular human pose/shape (SMPL-X)**: 4D-Humans / HMR2.0-style transformer
  regressors give root-relative body pose + shape from a single crop per frame; add a
  hand/face regressor pass only if hand articulation matters for the target use case.
  **Status: substituted, not implemented as originally scoped.** True SMPL-X needs a
  gated personal-account license (smpl-x.is.tue.mpg.de), which this project deliberately
  does not automate. Using **MediaPipe Pose Landmarker** instead (real, ungated,
  real single-camera 3D "world" landmarks, 33-point BlazePose skeleton, not a
  parametric mesh) — see the "Pose Estimation" log section. If a real SMPL-X fit is
  ever wanted, a human will need to register for and download the model weights
  manually; the pipeline would then need a regressor (e.g. 4D-Humans) that consumes
  those weights, which is a materially bigger swap than the current pose module.
- **Pose-conditioned dynamic Gaussian avatars**: Animatable-Gaussians / GaussianAvatar-
  style methods — canonical Gaussians in a rest pose + a skinning/deformation field driven
  by SMPL-X joints, optimized with photometric + silhouette (mask) losses per frame. This
  is the core "make it 4D" step and the most implementation-risk item on the roadmap:
  training stability and iteration budget both need tuning to fit 8GB and a "fast preview"
  UX. **Status: a real, non-learned stand-in exists today, not this — but it now emits
  real anisotropic covariances, not just isotropic radii.** The current
  `gaussian_avatar.py` is a fixed-topology capsule/quad/sphere point-cloud proxy
  (constant N=4,064 points, up from 724) driven by real per-frame pose + real
  per-frame pixel-sampled color (see "Avatar Builder" log section) — genuinely reactive
  to the input video, but not a fitted/optimized Gaussian model in the "learned from
  photometric loss" sense. As of the "Real Splatting" log sections (both backend and
  frontend), each point *does* now carry a real per-frame oriented 3D covariance: a
  unit quaternion + 3-axis std-dev derived from the same real local bases already used
  for position (bone tangent/perpendiculars, torso bilinear derivatives, sphere-cluster
  radial/tangent directions), shaped as a thin surfel (2 long tangent axes, 1 short
  normal axis) rather than a sphere — exported as `volumetric4d.frames.v2`
  (`rotations`/`scales` replacing v1's single isotropic `scale`) and rendered by a real
  EWA-splatting rasterizer in `frontend/src/viewer/gaussianPlayer.ts` (real covariance
  projection + real anisotropic falloff + real per-frame depth-sorted alpha blending).
  Still no learned body shape and no real occlusion handling (both unchanged
  limitations). Capture length also went from 60 frames (5s) to 240 frames (20s @
  12fps); a real 20s/N=4064 session takes ~40s end to end and exports a ~94MB
  `frames.json`. Swapping the *position/color* fit itself for an actual
  Animatable-Gaussians-style photometric optimizer is still the real, un-started next
  step — what changed here is that the wire format and renderer are no longer
  isotropic-only, so that future optimizer has a real anisotropic target to fit into.

## Component landscape (for Stage B / VR)

- **Multiview synthesis alternatives to 4DAnyone** (available today): SV3D, SV4D-class
  models. Heavier than this box's spare VRAM — plan for a cloud GPU call.
- **In-browser Gaussian splat rendering**: mature WebGL/WebGPU splat viewers exist
  (e.g. `gsplat.js`, antimatter15-style renderers) rendering real anisotropic-covariance
  3D Gaussians at interactive framerates. **Status: the isotropic-only stand-in is gone.**
  `frontend/src/viewer/gaussianPlayer.ts` now implements real EWA-splatting projection
  (Kerbl et al. 2023 local-affine covariance projection + analytic conic falloff) of the
  real per-point covariance `volumetric4d.frames.v2` now exports, with a real per-frame
  back-to-front depth sort for correct alpha "over" compositing. Measured (synthetic v2
  data, this sandbox's GPU/driver, `gl.finish()`-synchronized): ~1,430–1,510 fps at
  N=4,000 and ~526–528 fps at N=10,000, both leaving the adaptive depth-sort throttle at
  its cheapest setting — i.e. comfortably compute-bound nowhere near either target scale.
  Not yet swapped for a dedicated splat library (`gsplat.js` etc.) — this is a from-scratch
  shader implementation, not that library — but the "isotropic stand-in" gap this bullet
  used to describe is closed.
- **VR delivery**: WebXR for in-browser headset preview is the lowest-friction path;
  Quest-native delivery would mean packaging the splat sequence for a native/Unity
  OpenXR app instead of a browser tab.

## Open questions to revisit

- Does 4DAnyone (or SV4D) release code/weights? Re-check before investing further in
  Stage B.
- What iteration budget / resolution keeps the Stage A Gaussian fit interactive
  ("fast preview") vs a slower "high quality" pass, given 8GB VRAM?
- Phone streaming ingest: WebRTC ingest server design (once prioritized) — likely a
  small signaling endpoint + `aiortc` on the backend, paired with a QR-code pairing flow
  in the frontend.
