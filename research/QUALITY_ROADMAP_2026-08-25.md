# Volumetric4D quality roadmap (2026-08-25)

## Executive finding

The current Stage A pipeline is a high-density textured 2.5D reconstruction:
screen-space cells receive color from one camera and approximate depth from a
MediaPipe-driven proxy. It is useful as a fast preview, but density alone cannot
recover occluded sides, back geometry, calibrated camera motion, or a stable
canonical surface. Raising the existing 100k-point grid further would mostly
increase hidden points, transfer size, and browser memory.

The best local quality path for the RTX 5060 8 GB is a separate **Quality** mode
built around a canonical articulated human and an actual differentiable Gaussian
optimizer. Keep the current path as **Preview** mode and as a robust fallback.

## Measured local baseline

Machine: NVIDIA RTX 5060, 8,151 MiB VRAM; PyTorch 2.11.0+cu128; compute capability
`sm_120`; 34 GB system RAM.

Post-audit 60-frame real dancer run:

- Pose: 2.01 s (MediaPipe CPU)
- RVM matting: 21.47 s in this concurrent-load run
- Dense reconstruction: 2.13 s
- Binary export: 0.18 s
- 100,096 points/frame; 13.5% mean active points
- 336.3 MB for 60 frames (about 1.35 GB for 240 frames)
- No NaNs; quaternion norm exactly 1.0

The same codebase's 240-frame measurement records only 7.35% mean active points.
That makes canonical/body-attached identities and streaming more valuable than
another density increase.

## Changes made in this audit

- Dense Gaussians are now genuinely anisotropic surfels: two tangent standard
  deviations and a normal standard deviation at `0.22 * tangent`. Previously all
  three scales were equal, so rotations had no geometric effect and the points
  rendered as spheres.
- Quaternion signs are kept in the same temporal hemisphere.
- The head basis is Gram-Schmidt orthogonalized before sphere/surfel generation.
- RVM alpha is preserved in per-splat opacity instead of flattening every retained
  pixel to a constant value.
- Empty/mismatched/non-finite inputs fail before reconstruction.
- The viewer no longer frustum-culls later frames using frame zero's stale bounds,
  and playback catches up after a slow render instead of permanently slowing down.
- Deterministic regression tests cover anisotropy, alpha, quaternion continuity,
  and malformed input.
- The official [SMPL-X](https://github.com/vchoutas/smplx) Python package and the
  user's separately licensed neutral 2020 model are now loaded through an asset
  gate that never downloads or redistributes model parameters.
- A confidence-weighted SMPL-X sequence fitter now estimates global orientation,
  21-joint body pose, shared shape, and body scale from the existing MediaPipe
  tracks. Canonical Gaussian seeds carry valid mesh normals, tangent/normal
  anisotropic scales, rotations, 20,908-face topology, and all 55 SMPL-X LBS
  weights.
- `tools/build_smplx_preview.py` runs the observation/fitting/export bridge on
  real frames. It is intentionally labeled a geometry preview because one input
  camera still cannot reveal hidden texture.
- A project-local NVIDIA CUDA 12.8 compiler and `gsplat_runtime.py` bootstrap
  target this RTX 5060 natively (`sm_120`) without replacing the system CUDA
  installation or display driver. The official gsplat Windows build guidance
  and current upstream flags are the basis for the compatibility adapter.
- Native gsplat forward/backward rendering now passes on this Blackwell GPU in
  packed, antialiased mode. The cached smoke test renders 128x128, computes
  gradients, and reports 1.14 MiB peak allocation in 0.33 s.
- `smplx_photometric.py` now fits a proper scaled-orthographic camera per frame
  and jointly optimizes canonical per-vertex RGB, opacity, and bounded scale
  through gsplat. The capture UI exposes this as the default **Quality** mode;
  the original screen-grid worker remains explicitly available as **Fast
  preview**. Quality jobs are serialized on the single GPU.

Three-frame real SMPL-X bridge measurement:

- 10,475 mesh-attached splats/frame; 20,908 mesh faces; 55 LBS weights/vertex
- All 3 MediaPipe frames detected
- Fitting data loss: 0.01380, 0.01338, 0.01271
- 9.71 s end-to-end including first model loads; 4.70 s fitting
- 336.6 MiB peak allocated CUDA memory
- 1.76 MB v3 binary export, versus roughly 16.8 MB for three 100k-point frames
- 89.8–91.4% active splats instead of the dense grid's mostly hidden points

The bridge's colors are source projections, not learned appearance: side/back
surfaces can reuse foreground pixels incorrectly. This result validates stable
3D geometry and storage efficiency; it is not presented as a finished 4DGS.

Twelve-frame real differentiable quality run (360 appearance iterations at a
384-pixel render bound):

- All 12 pose observations detected; 31,383 mesh-attached Gaussians/frame
  (10,475 SMPL-X vertices plus 20,908 triangle-center surface splats)
- Comparable mean RGB/DSSIM/alpha objective: `0.033017 -> 0.021548` (**34.74%**
  reduction); every individual frame improved
- 10.75 px mean visible-landmark camera reprojection RMSE
- 23.13 s end-to-end; 158.43 MiB peak allocated CUDA memory
- 21.09 MB v3 export for 12 frames; 98.66% active Gaussians

This is a real differentiable Gaussian appearance optimizer, but geometry is
still the fitted SMPL-X mesh and appearance is currently SH0-equivalent RGB.
Residual cloth/hair deformation, densification/pruning, higher-order SH, and a
held-out orbit benchmark remain the next quality gates.

## Recommended architecture

### Quality 1: better observations

1. Record camera intrinsics or calibrate them from the clip; store them in the
   session manifest.
2. Upgrade matting behind an optional provider interface. Evaluate
   [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) against RVM on hair,
   motion blur, and ambiguous backgrounds. Its model/license must be reviewed
   before any commercial use.
3. Add an offline pose provider using
   [GVHMR](https://github.com/zju3dv/GVHMR) for world-grounded SMPL motion.
   SMPL/SMPL-X assets require the user's own registration and acceptance; the app
   must never download or redistribute them automatically. Retain MediaPipe as the
   no-account preview fallback.

### Quality 2: extend the local Gaussian avatar optimizer

The SMPL-X/gsplat worker now establishes fitted canonical geometry, camera
estimation, and differentiable appearance. Extend it rather than expanding
`gaussian_avatar.py`:

1. Initialize 20k–40k canonical Gaussians on an SMPL/SMPL-X or licensed mesh.
2. Deform with LBS plus a small pose-conditioned residual field.
3. Optimize one 512–640 px frame at a time using fp16/bf16, SH degree 0 first,
   then SH degree 2; use RGB L1 + DSSIM, alpha, scale, deformation, and temporal
   regularizers.
4. Use packed/sparse-gradient rasterization from
   [gsplat](https://docs.gsplat.studio/) and bounded densification/pruning.
5. Sweep 20k/40k/60k/80k points while recording peak allocated and reserved VRAM;
   stop below roughly 7 GiB to leave display/driver headroom.
6. Early-stop on held-out input frames, not training loss alone.

Useful primary implementations to adapt, not blindly vendor:

- [GauHuman](https://github.com/skhu101/GauHuman): closest fast monocular
  articulated-Gaussian baseline; its original CUDA/PyTorch stack needs porting.
- [GART](https://github.com/JiahuiLei/GART): canonical articulated Gaussians and
  latent bones; official experiments use a larger-memory GPU, so 8 GB feasibility
  must be measured.
- [HAHA](https://github.com/david-svitov/HAHA): hybrid mesh plus Gaussians is an
  especially good design for an 8 GB point budget.
- [GoMAvatar](https://github.com/wenj/GoMAvatar): explicit mesh-attached Gaussian
  geometry and useful regularization ideas.

### Quality 3: optional cloud/large-GPU mode

[4DAnyone](https://github.com/ant-research/4DAnyone) is the most direct current
multiview-generation route for this product concept, but its official project still
lists low-memory inference below 32 GB and open-source 4DGS reconstruction as TODOs.
It is therefore not a truthful local RTX 5060 solution. Treat it as an opt-in remote
stage, then feed calibrated generated views into a validated dynamic reconstruction.

The existing `multiview_synthesizer` interface must not claim quality improvement
until `stage_reconstruct.py` actually consumes its views and camera parameters.

## Benchmark gate

Every quality change should run on fixed clips and report:

- masked PSNR, SSIM, LPIPS, alpha IoU/boundary error;
- temporal flow-warp error and pose/point acceleration outliers;
- active-point fraction, duplicate-position rate, scale anisotropy, NaNs;
- held-out 30/60/90-degree orbit inspection (the essential 3D test);
- peak VRAM/RSS, total processing time, export bytes, browser time-to-first-frame,
  and sustained viewer frame time.

Do not accept a change because the source-camera view looks sharper: a 2D cutout can
score well there while becoming worse from every novel angle.

For this Windows/Blackwell machine, verify the renderer with
`backend/tools/gsplat_smoke.py`. The project-local compiler setup follows
[NVIDIA's CUDA 12.8 Windows guidance](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-installation-guide-microsoft-windows/index.html)
and [gsplat's Windows instructions](https://github.com/nerfstudio-project/gsplat/blob/main/docs/INSTALL_WIN.md).

## Licensing gate

Before shipping or offering paid use, audit code, weights, body models, datasets,
and transitive rasterizers separately. Several strong research projects and model
weights are non-commercial or research-only even when neighboring code is permissive.
GART, HAHA, and GoMAvatar have comparatively permissive code licenses, but that does
not automatically clear their required models or data.
