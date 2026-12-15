# Volumetric4D Studio · Development history

Turn a single monocular camera feed (webcam today, phone streaming later) into a
scrubbable, orbitable 4D human — a time-varying Gaussian-splat avatar — with a path
toward VR viewing. See [`.claude/plans/typed-gathering-sloth.md`](../../.claude/plans/typed-gathering-sloth.md)
for the full architecture plan and [`research/NOTES.md`](research/NOTES.md) for the
research this is built on (anchored on 4DAnyone, arXiv 2608.20335).

## Status

### October 22 2026: aimi + R5 paired Lab installed

The explicit-pair build uses `06c2188bc5cd` (aimi, 400K stored) in front and
`ba5cce38b579` (20261012_025913, R5, 1.2M stored) opposite. Both full models
are retained, each with 64K active capacity. Existing source-view quality
reports are hash-matched to those unchanged models; new real-GPU pair checks
cover opposed rendering, transparency, culling and playback controls.
The renderer itself, Classic Splat and Preview inputs are unchanged.

`backend/tools/deploy_aimi_r5.py` stages, tests, builds, verifies exactly two
embedded models, installs and collects bounded headset diagnostics. Artifacts
and the previous installed APK are retained at
`D:/Volumetric4D/experiments/aimi-r5-pair-20261022`. Version is 1.4.1 / code 10.
Consult its `delivery.json` for installation status and `smoke.json` for runtime
evidence. A successful build/install is not a worn stereo or 72 Hz validation.
The single-capture build and original Preview paths remain available.
Installed on Pico `device ID withheld`, with installed APK hash verified.
All 16 focused deployment/export tests and the actual two-piece GPU tests pass.
Android accepted launch and no fatal errors were captured, but the headset
was asleep: neither playback heartbeat was observed. Wear it and open Fidelity
Lab to check both performers; visual comfort and sustained 72 Hz remain pending.

### October 22 2026: aimi-only Fidelity Lab installed

Fidelity Lab **1.4.0 / version code 9** is installed on the currently connected
Pico `device ID withheld`. It contains exactly one capture: `aimi.mp4`, session
`06c2188bc5cd`, saved source range 2–10 seconds. The full 400,000-primitive master
is embedded byte-for-byte, with a separately verified 64K active capacity.
The 11 matched source-view comparisons pass both color-domain 1 dB gates;
worst measured loss was 0.014 dB. Unity compile/render checks and 11 focused
deployment/export tests passed. Installed APK SHA256 matches the verified APK.

This is a different headset from the earlier dual-piece installation. It had
no Volumetric4D app installed, so no previous capture or unrelated app needed
removal. The new APK was checked to contain exactly one native model, with no
opposite performer. Desktop originals, Classic Splat and original Preview
capture inputs remain unchanged. No change was made to the disconnected older
headset. The new Lab keeps floor-relative 6DoF, passthrough, and 72 Hz target.

Android accepted launch, but the headset reports **Asleep** and the Lab activity
is paused. Playback, stereo comfort and sustained 72 Hz remain unverified for
this capture; wake/wear the headset and open Volumetric4D Fidelity Lab to test.
The D: volume was disconnected, so this delivery and its rollback/build-input
backups are under `C:/Users/kris/Documents/Codex/2026-10-22/fidelity-aimi`.
`delivery.json`, `image-gate.json`, `smoke.json` and the APK retain the evidence.
The repeatable helper is `backend/tools/deploy_single_capture.py`; its scoped
single-capture override is Lab-only and does not change the Preview build path.

### October 20 2026: calibrated multi-camera Fidelity MV1

The `/multicam` workspace now connects measured calibration to a **separate
perspective multi-camera trainer**. Single-camera capture, the monocular trainer
and finisher, Classic Splat, Unity shaders and the installed original Preview
are not replaced. This is an experimental first calibrated multi-view path,
not a claim of tested real-rig quality or 360-degree accuracy.

Workflow:

1. Download the 7×5 ChArUco board from the calibration panel. Print it flat and
   measure a square; enter its actual width in millimetres (default 40 mm).
2. With 2–4 fixed cameras, record the board simultaneously for 10–20 seconds.
   Tilt/move it through the shared volume, holding poses briefly. Every camera
   must overlap the first camera. Keep lens, zoom, focus, stabilization and
   resolution fixed between calibration and performance.
3. Upload those recordings as a **board take**, mark the same clap/flash, save
   the shared range, and solve calibration. The solver requires varied poses
   and rejects weak lens/stereo fits. Every fifth usable view is withheld;
   reported checks include lens RMS and held-out cross-camera reprojection.
4. Create a **performance take** from simultaneous recordings, save alignment,
   choose the measured board take, and explicitly map each physical camera.
   Different image sizes, duplicate mappings and unmeasured JSON are rejected.
5. Select the same person's torso in every view, review synchronized motion,
   confirm the unchanged rig and start multi-camera Fidelity. The existing
   persistent queue owns GPU locking, cancel/retry and progress. Originals stay
   untouched; frozen inputs, per-view observations and checkpoints go to D:.

MV1 resamples every view onto a shared observation rate, undistorts premultiplied
RGB/alpha with calibrated lenses, triangulates body landmarks to check subject
consistency, and initializes a metric silhouette hull. A single native space-time
Gaussian model is optimized against **all** camera views with perspective
projection, native-resolution patches, edge/spill losses, adaptive refinement,
and per-camera update counters. Model budgets are 400K/800K/1.2M maximum stored
primitives, not a promise that densification reaches the cap. Memory pressure
reduces patch size before model capacity. Checkpoints retain optimizer, topology
and RNG state. The monocular repainting/finishing stage is deliberately not run.
The normal native `.4dgs` binary, viewer and Unity export remain compatible.
The viewer identifies MV1 separately, reports updates from every camera, and
shows camera-labelled matched held-out previews rather than monocular R5 actions.
Active-budget Unity bundles retain every stored primitive and identify the
calibrated silhouette guide; their numbered revision remains compatible with
the existing Unity manifest reader. No headset app was changed in this pass.

Verification: synthetic numerical and encoded-board calibration tests, HTTP
mapping/queue guards, same-subject triangulation and multi-view hull checks,
browser upload → alignment → calibration → measured-result display/application,
and actual CUDA multi-view fitting. Real front/side gradient updates improved
both synthetic views; completed checkpoint reload was byte-exact. 400K
perspective forward/backward/Adam passed for both cameras. An intentional
interruption recovered step 25 and continued optimization to 100; final
camera-labelled previews and the real report passed the viewer parser. Final
regression: **170 backend tests, 24 frontend tests, production build and lint
passed**. Vite retains its existing large-bundle advisory. Evidence is under
`D:/Volumetric4D/experiments/multiview-20261020-*`; the QA board take is explicitly
labelled synthetic; `gpu4/result.json` is the final CUDA check. Classic Splat's
source hash and the installed original Preview APK hash remain unchanged.
Physical cameras, matting of a real multi-camera performance,
long production training at all budgets and novel-angle quality still require
real synchronized footage. Manual sync is not hardware exposure sync; rolling
shutter, motion blur, changed camera settings and unseen concavities remain limits.

Implementation references: [OpenCV ChArUco calibration](https://docs.opencv.org/5.0/tutorials/objdetect/aruco_calibration/aruco_calibration.html)
and [gsplat calibrated perspective rasterization](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html).

### October 19 2026: multi-angle input workspace and Lab visibility candidate

`/multicam` is a separate capture/alignment workspace; single-camera capture,
existing sessions, Classic Splat and the installed original Preview are retained.
It accepts up to four immutable original camera videos per take (1 GB each),
stores media under `D:/Volumetric4D/multicam`, and keeps bookkeeping in Studio's
existing SQLite database on C:. `V4D_MULTICAM_ROOT` overrides media storage.
SQLite WAL bookkeeping should remain on a local filesystem, not the removable
media volume. Browser uploads stream directly to the media volume.

- Upload phone/camera recordings of the **same simultaneous performance**, or
  record 2–4 connected webcams with one software start command (20-second cap).
  Webcam exposure is **not** hardware synchronized; webcam audio is not recorded.
- Mark the same visible clap/flash separately in every source. Shared time maps
  to `source_seconds = shared_seconds + sync_mark_seconds`. Save a 0.5–20-second
  shared range and inspect corresponding frames with the shared seek control.
  Preview playback is not a frame-accurate synchronized display clock.
- Original bytes/SHA256, decoded dimensions and duration are retained. Streamed
  WebM without duration headers is measured with a bounded timestamp scan.
  Camera previews support HTTP byte ranges. New uploads invalidate old alignment.
- Optional calibration JSON uses `convention: opencv_world_to_camera_metres`
  and a `cameras` map keyed by the displayed camera IDs. Each entry contains
  `image_size: [width,height]`, `intrinsics` (3x3), `world_to_camera` (rigid 4x4),
  and `distortion` (0/4/5/8 coefficients). Import checks dimensions and matrix
  validity, **not** physical calibration accuracy or reprojection error.
- **Joint multi-camera reconstruction is not wired to the trainer yet.** The
  exported `volumetric4d.multicamera-input.v1` manifest explicitly records this.
  Extra videos are never silently ignored by a purported multi-view training run.
  Next: measured calibration, timestamp/rolling-shutter checks, per-view subject
  masks, and a shared perspective-camera training/evaluation path. A moving
  camera around a moving person is not simultaneous multi-view evidence.

The Lab-only performance candidate adds conservative temporal-bin bounds
and skips preparation only when a whole performer is outside **both** eye views.
Visible splat budgets/data/shaders are retained, playback time keeps advancing,
and exact per-eye sorting resumes on re-entry. The optimization is opt-in, not
enabled for the original single-piece Preview. Candidate evidence/build outputs:
`D:/Volumetric4D/experiments/r5-visibility-20261019`. Installation receipts and
actual worn timing, not source code or update FPS, determine release readiness.

Verification uses the existing Unity GPU suite plus 192 coarse-culling A/B
camera/time cases, full-master source-view gates, HTTP upload/alignment/range
tests and browser checks. Physical multi-webcam capture and a continuous worn
72 Hz run remain separate hardware checks. Test dependencies are in
`backend/requirements-test.txt`.

Delivery update, October 20: **Fidelity Lab 1.3.3 / version code 8 is installed**
on the connected Pico. Both frozen capture payloads are present byte-for-byte;
the installed original Preview and Classic Splat source hashes are unchanged.
The final backend suite passed 158 tests; frontend passed 23 tests, build and
lint. Sixteen matched source-view renders differ from 1.3.2 by at most one
8-bit channel code; both selected mobile profiles pass their source-view gates.
Browser QA exercised actual upload, alignment, range seeking and persistence
using explicitly labelled synthetic clips, not a physical multi-camera rig.
The bounded startup attempt was held by the headset OS while not available for
testing; it produced no running Lab process. **On-device startup/visibility,
physical multi-webcam recording, stereo comfort and sustained 72 Hz remain
unverified for this release.** Kris requested leaving it ready for later.
Rollback 1.3.2 remains at
`D:/Volumetric4D/experiments/r5-72hz-20261018/FidelityLab-R5-Dual.apk`.

### October 16 2026: 6DoF mixed-reality Pico preview

The standalone preview now uses PICO video seethrough, transparent-black eye
textures, premultiplied compositor blending, and a floor-relative `XROrigin`.
`HeadsetPlayback` reads center-eye position **and** rotation in Update and before
render; it intentionally replaces a Tracked Pose Driver. The capture is outside
the tracking rig, placed once 2 m in front of the first valid tracked pose.
Missing position/rotation or floor tracking hides/pauses the volume rather than
silently falling back to 3DoF. Focus/tracking recovery restores playback state.
Right **A** plays/pauses, **B** places the capture in front again, and stick X scrubs.

Requested capture: **20261012_025913.mp4**, session `7dd24cb0006e`, saved 5–17 s
segment (360 frames, 30 fps). This uses that existing Fidelity R2 reconstruction,
not the different R4 dancing clip. The full 400K model is immutable; the preview
uses its lossy 65,536-splat Quality export. `Assets/Capture/identity.json` records
the selection and `manifest.json` binds the binary to its SHA256 at build time.
No new reconstruction is claimed. Classic Splat's browser renderer is unchanged.

The shader now accumulates coverage with `One, OneMinusSrcAlpha`, separately
from RGB, avoiding squared alpha against passthrough. GPU tests verify transparent
empty pixels, alpha-over coverage, unchanged opaque RGB, actual selected capture
rendering, and pose/placement checks. This is session-local world placement, not
persistent spatial anchors; real furniture/people do not yet occlude the volume.
Mono-capture backsides and metric scale remain estimates. Visual stereo,
passthrough registration and walking around must still be checked while worn.
See [PICO's official building blocks](https://developer.picoxr.com/document/unity/pico-building-blocks/)
and the installed Integration 3.4.0 source for the seethrough setup.

Verification: Unity GPU/Android build passed, **105 backend + 20 frontend tests**
passed, Classic/source SHA256 unchanged. Preview **1.1.0 / versionCode 2** installed
successfully on the connected Pico 4 Ultra at 12:39 local time. Headset asleep;
not launched or forced awake. APK hash and exact source provenance are in
`unity/ValidationProject/Builds/mr-install-20261016.json`. Open **Volumetric4D Pico
Preview** while wearing the headset for the remaining physical checks.

### October 16 2026: Fidelity finishing revision 4

New Fidelity jobs now complete a separate 4,000-step all-observation finishing
phase after the existing checkpoint-selection stage. Revision-3 captures expose
**Quality diagnostics → Refine Fidelity + Pico**; this queues a **new** capture
using the same selected frames and retains the original model/video. The finishing
phase has its own matching-input optimizer/RNG checkpoints and uses Studio's
existing one-worker queue and cancellation/retry handling.

- Spatial scales are bounded to 85% of the pre-finish axes (with a numerical
  floor), stronger silhouette/halo terms target displaced sleeve/leg support,
  and extra steps are allocated to the hardest source observations. RGB remains
  bounded and view-independent; Classic Splat's renderer is unchanged.
- A same-clip audit found RVM was deleting visible arm/leg interiors before
  training. Fidelity now restores opacity only inside an eroded, >90%-confidence
  selected-instance core; newly restored opacity uses actual source RGB, not
  generative filling or a neighboring-frame mask. Other-person overlap is excluded,
  uncertain edges retain RVM, and old captures are never edited. This remains an
  estimated mask; translucent costumes or difficult occlusions need review.
- All valid source frames participate in this final production fit. The original
  `final_validation` remains the **pre-finishing** checkpoint-selection score;
  `fitted_observations` and the new preview images are explicitly **in-sample**.
  Better fitted scores must not be presented as better held-out generalization.
- Both Pico budgets receive spatial-coverage selection followed by 2,000 recovery
  steps against real source frames, retaining desktop motion/time parameters.
  ZIPs use the verified recovered asset, not a second round of pruning. Older
  captures keep their original pruning export behavior. Source hashes prevent
  accidentally packaging a stale recovery file.
- This remains native continuous-time conditional Gaussians in the existing v1
  binary. It is not a per-frame point cloud or a new spline representation.
  Single-camera depth, occlusions and intermediate-time poses remain estimated.

This pass follows the temporal-aliasing warning discussed by
[RetimeGS](https://arxiv.org/html/2603.13783v1), but does **not** implement its spline
architecture or claim its reported results. Spatial selection plus source recovery
is a local implementation, not a claim of a published pruning error guarantee.

Final same-clip capture: `f141f1fe3152` (**Fidelity R4 - repaired limbs and fitted
Pico**). The fitting-only ablation is `f25f97f74a54`; R3 original `6bcb0e51e485`
and all 96 original selected PNGs remain unchanged. The final derived run took
370 seconds for mask repair, 4,000 desktop steps and two 2,000-step mobile fits,
excluding queue/base reconstruction and final preview writing.

Both desktop models were re-rendered against **identical repaired target pixels**
at the same nine original checkpoint-selection timestamps. The R4 asset has now
fitted these timestamps: these numbers measure production source fit, **not
held-out generalization**. Alpha and cameras are still estimates.

| Same-target diagnostic | Previous R3 | Final R4 |
| --- | ---: | ---: |
| Silhouette IoU | 0.9185 | 0.9877 |
| Boundary F1, 2px | 0.8423 | 0.9912 |
| Stray alpha per foreground pixel | 0.01762 | 0.00606 |
| Masked PSNR | 25.46 dB | 33.47 dB |
| Matched foreground gradient error | 0.02654 | 0.01389 |
| Mean 95th-percentile projected radius | 14.67 px | 12.33 px |
| Difficult frame 14 silhouette IoU | 0.7926 | 0.9833 |

The final full 48-observation in-sample mean is 32.52 dB / 0.9879 IoU. The large
arm and leg holes are visibly reduced, including frame 13.5. **Faint fast-foot
trails and uncertain edges remain**, particularly around frame 18.5; no midpoint
or unseen-view ground truth exists. Opaque-core recovery can overestimate
translucent costumes and must be reviewed for those subjects. The source still
has only a 721px maximum subject crop; a 4K output cannot invent source detail.

The same final full model, targets and nine timestamps were used to measure
mobile selection/recovery. Lower spill from pruning alone mostly reflects holes,
so it is not counted as an improvement.

| Export | Pruning-only IoU / PSNR | Coverage + recovery IoU / PSNR |
| --- | ---: | ---: |
| Balanced, 32,768 splats | 0.7641 / 20.18 dB | 0.9669 / 28.03 dB |
| Quality, 65,536 splats | 0.8663 / 22.76 dB | 0.9755 / 29.25 dB |

Verification: **105 backend tests + 20 frontend tests**, lint and production
build pass. CPU checkpoint-contract testing reproduces optimizer/RNG recovery
after interruption; actual CUDA finishing completed through the app queue.
Classic is still pixel-identical to its reference after effects and 4K export.
Synthetic camera recording, subject selection, cancellation, permission recovery,
automatic stop and track cleanup pass; physical webcam testing is not claimed.
The final browser has no console errors; the actual downloaded PNG decodes as
3840×2160 RGBA. The downloaded Quality ZIP is byte-identical to the optimized
65,536-point asset and includes no video, optimizer checkpoint or licensed model.
Its SHA-256 is `6f08f0c236de3bcd462885907f7448c5f211535b9e4ccb7e092cf073743c3a8e`.
Balanced ZIP bytes/hash also match its recovered 32,768-point model. The command-
line exporter now uses ASCII status text so a legacy Windows cp1252 console does
not report failure after successfully writing a ZIP; a subprocess test covers it.

Unity's real GPU tests pass on that downloaded model (sort/padding, covariance
rendering, opaque occlusion, seek bounds and resource cleanup). The ARM64 Vulkan
APK built successfully and was installed on the approved Pico 4 Ultra, without
launching it. APK SHA-256:
`b6b04e2e76edb012d5c03482ea826e7537f6608c0cf1041b0366cbd72868d11d`.
Kris deferred on-headset stereo, controller, thermal and frame-rate tests until
later; no verified headset FPS is claimed. About 2.55 GiB remained on C: after
the build; free space before another long capture. Vite's existing large-bundle
warning remains.

Reproduce audits from `backend` using fresh output folders:

```powershell
.\.venv\Scripts\python.exe tools\audit_fidelity.py --session sessions\6bcb0e51e485 --model sessions\f141f1fe3152\export\scene.4dgs --targets sessions\f141f1fe3152\selected --output <new-audit-folder>
.\.venv\Scripts\python.exe tools\audit_mobile.py --session sessions\f141f1fe3152 --output <new-mobile-audit-folder>
```

The earlier revision-3 measurements below describe the unchanged baseline.

### October 16 2026: Fidelity motion/color revision 3 and Unity / PICO

Target: **PICO 4 Ultra standalone**, confirmed by Kris. The new native viewer has
a **Unity / Pico 4 Ultra export** disclosure with 32K Balanced / 64K Quality ZIPs.
Each ZIP includes a continuous-time model, reduction/hash manifest, portable Unity
package, and import instructions. The full-resolution capture is never modified.
See [Unity package instructions](unity/Packages/art.krisp.volumetric4d/README.md).

Fidelity revision 3 changes training, not Classic's shader or old model files:

- 100ms initialization windows with a larger initial allocation and short-window
  temporal splitting. Temporal support cannot collapse below 0.75 source frames;
  broad linear trails are capped. This still uses local linear Gaussian motion,
  not a claimed implementation of RetimeGS's spline architecture.
- Dense DIS image flow guides the **current** Gaussian trajectories, with
  forward/backward, foreground, in-bounds and photometric confidence checks.
  Only training-image pairs enter these terms; held-out frames remain excluded.
  A bounded eight-pair host cache avoids retaining hundreds of decoded 4K frames.
  Exact per-pair disk caches prevent repeated CPU flow estimation, including on
  checkpoint resume; a regression test verifies unchanged cached values.
- View-independent RGB replaces underconstrained SH1 appearance in this
  monocular preset. A weak, confidence-weighted source-color anchor discourages
  saturated compensation splats. SH slots remain zero in the unchanged v1 binary
  format; other native presets still use their existing SH1 path.
- Stronger boundary/halo supervision, with source and original Classic output
  preserved for comparison. **Echo intentionally trails**: compare quality in
  Classic Splat, not Echo. Flow is estimated, not ground-truth motion.

The isolated [Unity validation project](unity/ValidationProject) uses the locally
installed Unity 6000.3.9f1 and PICO Integration 3.4.0. Its SDK reference points to
the existing local SDK; it does not modify the older Palm Cosmos application.
The sample uses ARM64/IL2CPP, Vulkan, URP and multiview stereo. Its shader evaluates
covariance per eye; GPU depth sorting uses the center eye. The mobile point budget
is a lossy export and needs headset profiling; it is not a quality guarantee or a
claim of verified 72 Hz performance. The connected Pico accepted the preview APK;
the OS initially held launch behind its current screen, so wearing/opening the
app is still required before physical stereo and controller checks can pass.

```powershell
# From backend: choose a fresh output ZIP path.
.\.venv\Scripts\python.exe tools\export_unity.py --model sessions\<id>\export\scene.4dgs --profile pico-quality --output <capture.zip>
# From repo: place the ZIP's Capture/model.bytes into unity/ValidationProject/Assets/Capture/ first.
.\unity\Build-Pico.ps1 -Mode CompileCheck
.\unity\Build-Pico.ps1 -Mode RenderCheck
.\unity\Build-Pico.ps1 -Mode BuildAndroid
```

Same-clip revision-3 verification capture: `6bcb0e51e485`; baseline `22794bce44b2`.
The existing unrelated reconstruction was left running; this test uses the normal
FIFO GPU queue. The run completed 16,000 steps, resumed from step 1,600, selected
step 15,600 and exported 400,000 finite primitives. Reported resumed training time
was 763 seconds (not total wall time including the initial run/queue). All 96
selected foreground/matte PNGs match the baseline byte-for-byte. All 38 motion
pairs were checked; 92.7% of foreground pixels passed the confidence gates on
average. This confidence is not a measured optical-flow accuracy.

| Same-clip source-view diagnostic | Revision 2 | Revision 3 |
| --- | ---: | ---: |
| Mean silhouette IoU | 0.9296 | 0.9331 |
| Mean boundary F1 (2px) | 0.8578 | 0.8638 |
| Worst-frame silhouette IoU (frame 14) | 0.8204 | 0.8305 |
| Worst-frame stray alpha per foreground pixel | 0.06063 | 0.05386 |
| Mean stray alpha per foreground pixel | 0.02231 | 0.02338 |
| Masked PSNR | 26.49 dB | 26.44 dB |
| Source-matched foreground gradient error | 0.02748 | 0.02684 |
| Mean projected radius, 95th percentile | 12.89 px | 14.67 px |

**Mixed result, not a complete ghosting/tightness fix.** The worst-frame spill
decreased about 11% and matched gradient error about 2.3%, but mean spill and
projected radii increased. Fractional-time inspection shows reduced streaking in
some leg poses; the fast sleeve/leg failure around frame 13.5 remains visible.
The new model has zero view-dependent SH coefficients; highly saturated base-color
primitives (RGB range >0.5) fell from 3.42% to 0.53%. That is a model statistic,
not an 84% measured reduction in visible edge artifacts. Small floaters remain.
No independent midpoint or novel-view ground truth exists for this clip. The
source crop is still only 721px, regardless of the 3840×2160 PNG canvas.

Measured mobile reduction on the same nine diagnostic frames:

| Export | Points | Silhouette IoU | Masked PSNR | Boundary F1 |
| --- | ---: | ---: | ---: | ---: |
| Full desktop | 400,000 | 0.9331 | 26.44 dB | 0.8638 |
| Pico Quality | 65,536 | 0.8638 | 23.68 dB | 0.6908 |
| Pico Balanced | 32,768 | 0.8001 | 21.82 dB | 0.5000 |

The revision-3 preview used Quality. These losses were visible; mobile recovery
was not yet implemented (revision 4 above adds it). Lower spill in reduced models can simply mean missing limbs,
so it must not be called a quality improvement. Source models stay immutable.

Verification: 93 backend tests, 19 frontend tests, lint and production build pass.
Classic remains pixel-identical to its reference; Fine/Dust/Echo, exact reset,
record/review/permission/cancellation/autostop tests pass. Physical webcam testing
is not claimed. The new 400K model loads without browser console errors and its
actual PNG download decodes as 3840×2160 RGBA. The real Unity ZIP download validates
its model SHA-256 and contains no source video, checkpoint or licensed body model.
Unity GPU tests pass native parsing, padded sorting, covariance rasterization,
opaque occlusion, seek bounds, downloaded capture rendering and resource cleanup.
The Android build uses ARM64/IL2CPP/Vulkan; headset visual and performance checks
remain separate from desktop GPU validation. Vite retains its existing bundle-size
warning. Original model and Classic source hashes remain unchanged.

Final release APK: `unity/ValidationProject/Builds/Volumetric4DPico.apk`,
51,125,489 bytes, SHA-256
`1677f9276197eb4d57196c8701c20b4dfe389e50f271ae74e2b8c278cf5e0d44`.
Installed successfully on Kris's connected PICO after explicit approval, as the
separate package `art.krisp.volumetric4d.preview` / **Volumetric4D Pico Preview**.
It contains this revision's Quality model, not the earlier renderer-test capture.
The OS twice kept its current activity in front and no preview process started;
therefore on-device stereo, controls, frame rate and thermal behavior remain
**unverified**. Wear the headset and launch the app from its library. Right A
toggles play/pause; horizontal right thumbstick scrubs. Local `V4D_PLAYBACK` logs
report point count, errors, XR activity and update rate after it actually starts.
Do not interpret requested 72Hz or successful APK installation as a performance test.

Evidence is retained under
`C:\Users\kris\Documents\Codex\2026-08-25\i\fidelity-r3-after-20261016`,
`fidelity-r3-comparison-20261016`, and `fidelity-r3-mobile-20261016`.
The next quality gate is the remaining fast-motion occlusion case, not simply
increasing pixels or shrinking every Gaussian. Production all-observation
polishing (with explicitly in-sample diagnostics), nonlinear motion and mobile
distillation are candidate next steps, not implemented features.

### October 16 2026: Fidelity ghosting / tightness pass

Fidelity revision 2 fixes a measured camera-coordinate failure in the original
full-quality dancer result (`73acdfb29606`): independently fitted cameras jumped
by as much as **112 degrees between consecutive observations**. Interpolating
those cameras created fictitious viewpoints at held-out timestamps, while the
real capture camera was stationary. The worst frames (19/24) had silhouette IoU
0.462/0.317 and substantial opaque/black floaters, not just insufficient pixels.

- **Consistent capture coordinates:** bake each training fit's nuisance camera
  rotation, scale, and image translation into its vertices/joints before fitting
  the space-time Gaussians. Use one common orthographic camera. Unit tests verify
  original training projections are preserved, including a 112-degree jump and
  nonzero view translations. Held-out images/poses still do not enter this fit.
- **Halo suppression:** penalize opacity outside a softly dilated foreground
  envelope, normalized by subject area rather than a mostly empty background.
  This also penalizes black floaters that evade a black-background RGB loss.
- **Tighter spatial support:** softly penalize growth above 1.25 times the local
  seed scale; bound growth to 2 times the remapped seed scale. Adaptive split
  children inherit their smaller priors. Antialiasing is retained.
- **Honest diagnostics:** export up to six white-background comparisons, placing
  the worst silhouette matches first. Older reports retain their original three
  previews. No change to Classic's shader, sorting, binary format, or effects.

This assumes a stationary capture camera. It is a monocular coordinate choice,
not recovered metric depth or camera calibration. Moving cameras, hidden surfaces,
nonlinear motion, and severe source blur remain limitations. No generated detail,
video billboard, post-sharpening filter, or stored per-frame point cloud is added.
Old completed captures remain immutable. An interrupted pre-revision-2 checkpoint
is intentionally rejected by the settings fingerprint; create a new capture to
use the new training objective instead of mixing incompatible optimizer states.

Read-only checkpoint audit and pixel-aligned A/B tools (run when Studio is not
using the GPU):

```powershell
.\.venv\Scripts\python.exe tools\audit_fidelity.py --session sessions\<id> --output <new-audit-directory>
.\.venv\Scripts\python.exe tools\compare_fidelity.py --before <old-audit> --after <new-audit> --output <new-comparison-directory>
```

Audits render all source timestamps, difficult-frame contact sheets, and fractional
times. They measure mask spill, boundary F1, source-matched foreground gradients,
and projected splat radii; fractional renders have **no ground-truth score**.
Comparison refuses mismatched withheld indices, crop sizes, or target pixels.

Research cross-check: [RetimeGS (CVPR 2026)](https://arxiv.org/html/2603.13783v1)
distinguishes discrete-time fitting from continuous-time ghosting; its spline and
triple-rendering architecture is **not** implemented by this targeted pass.
[gsplat rasterization](https://docs.gsplat.studio/main/apis/rasterization.html)
documents the absolute gradients and antialiased covariance filtering retained
here. The fixes above address directly measured failures in this local codebase.

**Measured result:** new capture `22794bce44b2` completed all 16,000 steps in
883 seconds and selected step 15,600 / 326,328 Gaussians. All 48 foreground and
alpha targets are byte-identical to the earlier capture; the comparison uses
the same withheld timestamps and source crops.

| Source-view diagnostic | Previous | Revision 2 |
| --- | ---: | ---: |
| Mean silhouette IoU | 0.797 | 0.930 |
| Mean boundary F1 (2px) | 0.657 | 0.858 |
| Stray alpha per foreground pixel | 0.2433 | 0.0223 |
| Masked PSNR | 23.88 dB | 26.49 dB |
| Mean projected radius, 95th percentile | 15.00 px | 12.89 px |
| Source-matched foreground gradient error | 0.02857 | 0.02748 |

This is about 91% less stray alpha and 14% tighter projected radii, **not** a
91% improvement in reconstruction accuracy. Frames 19/24 improved from
0.462/0.317 to 0.937/0.929 IoU. These checkpoint-selection measurements use
estimated mattes/cameras, not independent novel-view ground truth. Frame 14
remains weak (0.820 IoU; boundary F1 slightly worse than before), and fractional
frame 13.5 still shows sleeve/leg trailing. Fast nonlinear motion is not solved.
The browser's perspective view also retains some colored edge speckles; the
source-camera metrics must not be read as validation of arbitrary orbit views.
The actual subject crop is at most 721px, so this run does not demonstrate 4K
source-detail recovery. Continuous-time comparisons have no reference images.

Verification: 82 backend tests, 17 frontend tests, lint and production build
passed. Browser regression confirmed Classic pixel-identical to its reference,
distinct Fine/Dust/Echo effects, and exact Classic restoration. Synthetic camera
record/stop/cancel/permission/autostop tests passed; no physical webcam test is
claimed. A 400k-Gaussian CUDA backward/optimizer smoke test exercised full 2K and
4K-density detail patches with finite gradients (1.08 GiB peak allocation).
The completed capture loaded in the browser without console errors; the actual
downloaded PNG was verified at 3840×2160, and its native export validated at
326,328 finite primitives. Original model and Classic renderer hashes are
unchanged. Reproducible audit evidence is retained in
`C:\Users\kris\Documents\Codex\2026-08-25\i\fidelity-quality-comparison-20261016`.

### October 14 2026: subject-selected Fidelity

**Fidelity** is the new quality-first offline preset. Classic Splat's shader,
sorting, and existing model files are unchanged. Fine, Dust, and Echo remain
display effects, usable with Fidelity and older native captures alike.

1. Record or choose a video and select the time range.
2. Click the performer's torso in the range's first frame (or use arrow keys and
   Enter). Changing the start time clears this selection. Fidelity requires it;
   other native modes accept it optionally. Legacy Body/Fast modes ignore it in
   the UI and reject it if supplied directly through their API.
3. Reconstruct. Up to four pose instances are detected and associated using
   image-space motion, silhouette overlap, and color, not face recognition.
   A fresh image detection retries uncertain video detections. Brief unresolved
   gaps provide **no supervision**; persistent or ambiguous loss stops the job.
   This is conservative association, not a guarantee against all identity errors.
4. Open **Selected-person matte** to inspect original / raw RVM / selected
   foreground comparisons. RVM supplies soft alpha and foreground-color recovery;
   an instance envelope removes other people. Hair, hands, occlusions, and
   similar-looking performers remain challenging. These are estimated mattes.

Fidelity streams decoded frames to losslessly stored 8-bit RGB foreground PNGs
and 16-bit alpha PNGs. HDR/10-bit color preservation is not implemented.
It preserves up to 30 observations/s (600 observations / 20 seconds),
with CFR resampling, not optical-flow-generated intermediate frames. Source
files remain untouched. The source limit is 4096×4096 pixels. Automatic RVM
backbone sizing enables its high-resolution guided refinement at larger inputs.

The trainer uses 16,000 steps, progressive full-target supervision
(768 → 1536 → 2048 maximum side), then interleaved 768px detail patches sampled
from **up to 4096px source crops without upscaling**. Patch principal points are
shifted without shrinking focal scale. Shorter temporal windows and an initial
35% primitive allocation reserve space for adaptive spatial/temporal refinement,
up to 400,000 primitives. Only sampled targets reside on the GPU. The model is
still native conditional space-time Gaussians with learned motion and SH1, not
a stored point cloud for each frame. No AI super-resolution is claimed.

Every 400 steps Fidelity atomically saves model/topology, Adam state, priors,
flow-track remapping, validation-best state, sampler RNG, and prepared cameras.
**Cancel → Retry** reuses verified observations and resumes the latest matching
checkpoint. Settings/input mismatch fails explicitly, preserving the old run.
Other presets retain restart-from-source behavior. Checkpoints are local-only,
loaded with `weights_only=True`, and not exposed by the export routes. Low disk
or inadequate currently free VRAM produces an actionable error; Studio never
closes another GPU application or deletes old captures to make room.

Budget at least 10 GB of working disk space for practical high-resolution runs;
the actual requirement depends on clip duration and PNG compression. A 2 GB
reserve is enforced. Start with 2–5 seconds when storage is tight. A larger output
canvas cannot recover missing source pixels: a performer occupying 700 pixels
of a frame is still a roughly 700-pixel source, even in a 4K video.

Verification tools (backend environment):

```powershell
.\.venv\Scripts\python.exe tools\verify_fidelity.py --source <video> --output <fresh-directory> --x 0.5 --y 0.4 --duration 2
.\.venv\Scripts\python.exe tools\fidelity_gpu_smoke.py
```

`verify_fidelity.py` supports `--preprocess-only`, explicit `--resume`, and an
`--iterations` override for short engineering tests. The UI always uses the full
preset. `--stop-after-checkpoint` deliberately interrupts a verification run;
omit that flag on resume. Both tools honor Studio's GPU lock. The capacity smoke
test uses synthetic primitives: it tests CUDA execution, **not reconstruction
quality**. The browser harness additionally checks the required subject picker.

Implementation boundaries: `workers/subject_tracking.py` owns association and
instance gating; `pipeline/fidelity_preprocess.py` owns disk-backed observations;
`workers/fidelity_training.py` owns patch sampling and checkpoint serialization;
`workers/spacetime_train.py` owns optimization. The existing renderer and
`tests/classicReference.ts` must remain unchanged for Classic compatibility.

Verification on October 14: **76 backend tests**, **16 frontend tests**, production
build and lint pass. Browser recording tests cover decodable MediaRecorder output,
required subject selection, keyboard reconfirmation, cancellation, denial, late
permission, auto-stop, and cleanup. A manual trim change cleared selection.
Classic was pixel-identical to the preserved reference; Fine/Dust/Echo and 4K
export passed. Renderer/reference SHA-256s and the pre-existing Adaptive Ultra
capture remained unchanged.

Real selected-person preprocessing passed on 48 dancer observations (576×832)
and 30 two-person observations (1920×1080), with no skipped observations. Visual
review of the latter confirmed removal of the unselected person and chair.
Full-preset session `73acdfb29606` completed 16,000 iterations with 6,400 detail
steps after a real browser Cancel → Retry resumed at step 1,600. The best
validation checkpoint was step 6,800 / 254,159 splats, not the last iteration.
Mean validation loss changed 0.1180 → 0.0723, silhouette IoU 0.600 → 0.797,
and boundary F1 0.210 → 0.657. These are checkpoint-selection metrics against
estimated masks, **not** independent novel-view quality measurements.

The difficult turn at validation frames 19/24 still has poor silhouette overlap
(0.462 / 0.317) and ghosting; diagnostics flag such weak frames explicitly rather
than showing only averages. The source's largest real subject crop was 721px;
this run does **not** demonstrate recovered 4K detail. The separate synthetic
400k-primitive CUDA capacity test passed forward/backward/Adam at 2048×2048 and
4K-density 768px patches, including DSSIM, at 1,058 MiB peak allocation / 1,170 MiB
reserved. Capacity on other footage depends on overlap and other GPU workloads.
The completed real capture survived an idle-backend restart.
Its native export round-tripped independently (254,159 finite rows / 28,465,840
bytes), and the browser's real PNG download was decoded as 3840×2160. Build
retains Vite's existing large-bundle warning; this is not a failed compilation.

Remaining limitations: estimated **scaled-orthographic** cameras, linear motion
inside overlapping temporal windows, monocular unseen surfaces, and no independent
novel-camera/3D ground truth. Validation chooses the checkpoint; it is not an
independent test set. Perspective-camera refinement, nonlinear motion, calibrated
multi-camera reconstruction, and interactive matte correction are not implemented
by this milestone. Physical camera operation still requires an operator check.

Primary implementation references:
[RVM inference and high-resolution ratios](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md),
[MediaPipe pose instance masks](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python),
[gsplat differentiable rasterization](https://docs.gsplat.studio/main/apis/rasterization.html).

### October 14 2026 capture and effects milestone

Record or upload one person's performance, review it, select a 0.5–20 second
range, then reconstruct. Recording requests 4K where supported, records no
audio, and stops at 20 seconds. Uploaded originals stay intact; only the selected
range is processed. Maximum upload size is 1 GB. Keep at least 2 GB free in
addition to the upload, preferably 10 GB or more for Ultra.

The native viewer offers **Classic Splat**, **Fine Splat**, **Dust**, and **Echo**.
Classic uses the original shader and sorting path. Fine tightens footprints;
Dust selects a stable particle subset; Echo evaluates two earlier times and
depth-sorts them with the current performance. These are display effects, not
new reconstruction algorithms. They affect the viewer and 4K PNG, never the
`.4dgs` data. Versioned look settings are saved per capture in browser storage.
Legacy v3 frame captures retain their original renderer and do not receive the
new native-only effects.

Jobs now use a durable SQLite queue and an isolated GPU worker. Only one Studio
worker runs at a time. Cancel stops the owned worker tree; retry reuses the
original video, range, and quality settings. Queued jobs survive a server restart;
interrupted jobs offer an explicit retry. The original presets restart preprocessing
and training; the subsequent Fidelity milestone above adds optimizer recovery.
Progress reconnects through polling.
Library removal is recoverable through **Trash → Restore**; it never deletes
source videos or model files.

#### Launch and test

From this folder in PowerShell, run `& '.\Launch Studio.ps1'`. The launcher
starts missing services in hidden windows, waits for health checks, and opens
the app. It reuses healthy Studio services and refuses to terminate another
app occupying its ports. Logs are in `backend/.runtime/`. Use `-NoBrowser`
for a health-check-only launch. No dependencies are installed by the launcher.

Backend: `.venv/Scripts/python.exe -m pytest -q` from `backend`.
Frontend: `npm run build`, `npm run lint`, and `node --test tests/*.test.mjs`
from `frontend`. If Windows has a locked pytest temp folder, supply
`--basetemp` with a new, empty test-only directory.

With the dev server running, open `http://127.0.0.1:5173/tests/browser.html`.
Its explicit buttons run a real WebGL pixel comparison against the preserved
Classic reference, effect/reset/4K tests, and real MediaRecorder tests using a
synthetic camera stream. The harness never accesses a physical camera.
`backend/tools/milestone_smoke.py --source <video> --duration 2 --mode native4d`
creates a new session through the real upload API and observes it through export.
Run it with the backend Python environment. It does not overwrite old sessions.

Implementation boundaries for subsequent agents: `app/jobs.py` owns queue and
worker lifetime; `app/job_worker.py` runs the pipeline; `app/media.py` and
`app/upload_limit.py` validate ingress; `Capture.tsx` owns capture/review;
`viewer/effects.ts` owns versioned display recipes. Keep the Classic shader and
`tests/classicReference.ts` unchanged. The trainer and its quality presets were
not changed in this earlier milestone. Synchronized multi-camera capture,
long-clip processing, and live reconstruction remain future work; Fidelity
optimizer resume is now implemented as described above.

Verification on October 14: **52 backend tests and 12 frontend tests passed**;
production build and lint passed. Browser tests confirmed pixel-identical Classic,
three visibly different effects, exact reset to Classic, 3840×2160 PNG export,
synthetic-camera recording/review, 20-second auto-stop, permission failure,
late-permission cancellation, and track cleanup on navigation. The real upload
and worker path reconstructed a 2-second selection in session `9464cd68ed27`:
24 frames, 3,000 training steps, 36,000 native splats, 4,032,032-byte export.
The completed result survived a server restart. The pre-existing Adaptive Ultra
export remained byte-for-byte unchanged. Physical camera hardware still requires
an operator check; browser recording tests use a generated stream.

Windows worker note: blocking on Python's stdin reader in a watchdog thread
reproducibly stalled NumPy's native module initialization here. The worker now
uses `PeekNamedPipe` to detect parent loss without that blocking CRT read, with
regression tests for both import completion and parent-exit cleanup.

### September 5, 2026: native space-time reconstruction

**Ultra update:** New Capture now selects **Ultra 4DGS**: up to 2048-pixel subject
crops, 240,000 Gaussians and 6,000 training steps. The original native profile is
still available. The native viewer can also render a true **3840×2160 PNG** of the
current time/view. See [Ultra resolution details](research/ULTRA_RESOLUTION.md).
Higher output resolution does not invent detail absent from the source video.

The default is now **Native 4DGS (experimental)**: learned Gaussian positions,
velocities, full conditional spatial covariance, temporal centers/support,
opacity and SH1 appearance. SMPL-X provides human initialization, not a fixed
mesh constraint. The browser evaluates the resulting model at continuous time;
the self-contained `scene.4dgs` export is not a sequence of baked point clouds.

The RTX 5060 profile uses up to 64,000 primitives, 768-pixel subject crops and
3,000 optimization steps, selecting a checkpoint using withheld-frame validation.
Capture remains human-centric and monocular: hidden surfaces, calibrated depth,
general scenes and independent novel-view accuracy are **not solved**.

See [the current implementation/research report](research/NATIVE_4DGS_2026-09-05.md)
for reproducible tests, limitations, format details and updated primary sources.
Existing **Body avatar** (`quality`) and **Fast preview** (`fast`) modes and their
v3 exports remain available. Their historical implementation follows below;
those older modes should not be confused with the native 4D model.

### Historical Stage A implementation (before native 4DGS)

**Stage A (local monocular pipeline) runs end-to-end on real models, wired together
and load-tested on the RTX 5060.** Capture now offers two explicit reconstruction
modes: **Quality** (the default: official SMPL-X geometry plus differentiable native
gsplat appearance fitting) and **Fast preview** (the earlier screen-grid 2.5D proxy).
Both export the v3 binary Gaussian format to the WebGL viewer. **Stage B**
(multiview diffusion synthesis, e.g. a future 4DAnyone integration) is still an
interface with a no-op implementation — see `backend/app/pipeline/multiview_synthesizer.py`.

Each of the three former stubs now genuinely derives its output from the real input
video's real pixels — see `research/REAL_INTEGRATION_LOG.md` for the full decision
history, exact commands, and real test numbers per phase:

- **`backend/app/workers/matting.py`** — **real.** Robust Video Matting (RVM,
  mobilenetv3) via `torch.hub`, GPU-accelerated (confirmed on the RTX 5060 /
  sm_120 / CUDA 12.8). `stage_preprocess.py` now drives `RVMMatting` directly
  per-clip so RVM's real recurrent temporal state actually carries across frames,
  instead of restarting from zero state every frame.
- **`backend/app/workers/pose_smplx.py`** — MediaPipe Pose Landmarker provides
  sequence-filtered 33-point observations on CPU. In Quality mode,
  **`smplx_quality.py`** confidence-weights those tracks to fit the user's separately
  licensed official SMPL-X neutral model: global orientation, 21-joint body pose,
  shared body shape, and scale. The application never downloads or redistributes the
  gated body parameters.
- **`backend/app/workers/smplx_photometric.py`** — **real differentiable Gaussian
  optimization.** Fits a proper scaled-orthographic camera per frame, then jointly
  optimizes shared canonical colors, opacity, and bounded mesh-splat scale through
  gsplat's native packed antialiased CUDA rasterizer. Mesh-aware triangle-center
  densification raises the useful canonical budget to 31,383 body-attached Gaussians.
  A 12-frame real validation run reduced the comparable combined objective by 34.74%
  with every frame improving, using 158.43 MiB peak CUDA allocation.
- **`backend/app/workers/gaussian_avatar.py`** — **partially real, with named
  approximations.** Not differentiable 3D Gaussian Splatting optimization. What it
  really does: a fixed-topology capsule/quad/sphere body proxy (constant **N=4,064**
  points, up from an earlier 724) whose per-frame 3D position comes from real
  MediaPipe pose landmarks and whose per-frame color is sampled from real frame pixels
  (gated by the real matting mask). Each point now also carries a **real oriented 3D
  covariance** — a per-frame unit quaternion + 3-axis std-dev, derived from the same
  real per-frame local bases (bone tangent/perpendiculars, torso bilinear-surface
  derivatives, sphere-cluster radial/tangent directions) already used for position —
  so every point renders as a thin oriented "surfel" (2 long tangent axes + 1 short
  normal axis) tangent to the body's real surface that frame, not an isotropic sphere.
  Documented approximations: single monocular view (depth is MediaPipe's own rough
  per-frame estimate, not measured); no absolute root translation (hip recentered
  every frame); primitive-based proxy, not a learned body shape; 2D color projection
  ignores the depth component of a point's local offset (no camera intrinsics
  available); no real occlusion/depth-buffer test, so a limb swung in front of the
  torso can bleed its color onto far-side torso points. `stage_preprocess.py` /
  `stage_reconstruct.py` now thread the real matting masks computed once in
  preprocessing through to `fit()`, instead of recomputing RVM a second time. Capture
  duration was also raised from 60 frames (5s) to **240 frames (20s @ 12fps)** —
  real measured full-pipeline wall time for a 20s clip is ~40s.
- **`frontend/src/viewer/gaussianPlayer.ts`** — **real EWA (elliptical weighted
  average) splat rendering**, replacing the earlier isotropic point-sprite stand-in.
  Projects each point's real 3D covariance (`Sigma = R S Sᵀ Rᵀ`) to a 2D screen-space
  covariance via the standard perspective-Jacobian local-affine approximation (Kerbl
  et al. 2023), and evaluates a real anisotropic Gaussian falloff from its inverse
  ("conic") in the fragment shader — so oriented, non-circular splats actually render
  as oriented ellipses, not circles. Alpha-blended with real "over" compositing
  (`NormalBlending`), which is only correct because of a real per-frame back-to-front
  depth sort of the draw-order index buffer (adaptively throttled by measured sort
  cost, never below the required 4,000–10,000-point target scale in testing). Older
  **`volumetric4d.frames.v1`** sessions (isotropic scalar `scale`, no `rotations`) are
  detected via the export's `format` field and shown a "re-run this capture" message
  instead of being rendered — they are not migrated.

The workers are wired end-to-end through `orchestrator.py` and the
`volumetric4d.frames.v3-bin` manifest/binary contract. The upload multipart field
`reconstruction_mode` selects `quality` or `fast`; the capture page sends `quality`
by default. Concrete measurements, remaining limitations, primary research links,
and the benchmark gate are in `research/QUALITY_ROADMAP_2026-08-25.md`.

## Hardware notes

This was set up against a local **NVIDIA RTX 5060 (8GB VRAM)**. That's workable for
matting + pose models and a human-only Gaussian scene, but too tight for multiview
diffusion models (typically 12–24GB) — hence the Stage A/B split.

Quality mode requires the CUDA 12.8 PyTorch build, the official SMPL-X asset, and a
one-time native gsplat build. Check CUDA first:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The RTX 5060 is Blackwell (`sm_120`). This workspace is validated with PyTorch
2.11.0+cu128 and a project-local CUDA 12.8 compiler. The compiler does not replace
the system toolkit or display driver.

## Getting started

**Prerequisites:** Python 3.11+, Node 18+, `ffmpeg` on PATH (installed via
`winget install Gyan.FFmpeg` if missing — restart your shell after so PATH picks it up).

### Backend

```bash
cd backend
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./tools/install_cuda_toolchain.ps1
./.venv/Scripts/python.exe tools/gsplat_smoke.py
./.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000
```

Before using Quality mode, follow [`backend/models/README.md`](backend/models/README.md)
to place your separately licensed SMPL-X model parameters. The existing official
flat filename `backend/models/SMPLX_NEUTRAL_2020.npz` is recognized directly.

Verify: `curl http://127.0.0.1:8000/health` → `{"ok": true}`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 — **Library** lists past captures, **New Capture** records
from your webcam (or lets you upload a video file), and each session's page shows live
pipeline progress before handing off to the **4D Viewer** (orbit with drag, zoom with
scroll, scrub the timeline).

## Project layout

### SHARP-assisted Fidelity research mode (2026-10-22)

The optional **Fidelity + SHARP · Experimental** initialization uses the existing
local `Desktop/Sharptd/ml-sharp` installation and `sharp` environment. It is for
non-commercial scientific research, not a production-quality recommendation.
Ordinary Fidelity remains the default; Classic Splat and installed headset apps
are not changed. Restart the backend before submitting this new option; the
frontend rejects older backends rather than silently submitting ordinary Fidelity.

SHARP receives original RGB training keyframes at approximately 5 Hz (plus the
last training frame), never black-background cutouts or held-out observations.
The cached physical Gaussians are masked afterward, transformed explicitly into
the native coordinate/color conventions, and aligned with one clip-wide scale
and origin. Checked optical flow and depth agreement seed short temporal motion.
The trainer and finisher use estimated perspective cameras for this path only.
Camera estimation is not measured calibration or evidence of accurate unseen
surfaces. Calibrated multi-camera SHARP is unsupported.

Inference runs in a separate process under the shared GPU lock, at the installed
model's full 1536px internal resolution and float32 precision. Source, weights,
revision, camera and output checksums remain in the D: research cache. Failures
retain artifacts and are not replaced with another method or lower precision.
The native 28-float 4DGS format is unchanged; SHARP weights never enter exports.

Validation tools in `backend/tools`:

- `sharp_conversion_check.py`: GPU reference/native adapter comparison.
- `sharp_comparison.py --provider body|sharp --iterations 16000`: matched 400K
  two-second aimi experiments, separate from original sessions. Shorter runs are
  integration checks only, not quality comparisons.

Current verification: full-resolution keyframe inference, coordinate adapter
render comparison, 20-step perspective training and checkpoint resume passed.
191 backend tests, 24 frontend tests, lint/build and Unity real-GPU rendering
regressions passed. The capture screen exposes the option and the updated
backend advertises it; no browser console errors were observed.

`sharp_research_run.py` runs the full matched comparison sequentially and stores
logs, checkpoints, metrics and review crops under
`D:/Volumetric4D/experiments/sharp-aimi-20261022`. `research-status.json` records
the current stage or failure. The initial short-run preview is sparse, not a
promoted quality result. Temporal quality, full-clip promotion, Unity's matched
1 dB image gate and worn-headset 72 Hz/stereo gates remain separate requirements.
No SHARP candidate is automatically installed on Pico.

Headset A/B preparation (2026-10-22): `Build-Pico.ps1 -SharpComparison`
is an opt-in explicit-pair build. It uses the separate
`art.krisp.volumetric4d.sharplab` app identity, Fidelity left and SHARP right,
floor-locked placement and matched resume timing. The ordinary opposed-pair and
single-capture defaults remain unchanged. `backend/tools/deploy_sharp_comparison.py`
refuses unfinished experiments, preserves full model bytes, and requires paired
GPU rendering plus per-model matched 1 dB image gates before APK creation.
Staging, building and installing are separate explicit phases. No SHARP A/B APK
has been built or installed yet; the matched 16000-step jobs are still running.

```
backend/    FastAPI app, SQLite session store, pipeline orchestrator + stages
frontend/   React + TypeScript + Vite UI, Three.js-based 4D viewer
research/   Living research notes (NOTES.md)
```

See the plan file for the full data flow, stage-by-stage breakdown, and roadmap
(quality tuning of the Gaussian fit, phone streaming ingest, Stage B multiview
synthesis, WebXR/VR export).
