# Adaptive native 4DGS: plan, implementation and evidence

September 6, 2026. Target: one ordinary human video, Windows, RTX 5060 8 GB.
This is a research-informed local implementation, not a reproduction or a claim
of state-of-the-art capture quality. Existing captures and the Ultra default are preserved.

## New plan

1. **Measure the failure before increasing capacity.** Compare held-out RGB,
   silhouette IoU, contour F1 and faint alpha outside the silhouette at identical
   crop resolution. Inspect target and reconstruction on white as well as black.
2. **Allocate detail selectively.** Use absolute image-space gradients and projected
   radius to split high-error Gaussians. Split spatial footprints or shorten
   high-motion temporal support while preserving the native 4D file contract.
   Keep optimizer state, geometry priors, color lineage and tracked motion valid.
3. **Optimize playback without changing appearance.** Cull temporally invisible
   primitives before sorting/upload, and redraw paused views only when changed.
4. **Promote only tested changes.** Compare identical observations, seeds, schedules
   and caps. Keep an experimental mode alongside the unchanged default. A larger
   Gaussian count or a 4K output file alone is not a quality result.
5. **Next acceptance gate: input/matting and temporal accuracy.** Use an actually
   sharp, high-resolution source; verify matting at the model's intended internal
   resolution; assess motion at withheld original timestamps and on additional
   clips. Then test rendered-flow/occlusion constraints, camera refinement and a
   GPU/worker sorter with end-to-end latency measurements. These are future work,
   not implemented methods hidden behind a profile name.

## Primary research and how it informs the work

- [AbsGS](https://arxiv.org/abs/2404.10484) motivates using absolute positional
  gradients to identify detail missed by cancellation in ordinary gradients.
  Our implementation uses installed gsplat absolute-gradient metadata, then applies
  custom budgeted splitting compatible with native temporal parameters.
- [gsplat strategy](https://docs.gsplat.studio/main/apis/strategy.html) and
  [rasterization](https://docs.gsplat.studio/main/apis/rasterization.html) document
  the required interfaces. Installed version 1.5.3 was inspected locally; packed
  Gaussian IDs, projected radii and absolute gradients were exercised on CUDA.
- [SharpTimeGS, February 2026](https://arxiv.org/abs/2602.02989) studies lifespan
  modulation and motion-aware density allocation. Our shorter-support temporal
  children are independently implemented, not its flat-top lifespan model or a
  reproduction of its reported results. We retain Gaussian temporal marginals.
- [RetimeGS, CVPR 2026](https://arxiv.org/abs/2603.13783) addresses continuous-time
  aliasing using flow guidance and triple-rendering supervision. That motivates
  the next temporal validation/flow work; triple-rendering is **not implemented**.
- [Pixel-GS](https://pixelgs.github.io/) motivates screen-space coverage-aware
  allocation. This build uses a projected-radius gate, not the full Pixel-GS method.
- [Mip-Splatting](https://github.com/autonomousvision/mip-splatting) motivates
  sampling-aware filtering. Existing screen-space antialias compensation is kept;
  this is not the complete Mip-Splatting pipeline.
- [RVM inference guidance](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md)
  explains that its internal low-resolution stage and high-resolution refinement
  must be configured for the shot; a larger downsample ratio is not always better.
  The current wrapper uses 1.0. Testing that choice is a concrete next priority,
  particularly before claiming robust 4K-input matting on 8 GB.

## What was built

- Opt-in `native4d_adaptive` / **Adaptive Ultra**. Same 6,000-step, 2,048-pixel crop
  ceiling and 240,000-primitive cap as Ultra; initial sampling remains unchanged.
- Absolute-gradient accumulation while visible; refinement every 300 steps until
  60% of training, followed by fixed-topology settling. No unconditional shrinking.
- Spatial children preserve the mixture's first two moments initially. Temporal
  children preserve the parent's trajectory initially, with shorter support and
  independently trainable motion afterward. Peak-alpha matching is approximate,
  not an exact radiance-field equivalence.
- Adam row-state migration for survivors, reset moments for children, remapped
  priors/flow observations and lineage-aware color/flow regularization. Point caps
  and topology-changing best-checkpoint restoration have regression tests.
- Conservative low-opacity pruning exists, but no primitives were pruned in the
  measured runs. Do not claim the pruning removed the observed floaters.
- White-background validation exports and a viewer diagnostics panel showing
  actual crop resolution, checkpoint, training memory and image metrics.
- CPU temporal culling and active-prefix GPU index uploads; paused static views
  no longer repeatedly sort and render the scene. Orbit/resize/exposure still redraw.

## Controlled short ablation

24 frames from capture `0d9598da5c6f`; 20 training and four checkpoint-selection
validation frames (zero-based 4, 9, 14, 19). Same observation preparation, seed,
1,800 iterations, 18,000 initial points, 48,000 cap, 768px crop ceiling.
The temporal variant was a separate process using the same preprocessing/settings;
GPU kernels are not guaranteed bitwise deterministic. Final point counts differ.

| Variant | Points | Masked PSNR dB ↑ | Alpha IoU ↑ | Boundary F1 ↑ | Alpha spill ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 18,000 | 27.4924 | 0.89298 | 0.64613 | 0.11587 |
| Spatial adaptive | 22,885 | 27.8163 | 0.89322 | 0.65473 | 0.11863 |
| Spatial + edge-band loss | 22,885 | 27.5571 | 0.89064 | 0.64592 | 0.12836 |
| Spatial + temporal adaptive | 22,885 | 27.6004 | 0.90069 | 0.66198 | 0.11351 |

The edge-band variant regressed and is not enabled by the UI profile. Spatial
splitting improved RGB but slightly increased faint spill. Motion-aware splitting
gave the best balance in this small trial, not a large visual breakthrough.

Boundary F1 matches thresholded alpha contours within a 2px square tolerance.
Spill is predicted alpha outside the similarly dilated target, divided by target
foreground area; it is **not a percentage of incorrect pixels**. Both depend on
the estimated matte, which itself contains visible errors.

## Full Ultra-budget ablation

Same 24 frames and shared masks/poses in one benchmark process. Both use 6,000
iterations, 120,000 initial samples, 240,000 cap and a 2048px crop ceiling (the
actual source crops remain below 768px).

| Variant | Selected step | Points | PSNR dB ↑ | IoU ↑ | Boundary F1 ↑ | Spill ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ultra baseline | 5,600 | 120,000 | 27.3210 | 0.89726 | 0.69040 | 0.11577 |
| Adaptive Ultra | 4,200 | 165,462 | 27.5785 | 0.90365 | 0.67172 | 0.11417 |

Adaptive gained 0.26 dB and about 0.64 percentage points of IoU, with about 1.4%
lower aggregate spill. However, **boundary F1 regressed**, and frame 9 spill
increased. It does not meet an all-metrics-better acceptance criterion. It is
available as an experimental alternative, **not the new default or a claim of
universally tighter splats**. Training took about 159s and 158s respectively;
small timing differences are noise, not evidence of faster training. These are
single-seed results and unequal final model sizes, not an equal-size superiority
claim. Early validation continues to select the output checkpoint.

## Playback measurement

`node tests/benchmark-spacetime-sort.mjs ../backend/sessions/0d9598da5c6f/export/scene.4dgs`

CPU-only Node benchmark, 120 timestamps, actual 120,000-point export:

| Sort path | Median ms | P95 ms | Mean submitted primitives |
| --- | ---: | ---: | ---: |
| All primitives | 22.51 | 33.37 | 120,000 |
| Temporally active only | 15.15 | 21.73 | 60,395 |

About 33% less median CPU sorting time in this run. This is not browser FPS,
GPU rendering latency or a guaranteed speedup on every model; other work was
running on this machine. The optimized path uses the existing shader cutoff.

## Limits of the evidence

The subject crops are only 627–723px tall, despite the Ultra profile accepting
up to 2048px. Source frames contain stripe-like artifacts. White-composited
training targets visibly include background around the fast limbs. A sharper
renderer cannot turn these into verified 4K capture detail.

Validation chooses checkpoints: it is not an independent test set. Training
excludes held-out RGB/pose-fit/flow observations, but preprocessing is sequential
and estimated held-out cameras are interpolated. There is no calibrated novel-view
or 3D ground truth. Single-camera unseen surfaces remain prior-dependent. Results
on this one short clip do not establish statistical or cross-scene superiority.

Raw experiments are preserved under
`C:/Users/kris/Documents/Codex/2026-08-25/i/outputs/adaptive_ablation_20260906`,
`adaptive_temporal_20260906`, and `adaptive_ultra_ablation_20260906`.

## Integration verification

- 37 backend tests pass, including the adaptive pipeline branch, optimizer/flow
  remapping, temporal trajectories, resource caps and bounded diagnostic-image API.
- Frontend production build, lint and six data/math/diagnostic-parser tests pass.
  Vite still warns about the existing large application bundle; code splitting
  is a separate load-time optimization.
- The old backend was restarted only after confirming no queued/processing app
  jobs. It remains bound to localhost. No previous captures were replaced.
- Full API upload → FFmpeg extraction → masks/poses → 6,000-step adaptive training
  → native binary/report export completed as session `69487c891c9a`, named
  **Adaptive Ultra - research validation**. Uploaded clip SHA-256 matches the
  earlier Ultra clip. The repeat produced 165,373 primitives, selected step 4,200,
  PSNR 27.5723, IoU 0.90459, boundary F1 0.67231 and spill 0.11514. These differ
  slightly from the paired benchmark, reinforcing the single-run caveat.
- Browser checks: new mode selectable with its experimental warning; unchanged
  Ultra remains the default; native model loads; paused scrubbing and orbit redraw;
  diagnostic comparison images load; actual PNG image dimensions are 3840×2160.
  The optional report is parsed defensively so corrupt metadata cannot break a
  valid model. A transient module-renaming HMR error was corrected before the
  successful final build and viewer/PNG checks.

[Open the new result](http://127.0.0.1:5173/sessions/69487c891c9a/view).

Decision: ship the safe playback/diagnostic improvements and retain the adaptive
trainer as an opt-in experiment. Do not label this a finished high-fidelity 4K
capture system or promote the mode based solely on its RGB score.

## Reproduce

From `backend`, use the project's `.venv/Scripts/python.exe`:

```text
tools/benchmark_refinement.py sessions/0d9598da5c6f/frames --output NEW_DIRECTORY --variants baseline temporal --iterations 6000 --samples 20000 --max-points 240000 --render-size 2048
-m pytest -q -p no:cacheprovider
```

From `frontend`:

```text
npm run build
npm run lint
node --test tests/spacetime.test.mjs tests/training-diagnostics.test.mjs
```

Use a fresh output directory; the benchmark refuses to replace previous variants.
Run GPU experiments serially with pipeline jobs. The app lock coordinates only
one backend process; separate CLI processes are not covered by that lock.
