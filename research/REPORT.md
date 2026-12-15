# Performance as a spatial record

**Constellation Labs at Espronceda · Experimental R&D**  
Kris Pilcher · Creative direction and development · August–November 2026  
[Studio](../README.md) / [Development record](../DEVELOPMENT.md) / [Benchmark data](ADAPTIVE_4DGS_2026-09-06.md)

## Summary for activity reports

Constellation Labs at Espronceda developed Volumetric4D Studio to investigate how a recorded performance can be revisited from a moving spectator’s position. The team built a local workflow for capture, reconstruction, browser inspection and mixed-reality presentation. A single ordinary camera served as the entry point. Controlled comparisons exposed where a clearer image from the camera’s position could still produce less accurate moving edges. Those findings shaped the next phase of research into synchronized camera views. The project produced reusable software, documented experiments and a three-work headset prototype.

## Artistic question

When a dancer lifts an arm, a spectator can step sideways to see the space between sleeve and torso. A fixed camera may never have seen that space. What can the recording support, and where does the reconstruction begin to invent a surface?

We used that question twice. In Fidelity, a second outline around a moving cuff became a defect to measure. In the three-angle artwork, we deliberately let separate versions of a gesture occupy the same space. The distinction matters for exhibitions and for evaluating technical progress.

## Process and deliverables

| Work area | Activity and output | Evidence |
| --- | --- | --- |
| Capture | Built a browser workflow to record or upload a take, select a performer and isolate a passage for repeatable comparison. | [Studio source](../frontend/src) · [Integration log](REAL_INTEGRATION_LOG.md) |
| Reconstruction | Moved from per-frame samples to Gaussians with position, motion and a limited lifetime. Kept Classic Splat available while testing Fidelity refinements. | [Native representation](NATIVE_4DGS_2026-09-05.md) · [R5 experiments](../backend/tools/fidelity_r5_experiment.py) |
| Evaluation | Compared masked color, silhouette overlap, contour accuracy and leakage beyond the performer. Inspected motion at cuffs and feet where overlapping body parts separate. | [Comparative results](ADAPTIVE_4DGS_2026-09-06.md) · [Evaluation tool](../backend/tools/evaluate_r5.py) |
| Spatial presentation | Separated model storage from the number of splats drawn at each instant. Built a Unity player and installed and launched Fidelity Lab 1.5.0 with three works on Pico. | [Player](../unity/Packages/art.krisp.volumetric4d) · [Deployment procedure](../backend/tools/deploy_art_trio.py) |
| Multi-angle practice | Developed calibration tools for synchronized observations. Separately composed three independent reconstructions using approximate alignment for an experimental artwork. | [Calibration](../backend/app/camera_calibration.py) · [Art composition](../backend/tools/art_three_angle.py) |

## What the tests changed

**A sharper score could conceal a weaker contour.** In the September Ultra comparison, we shared masks and poses across 24 frames, used 20 for training and four for checkpoint selection, and allowed 6,000 iterations per variant. Adaptive splitting gave extra samples to difficult regions. The final models differed in size.

| Source-view indicator | Baseline | Adaptive | Interpretation |
| --- | ---: | ---: | --- |
| Foreground PSNR | 27.32 dB | 27.58 dB | Closer color match |
| Silhouette overlap (IoU) | 0.8973 | 0.9037 | Better overall coverage |
| Boundary F1 | 0.6904 | 0.6717 | Less accurate contours |
| Alpha spill | 0.1158 | 0.1142 | Slightly less leakage on average |

The contour result kept this variant experimental. These are selection-frame results from one take. They cannot establish accuracy from a new viewpoint. A separate [SHARP initialization experiment](../backend/tools/sharp_comparison.py) also remained outside the recommended workflow after visual review. We retained Fidelity as the starting point.

**Playback benefited from knowing when a sample is visible.** Across 120 timestamps in a 120,000-splat recording, sorting only temporally active samples reduced median CPU sorting time from 22.51 to 15.15 ms, about 33%. The [Node benchmark](ADAPTIVE_4DGS_2026-09-06.md#playback-measurement) isolates sorting. Headset frame time also includes stereo rendering and compositing.

**Delivery quality can be checked separately.** In the [October single-work build](../DEVELOPMENT.md), 11 matched source-view comparisons recorded a worst loss of 0.014 dB against a 1 dB limit. This measures how closely delivery preserved that reconstruction. The three-work installation still requires a worn stereo review and sustained 72 Hz timing test.

## Reuse and next evaluation

The public deliverables include source, experiment protocols and validation tools. Performer footage, licensed assets, installation packages and device receipts remain outside the repository. A new team can [set up the studio](../README.md#run-the-studio) and repeat the method with consented recordings. Exact replication of the reported values requires the original inputs.

For the next study, record one synchronized gesture with three calibrated cameras. Train on two views and reserve the third for evaluation. Compare the same gesture against a one-camera baseline at matched timestamps, then document where a spectator can move before the silhouette breaks down. Record headset timing, tracking recovery and wearer feedback separately.

This record documents technical and artistic outputs. Audience reach, participant counts, expenditure and funder-specific milestones require separate programme records.
