**English** · [Català](README.ca.md)

[![Laboratori Constel·lació (Constellation Labs) · Espronceda Institute of Art & Culture · Generalitat de Catalunya, Departament de Cultura](docs/media/institutions.png)](https://www.espronceda.net/constellation-lab/)

![Volumetric4D Studio · Constellation Labs at Espronceda](docs/cover.svg)

# Volumetric4D Studio

**A project by Constellation Labs at [Espronceda](https://www.espronceda.net/)**  
Creative direction and development by Kris Pilcher.

Record a performance, pause a gesture, and walk around it. Studio turns video into a moving field of Gaussian splats that you can scrub in a browser or place at human scale in mixed reality.

[Set up the studio](#run-the-studio) · [Capture a performance](#first-take) · [Explore the code](#inside-the-project) · [Research notes](research/NOTES.md)

![Aimi sweeps one arm overhead in three synchronized views, Classic Splat, Dust and Echo](docs/media/splat-studies.gif)

**Aimi · One take, three renderings**  
Follow Aimi’s hand as it sweeps overhead. Classic Splat shows the gesture, Dust breaks it into particles, and Echo trails two earlier poses behind it.

## Experimental R&D at Espronceda

**How far can a spectator move around a gesture recorded from one angle?** We followed that question from the edges of a dancer’s sleeve to a three-work mixed-reality installation prototype.

[Read the research and deliverables report](research/REPORT.md) · [Compare the measurements](research/ADAPTIVE_4DGS_2026-09-06.md) · [Trace the development process](DEVELOPMENT.md)

## First take

1. Open **New Capture** and record a short performance or upload a video. Keep the camera still and the performer’s hands and feet in frame.
2. Select the subject and trim the take. Start with two seconds containing a clear movement.
3. Choose **Fidelity** for offline reconstruction. Open the viewer when processing finishes. Drag to orbit, scroll to zoom, and scrub to inspect the movement.
4. Compare the silhouette at the recorded angle and about 15° to either side. Watch the cuffs, feet and spaces between the limbs as the performer turns.

A single camera gives the strongest result near its original viewpoint. Surfaces hidden throughout the recording remain uncertain. For a wider viewing arc, use synchronized, calibrated cameras with overlapping views. The experimental three-angle artwork layers independent reconstructions and uses approximate alignment.

## Run the studio

The local Windows workflow uses Python 3.11+, Node.js 22.12+, FFmpeg on PATH and an NVIDIA GPU with compatible CUDA tooling for training. Run these commands in PowerShell from the repository root.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\tools\install_cuda_toolchain.ps1
.\.venv\Scripts\python.exe tools\gsplat_smoke.py
cd ..\frontend
npm ci
cd ..
& ".\Launch Studio.ps1"
```

Open [Studio](http://127.0.0.1:5173/capture) and check [backend health](http://127.0.0.1:8000/health). Follow the [body model setup](backend/models/README.md) for licensed SMPL-X parameters. Supply any required model weights separately, including the MediaPipe pose landmarker at `backend/app/models/pose_landmarker_full.task`.

## Inside the project

| Stage | Source | Purpose |
| --- | --- | --- |
| Capture and playback | [Web studio](frontend/src) | Record, upload, select a subject and explore a take with Classic Splat and other effects |
| Reconstruction | [Pipeline](backend/app/pipeline) · [Workers](backend/app/workers) | Prepare masks and body guidance, then optimize moving splats over time |
| Delivery | [Unity export](backend/app/unity_export.py) | Package native 4DGS data for the player |
| Mixed reality | [Unity package](unity/Packages/art.krisp.volumetric4d) | Render the active splats from a tracked viewpoint |
| Validation | [Backend tests](backend/tests) · [Frontend tests](frontend/tests) | Check reconstruction, export and viewer behavior |

## Pico mixed reality

The validation project targets Unity 6000.3.9f1 and Android ARM64 with Vulkan. Update the local PICO SDK reference in [the Unity manifest](unity/ValidationProject/Packages/manifest.json) to your own installation. Stage your own captures before using [the build script](unity/Build-Pico.ps1). Several deployment tools contain installation-specific paths and require a target headset for deployment. Set `PICO_SERIAL` to the intended serial from `adb devices` for the Lab deployment scripts. Review those before running them.

Fidelity Lab 1.5.0 was installed on a Pico with three embedded works. Sustained 72 Hz and worn stereo comfort still require device testing. The original Preview is a separate app.

## Research and rights

Fidelity is the recommended starting point. SHARP-assisted initialization is an experimental, non-commercial research path. See the [development history](DEVELOPMENT.md) for experiments, limitations and earlier setup notes. Historical paths and measurements refer to individual workstations and takes.

This source repository excludes performer media, session databases, private capture data, model weights, licensed body assets and generated builds. Respect each dependency’s license and obtain performer consent before recording or sharing work.
