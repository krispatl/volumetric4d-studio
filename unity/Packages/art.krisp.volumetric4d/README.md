# Native Volumetric4D for Unity / PICO 4 Ultra

This package evaluates native conditional space-time Gaussians at arbitrary time.
It is not a video plane, mesh animation, or sequence of stored point clouds.
The original Studio renderer and `.4dgs` exports are unchanged.

## Import and play

1. In Studio's native viewer expand **Unity / Pico 4 Ultra export**. Prepare and
   download a full-master active-budget ZIP (32K / 64K / 128K). Extract it.
   Legacy Quality/Balanced exports remain available and are lossy.
2. In Unity 6, Package Manager → Add package from disk → select
   `UnityPackage/art.krisp.volumetric4d/package.json`. Keep that folder available,
   or copy it into your project's `Packages/art.krisp.volumetric4d` folder.
3. Copy `Capture/model.bytes` into `Assets`. Its `.bytes` extension is intentional:
   Unity imports it as a binary TextAsset without an external importer.
4. GameObject → Volumetric4D → Player. Assign the TextAsset to **Model** and your
   XR camera to **View Camera**. Set **Active Budget** to the value in
   `Capture/manifest.json` before loading. Position it about 2–3 meters away.
5. On your URP Universal Renderer asset, add **Fidelity Renderer Feature**. The
   Unity 6.3 / URP 17.3 RenderGraph path is required for corrected source-color
   accumulation. The built-in direct renderer remains a legacy/testing path.
6. Enter Play mode. Public controls: `Play()`, `Pause()`, `Seek(seconds)`, `SetActiveBudget(count)`,
   `TimeSeconds`, `Duration`, `PointCount`, `LastError`, `Unload()`. Speed and exposure are
   inspector controls. Looping is on by default. Disable to release GPU resources.

## Standalone PICO setup

- Use the official PICO SDK and a configured XR Origin. The local validation
  project uses Unity 6000.3.9f1, PICO Integration 3.4.0 and URP 17.3.0.
- Build Android **ARM64 / IL2CPP / Vulkan**, Linear color, HDR off. Compute
  shaders and 32-bit mesh indices are required. Use single-pass multiview.
- Start with one 64K-active capture. The sample requests 72 Hz, **not a measured
  performance guarantee**. Measure GPU frame time, dropped frames, thermal
  behavior and left/right eye correctness on the actual headset.
- Temporal indexing selects candidates; the GPU applies continuous opacity and
  the union of both eye frusta, compacts IDs, sorts each eye independently, then
  draws a single quad indirectly. A block bitonic sort plus parallel merges
  replaces full-array bitonic dispatches. No whole-recording sort per frame.
  Ordering is by primitive-center depth, not per-pixel ray order. Separate
  transparent volumes are not globally sorted together.
- If active count exceeds the selected budget, the volume stops drawing and
  reports an error. It never silently discards arbitrary splats. A 128K profile
  is not a promise that the headset sustains that many overlapping splats.
- The opaque scene depth buffer occludes splats; splats do not write depth.
  Other transparent objects may order incorrectly. This is a single-volume
  preview pipeline, not a general transparency solution.
- A sample APK/build script lives in the source repository under
  `unity/ValidationProject`, not in each capture ZIP. It is separate from existing
  user Unity projects. Right controller A toggles playback, B places the capture
  in front of you again, and thumbstick X scrubs. Left stick Y adjusts floor
  offset, left stick X adjusts scale, left X resets placement, left Y cycles
  32K/64K/128K active budgets without reloading. The contact
  ellipse is approximate artistic grounding, not measured room illumination.

### Mixed reality preview

The local preview uses floor-origin 6DoF tracking and PICO video seethrough.
The volume is a world-root object, never a child of the headset. Place it once
after valid positional/rotational tracking and floor origin are available.
The preview hides/pauses the volume on tracking/focus loss and restores it when
tracking returns. PICO stage mode is enabled; placement is session-local, not a
persisted spatial anchor. Keep the platform's room boundary/safety controls.

For your own Unity project: set the XR camera to solid transparent black, disable
HDR and post-processing, enable PICO Video Seethrough in project settings, set
`PXR_Manager.usePremultipliedAlpha = true` before its Awake, and enable
`PXR_Manager.EnableVideoSeeThrough` after XR starts. The splat shader produces
premultiplied eye-buffer RGB with alpha-over coverage (separate alpha blend).
Do not apply straight-alpha blending to the accumulated eye texture a second time.
Use a configured floor-relative XR Origin and a center-eye 6DoF pose driver.
The local sample uses `HeadsetPlayback` for that driver; do not add a second one.
This portable renderer package does not install a vendor SDK or an MR rig for you.

Room meshes, real-person occlusion, persistent anchors and measured headset
performance are not provided. Inspect stereo and walk-around parallax on-device;
monocular unseen surfaces remain estimated even with correct headset 6DoF.

## Data, scale, and quality

Each primitive retains position, velocity, quaternion, three spatial scales,
RGB + SH1, opacity, temporal center and temporal scale. The shader reflects Z
consistently for Unity handedness, including velocity, covariance and SH direction.
The URP pass accumulates captured display RGB in a floating-point linear-storage
target, then decodes its straight foreground color once and premultiplies for MR.
Decoding individual splats before blending changes the trained appearance.
No lighting is applied to captured colors. The extra stereo target/composite has
a GPU bandwidth cost that must be included in actual headset measurements.

Studio is monocular: metric scale and unseen surfaces are estimated. Size/position
the GameObject to suit your installation; inspect orbit views before exhibiting.
Fidelity revision 3 deliberately disables unsupported view-dependent SH colors.
Older native models retain SH1 behavior when exported.

Finished Fidelity revision 4 captures use spatial representatives within temporal
strata, followed by 2,000 source-fitting steps separately at each mobile budget.
Motion and temporal support are frozen during mobile recovery; position, spatial
scale, RGB and opacity are adjusted against the real selected foreground frames.
These are **in-sample** fits, not novel-view validation. Older captures still use
temporal-stratified pruning with bounded optical-depth compensation. Both are
**lossy**. The ZIP manifest records the actual reduction method, source/model
hashes, counts and optimization diagnostics. Stale or incomplete recovery assets
are rejected rather than silently packaged. The full-resolution
original remains available through **Export .4dgs**. Choose the larger budget if
the Balanced export loses cloth/hand detail and the headset has performance room.
R5 active exports retain every master row, with up to 1.2M stored primitives.
The binary row format is unchanged; bundle metadata is version 2. The manifest
records stored count separately from active budget, hashes, provider and quality
revision. Old byte streams remain supported. Estimated temporal counts are not
on-device visible counts or performance measurements.

Import rejects >1.2M stored primitives and malformed/non-finite data. No silent
truncation, source video, model checkpoints, SMPL-X files, or vendor SDK is included.

## References

- [PICO Integration SDK](https://developer.picoxr.com/document/unity/)
- [Unity single-pass stereo custom shaders](https://docs.unity3d.com/6000.0/Documentation/Manual/SinglePassInstancing.html)
- [Unity compute shaders](https://docs.unity3d.com/6000.0/Documentation/Manual/class-ComputeShader.html)

The package does not add networking. If shared playback is added later, this
project's default is STYLY NetSync; synchronize timeline/control state, not splat
buffers every frame.
