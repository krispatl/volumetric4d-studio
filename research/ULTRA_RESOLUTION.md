# Ultra resolution profile — September 5, 2026

New Capture now defaults to `native4d_ultra`. The existing native and legacy modes
are preserved. Ultra uses 6,000 optimization steps, up to 2048-pixel subject crops,
20,000 samples per temporal window and a 240,000-primitive ceiling. Actual count
depends on clip length. This increases spatial training capacity, not temporal
frame rate (still 12 fps observations and continuous-time playback).

Source images are never upscaled for training. A 640-pixel subject cannot supply
2048 pixels of measured detail. Upload sharp 4K footage with the subject filling
the frame for best use of the new budget. Camera capture requests 3840×2160 where
supported and a 40 Mbps recording bitrate; actual negotiated camera dimensions
are shown after enabling the camera. These are requests, not hardware guarantees.

The trainer caches a bounded number of decoded subject crops, approximately
256 MiB of RGB/alpha arrays, instead of keeping every high-resolution target in
RAM. Existing preprocessing masks still scale with clip length and resolution.
Training reports record actual crop dimensions, requested configuration, measured
PyTorch CUDA memory and selected validation checkpoint. They do not measure total
GPU memory or establish independent novel-view accuracy.

The native viewer's **Render 4K PNG** button renders the current time/orbit directly
into a 3840×2160 GPU framebuffer. It does not upscale the screen canvas. Output is
a transparent PNG, with WebGL row orientation and premultiplied alpha corrected
for PNG encoding. A preview and download link are shown. Camera aspect/resolution
and the onscreen render target are restored after export, including on errors.
UHD is landscape 16:9; framing can differ from the narrow live panel. This exports
one image, not a 4K video. `.4dgs` remains resolution-independent model data.

Verified in the actual browser: generated PNG decoded to 3840×2160, contained the
rendered subject and had a working preview without renderer errors. Backend tests
cover both mode-routing paths, profile bounds and preservation of source resolution.
The larger primitive budget cannot fix unseen surfaces, fast-motion ambiguity,
source blur or poor pose/camera initialization by itself.

## Local end-to-end measurement

Session `0d9598da5c6f` passed upload → extraction → Ultra training → native export:
120,000 Gaussians, 13,440,032 bytes, 165.72 seconds of training, selected step
5,600/6,000. PyTorch peak allocated/reserved: 198.53/390 MiB (not total GPU use).
Actual subject crops ranged up to 723 pixels tall because the existing sample
footage is limited; this run does not benchmark 2048-pixel CUDA training memory or
demonstrate recovered 4K source detail. Tests separately verify that a 2560×1440
input retains a 2048×1152 training target, while small inputs are not upscaled.
Validation metrics: masked PSNR 27.205 dB and alpha IoU 0.8985. More primitives did
not establish a clear validation-quality gain over the previous run. A sharper
source and improved reconstruction constraints are needed for that.

29 backend tests and 3 frontend format/math tests pass. Frontend build and lint
pass; Vite's existing non-fatal bundle-size warning remains.
