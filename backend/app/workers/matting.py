"""Human segmentation / matting worker.

REAL model: Robust Video Matting (RVM, mobilenetv3 backbone) via torch.hub,
running on CUDA when available. RVM is a *recurrent* network -- its decoder
carries hidden state (r1..r4) across frames of the same clip to produce a
temporally stable matte. Two entry points are provided:

  - `estimate_mask(frame_path)` -- stateless, single-frame convenience
    function. Kept for callers (and older stage code) that only care about
    one frame at a time; each call starts from zero recurrent state, so
    quality is a bit lower than true sequence processing but the output is
    still real per-pixel alpha from the real image content.

  - `RVMMatting` -- a small stateful wrapper class that keeps recurrent
    state per clip/session. Use this from a per-clip caller (e.g.
    stage_preprocess.py) so consecutive frames of one video actually get the
    real recurrent behavior RVM is designed for:

        matter = RVMMatting()
        for frame_path in sorted(frame_paths):
            mask = matter.step_guarded(frame_path)   # HxW float32, 0..1
        matter.reset()  # start a new, unrelated clip

    Prefer `step_guarded` over the raw `step` for real footage: it adds
    recovery from RVM recurrent-state collapse, which otherwise leaves the
    network permanently unable to re-acquire a subject who walks out of frame
    and back in. See its docstring for the measured evidence.

  - `estimate_masks_for_clip(frame_paths)` -- convenience sequence-level
    function that does the above for a whole list of frames and returns the
    list of masks, resetting state at the start and end. This is the one
    stage_preprocess.py (or its successor) should prefer once it processes
    a whole clip's frames together instead of one at a time.

Falls back to `rembg` (ONNX u2net, no license gate, downloads its own model)
if the RVM torch.hub download fails (e.g. no network/cert trust to GitHub).
Both paths keep the exact same signature: frame path in, float32 HxW alpha
mask out (0=background, 1=foreground).
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Model loading (lazy, cached, thread-safe)
# ---------------------------------------------------------------------------

_BACKEND = None  # "rvm" or "rembg", set on first successful load
_RVM_MODEL = None
_REMBG_SESSION = None
_DEVICE = None
_LOCK = threading.Lock()


def _torch_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_rvm():
    """Try to load the real RVM network via torch.hub. Raises on failure.

    Real ordering hazard (see research/REAL_INTEGRATION_LOG.md's
    "Integration & Test" phase and later adversarial-verification findings):
    constructing a MediaPipe landmarker BEFORE torch/CUDA has been touched
    in this process, then loading torch/CUDA afterward (i.e. right here),
    was observed to hang the process indefinitely on this machine. The real
    call order in stage_preprocess.py already avoids this (RVMMatting is
    constructed before PoseTracker) -- this check exists so a FUTURE caller
    that gets the order wrong fails loudly and immediately instead of
    silently risking a hang.
    """
    from app.workers import pose_smplx
    if pose_smplx.mediapipe_initialized():
        raise RuntimeError(
            "Refusing to load torch/CUDA (RVM) in a process that already "
            "initialized MediaPipe -- this exact ordering is documented to "
            "hang indefinitely on this machine (see "
            "research/REAL_INTEGRATION_LOG.md). Construct RVMMatting() "
            "before any MediaPipe PoseTracker/estimate_pose call in this "
            "process, as stage_preprocess.py already does."
        )
    import torch
    device = _torch_device()
    model = torch.hub.load(
        "PeterL1n/RobustVideoMatting", "mobilenetv3",
        pretrained=True, trust_repo=True,
    )
    model = model.to(device).eval()
    return model, device


def _load_rembg():
    """Fallback: rembg's ONNX u2net session. No account/license gate."""
    from rembg import new_session
    return new_session("u2net")


def _get_backend():
    """Load RVM if possible, else fall back to rembg. Cached process-wide.

    Always either returns a backend name or raises RuntimeError -- never lets
    a raw ModuleNotFoundError/OSError/etc. from either library escape, since
    callers (RVMMatting.__init__, estimate_mask) are written to catch
    RuntimeError specifically to trigger their own graceful degradation.
    """
    global _BACKEND, _RVM_MODEL, _REMBG_SESSION, _DEVICE
    if _BACKEND is not None:
        return _BACKEND
    with _LOCK:
        if _BACKEND is not None:
            return _BACKEND
        try:
            _RVM_MODEL, _DEVICE = _load_rvm()
            _BACKEND = "rvm"
            return _BACKEND
        except Exception as rvm_exc:
            try:
                _REMBG_SESSION = _load_rembg()
                _BACKEND = "rembg"
                return _BACKEND
            except Exception as rembg_exc:
                raise RuntimeError(
                    f"No matting backend available -- RVM failed ({rvm_exc!r}), "
                    f"rembg fallback also failed ({rembg_exc!r})"
                ) from rembg_exc


# ---------------------------------------------------------------------------
# Stateful, recurrent-aware wrapper (preferred for a whole clip)
# ---------------------------------------------------------------------------

# A matte value above this counts as real foreground when measuring area.
_AREA_THRESHOLD = 0.15
# A frame whose matte area falls below this fraction of the clip's own
# established level is treated as a suspected recurrent-state collapse.
_COLLAPSE_FRACTION = 0.35
# How many recent healthy frames define "the clip's established level".
_AREA_HISTORY = 24
# Don't start judging until the clip has established a real baseline.
_AREA_WARMUP = 8


class RVMMatting:
    """Keeps RVM's recurrent hidden state across frames of one clip.

    RVM's decoder takes (r1, r2, r3, r4) recurrent tensors from the previous
    frame and produces updated ones for the next; feeding `None` (as
    `estimate_mask` does per-call) resets to zero state every time, which
    still works but loses the temporal smoothing RVM is designed to give.
    This class carries that state across `.step()` calls so a whole clip
    gets the real recurrent behavior.
    """

    def __init__(self, downsample_ratio: float | None = 1.0):
        backend = _get_backend()
        if backend != "rvm":
            raise RuntimeError(
                "RVMMatting requires the RVM backend; current backend is "
                f"'{backend}' (rembg fallback active). Use estimate_mask() "
                "instead, or fix the RVM torch.hub load."
            )
        self.downsample_ratio = downsample_ratio
        self.foreground = None
        self.actual_ratio = downsample_ratio
        self._frame_size = None
        self._rec = [None, None, None, None]
        self._healthy_areas: list[float] = []
        self.recovered_frames = 0

    def reset(self) -> None:
        """Call between unrelated clips so state doesn't leak across them."""
        self._rec = [None, None, None, None]

    def step_guarded(self, frame_path: Path) -> np.ndarray:
        """`step()` plus real recovery from recurrent-state collapse.

        Prefer this over bare `step()` for any real clip. RVM's recurrent
        state can latch into a collapsed configuration and never re-acquire
        the subject, even once the subject is plainly back in frame. Measured
        on the real 240-frame clip in backend/sessions/ee5882ff04f9, where the
        dancer walks out of shot around frame 195 and walks back in a few
        frames later: a plain `step()` pass never recovered, returning under
        25% of the clip's own median matte area for 31 of the frames from
        197-240 (frame 235: 8,875 px) while those SAME frames matted from zero
        state gave 65,082 px, against a healthy clip median of 66,968 px.

        That silently discarded ~11% of usable footage, and because the
        appearance target is premultiplied by this alpha, those frames also
        actively trained the canonical appearance toward black and
        transparent. With this guard the same clip drops to 5 low-area frames,
        which are exactly the frames where the subject genuinely is absent.

        The recovery compares each frame against the clip's own recent
        healthy area; a frame far below it triggers a state reset and a single
        re-matte from zero state, keeping whichever result found more subject.
        A genuinely empty frame returns near-empty both ways and is kept as
        is, which is correct -- and the reset still leaves the state clean for
        when the subject returns. Cost is one extra forward pass only on
        suspicious frames (+6% over a whole real clip).
        """
        alpha = self.step(frame_path)
        area = float(np.count_nonzero(alpha > _AREA_THRESHOLD))
        reference = (
            float(np.median(self._healthy_areas[-_AREA_HISTORY:]))
            if len(self._healthy_areas) >= _AREA_WARMUP
            else 0.0
        )
        collapsed = reference > 0.0 and area < _COLLAPSE_FRACTION * reference
        if collapsed:
            self.reset()
            retry_alpha = self.step(frame_path)
            retry_area = float(np.count_nonzero(retry_alpha > _AREA_THRESHOLD))
            if retry_area > area:
                alpha, area = retry_alpha, retry_area
                self.recovered_frames += 1
        if reference == 0.0 or area >= _COLLAPSE_FRACTION * reference:
            self._healthy_areas.append(area)
        return alpha

    def step(self, frame_path: Path) -> np.ndarray:
        import torch
        with Image.open(frame_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        if self._frame_size != arr.shape[:2]:
            self.reset()
            self._frame_size = arr.shape[:2]
        # Full-body recommendations: 720p .6, 1080p .4, UHD .2.
        # Keeping the recurrent backbone near 768px enables RVM's trained
        # high-resolution guided refinement; ratio=1 bypasses that refiner.
        self.actual_ratio = self.downsample_ratio if self.downsample_ratio is not None else min(1., 768 / max(arr.shape[:2]))
        src = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(_DEVICE)
        with torch.no_grad():
            fgr, pha, *rec = _RVM_MODEL(
                src, *self._rec, downsample_ratio=self.actual_ratio
            )
        self._rec = rec
        self.foreground = fgr[0].permute(1, 2, 0).detach().cpu().numpy()
        return pha[0, 0].detach().cpu().numpy().astype(np.float32)


def estimate_masks_for_clip(frame_paths: list[Path]) -> list[np.ndarray]:
    """Sequence-aware convenience wrapper: real recurrent RVM across a clip,
    with real recovery from recurrent-state collapse.

    Prefer this (or `RVMMatting` directly) over calling `estimate_mask` in a
    per-frame loop once a caller processes a whole clip's frames together --
    it's the difference between RVM's real intended behavior (temporally
    consistent matte) and discarding its recurrent state every frame.

    Real, measured bug this recovers from: RVM's recurrent state can latch
    into a collapsed configuration and never re-acquire the subject, even
    once the subject is plainly back in frame. On the real 240-frame clip in
    backend/sessions/ee5882ff04f9 the dancer walks out of shot around frame
    195-200 and walks back in at ~205, and the plain recurrent pass never
    recovered: 27 of the frames from 211-240 came back under 25% of the
    clip's own median matte area (frame 235: 8,875 px) while the SAME frames
    matted from zero state gave 65,082 px, against a healthy clip median of
    66,968 px. Those frames are fully usable footage, so silently
    under-segmenting them threw away ~11% of the clip and -- because the
    appearance target is premultiplied by this alpha -- actively trained the
    canonical appearance toward black and transparent there.

    The recovery is self-contained: track the clip's own recent healthy area,
    and when a frame comes in far below it, reset the recurrent state and re-
    matte that one frame from zero state, keeping whichever result found more
    subject. A frame where the subject is genuinely absent simply returns a
    near-empty matte both ways and is kept as-is, which is correct -- the
    reset still leaves the state clean for when the subject returns.
    """
    if _get_backend() != "rvm":
        return [estimate_mask(p) for p in frame_paths]

    matter = RVMMatting()
    masks = [matter.step_guarded(p) for p in frame_paths]
    matter.reset()
    return masks


# ---------------------------------------------------------------------------
# Stateless single-frame entry point (kept for signature compatibility)
# ---------------------------------------------------------------------------

def estimate_mask(frame_path: Path) -> np.ndarray:
    """Return a real HxW float32 alpha mask for the subject in `frame_path`.

    Stateless: each call starts from zero recurrent state (RVM backend) or
    runs the fallback ONNX segmenter (rembg backend). For a whole clip,
    prefer `estimate_masks_for_clip` / `RVMMatting` to get RVM's real
    temporal smoothing across frames.
    """
    backend = _get_backend()
    with Image.open(frame_path) as im:
        rgb = im.convert("RGB")

    if backend == "rvm":
        import torch
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        src = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(_DEVICE)
        with torch.no_grad():
            fgr, pha, *_ = _RVM_MODEL(src, None, None, None, None, downsample_ratio=1.0)
        return pha[0, 0].detach().cpu().numpy().astype(np.float32)

    # rembg fallback: returns an RGBA PIL image; alpha channel is the mask.
    from rembg import remove
    out = remove(rgb, session=_REMBG_SESSION)
    alpha = np.asarray(out.convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
    return alpha.astype(np.float32)
