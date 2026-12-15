"""Pose-conditioned dense per-pixel Gaussian avatar builder.

REAL v1/v2/v3 (v3 = "Dense Per-Pixel Splatting", this pass), honestly scoped
— this is explicitly NOT differentiable 3D Gaussian Splatting *optimization*
(that full research effort is tracked separately in research/NOTES.md under
"roadmap"). Exported wire format (FrameSplats/stage_export.py's
"volumetric4d.frames.v2") is UNCHANGED by this pass — only what fills those
same five arrays changed, from a ~4,064-point skeleton-adjacent proxy to a
DENSE_GRID_TARGET_POINTS-point (see that constant) sampling of the actual
segmented person pixels. What this module actually does, every session:

  0. TWO POINT SOURCES, ONE EXPORTED. A rough parametric "topology" body
     proxy (capsule/cylinder tubes between consecutive real pose landmarks,
     a bilinear quad sheet for the torso, point-spheres for the head/hands —
     `_GROUPS`/`_eval_frame_geometry`, mostly unchanged from the prior v1/v2
     passes) is still built and posed every frame, but it is NO LONGER
     exported/rendered directly (see decision #5 below) — it now exists
     purely as an internal real per-frame depth/orientation REFERENCE for
     the dense grid described below. The actually-exported points come from
     a separate, FIXED per-session screen-space grid (`_build_dense_grid`)
     laid out once over the real union of every frame's actual RVM
     foreground-mask extent (`_compute_session_bbox`) — this is what
     guarantees the exported point count N stays CONSTANT across every
     frame of one session (required by the viewer's fixed-size WebGL
     buffer — see stage_export.py) even though the real foreground
     silhouette size varies, frame to frame, as the subject moves.
  1. Per frame, each fixed grid cell is independently tested against that
     frame's REAL RVM alpha matte at its real pixel location: on real
     foreground, it's lit (real color + real position, continuous RVM alpha
     scaled by the detected/held-over confidence); off real foreground, it's
     hidden (opacity 0, position/color/rotation held over from the last
     frame it WAS lit, exactly the same "graceful hold" pattern already
     used for undetected pose frames) — see `_eval_dense_frame`.
  2. Per frame, a lit cell's real 3D position/depth comes from the topology
     proxy in (0): the proxy's own current-frame 2D pixel projection
     (`pixel_all`, the same landmarks_image-based projection this module
     already used for v1/v2 color-sampling) locates the DENSE_K_NEAREST
     nearest topology points to the grid cell's real pixel location, and
     the cell's 3D position is an inverse-distance-weighted blend of those
     neighbours' real per-frame 3D positions. This is the module's chosen
     "unprojection" — a real, per-frame-varying, real-camera-model-free
     substitute for true intrinsics/extrinsics (which aren't available from
     normalized landmarks alone, the same limitation already documented
     below), reusing exactly the depth/position signal the topology proxy
     already computes rather than inventing a second one. Since those k
     candidates are chosen by 2D pixel distance alone, "Fix RGB Alignment"
     (see REAL_INTEGRATION_LOG.md) added a real 3D-coherence guard
     (`DENSE_MAX_3D_NEIGHBOR_M`): a candidate whose own real 3D position is
     farther than that from the single-nearest candidate's real 3D
     position is excluded from the blend — see that constant's own comment
     for the real measured before/after numbers this was tuned against.
  3. Per frame, a lit cell's color is sampled DIRECTLY from that frame's
     real pixels at the cell's real pixel location — not resampled from the
     topology proxy, not blended — this is the actual fidelity win this
     pass exists for (real texture/clothing/hair detail at up to
     DENSE_GRID_TARGET_POINTS points, vs. the topology's coarse per-body-
     part sampling).
  4. Per frame, a lit cell's scale is a small anisotropic surfel sized
     from the real fixed grid spacing (converted pixels->meters via the
     topology proxy's own real per-frame pixel<->world scale that frame),
     so neighbouring grid cells visually tile without gaps at the chosen
     grid resolution. Its two tangent axes use that footprint while the
     borrowed local surface-normal axis is deliberately thinner.
     UNLIKE the v1/v2 topology's own TANGENT_STD_FRAC (tuned for a different
     geometry — along-bone/around-tube ring spacing — and not exported any
     more, see decision #5), the dense grid's own `DENSE_STD_FRAC` is
     derived directly from the frontend shader's real Gaussian falloff math
     (see that constant's own comment) so a point's real *rendered* half-max
     footprint, not merely its std-dev number, lands at half the real grid
     spacing — "Tighten & Maximize Density" pass, see
     REAL_INTEGRATION_LOG.md for the exact before/after numbers this
     replaced. Orientation is a "nice-to-have" real per-frame quaternion
     borrowed from the single nearest topology point (reusing the same
     nearest-neighbour lookup position already needed), rather than a fresh
     anisotropic fit of its own.
  5. DECISION: fully replace the topology proxy as the exported/rendered
     point source (not "topology + dense grid layered"). Rendering the
     coarse capsule/quad/sphere proxy underneath/alongside real per-pixel
     color would either be invisible (dense grid fully occludes it, wasted
     export bytes/compute) or visible as exactly the low-poly-mannequin
     seams this pass exists to remove. The proxy is still fully computed
     every frame — it is simply repurposed as steps 2/4's real depth/
     orientation reference instead of being exported.

REAL, DOCUMENTED LIMITATIONS (read before trusting this as "real 3D"):

  - Single monocular view. This is not real 3D reconstruction. Depth comes
    entirely from MediaPipe's own single-camera depth *estimate*
    (`landmarks_world` z), which MediaPipe itself documents as
    approximate/less reliable than x,y. We use it as-is (it is a real,
    per-frame-varying signal derived from real pixels) but it is a rough
    estimate, not measured depth. The same limitation applies to the v2
    rotations/scales added here: they are real per-frame quantities derived
    from that same estimated depth, not from a multi-view-verified surface.
  - No absolute root translation is tracked. MediaPipe world landmarks are
    hip-*relative* only (they describe body shape, not where the hip is in
    the room), so this avatar's hip is recentered at a fixed point every
    frame. A person walking toward/away from or across the camera will NOT
    show that translation here — only the pose's internal articulation
    (arms/legs/torso moving relative to the hip) is real and tracked. This
    matches the project's "centered near x=0,z=0" viewer convention anyway.
  - The body proxy is capsule/cylinder/sphere primitives, not a learned
    mesh or a real body shape model (no SMPL-X — gated license, see project
    notes) — it will not fit a particular person's real body proportions
    beyond what the landmark positions themselves encode (limb length,
    torso size).
  - Color projection ignores the "depth" component of each point's local
    offset from its bone's centerline (see `_perp_basis_3d`/`_tube_points`):
    a point on the near side vs. far side of e.g. an arm's tube gets the
    SAME 2D pixel, only the in-plane ("side") offset shifts the sampled
    pixel. This is a deliberate, documented approximation — we do not have
    real camera intrinsics/extrinsics (only normalized landmark positions),
    so a full perspective reprojection isn't available, and a depth offset
    of a few centimeters shouldn't move the 2D pixel much anyway for a
    person-scale subject at a few meters.
  - No real self-occlusion / depth-buffer test. A point is colored from
    whatever real pixel its 2D projection lands on IF that pixel is
    foreground per the real mask — it does not check whether some *other*
    body part is actually in front of it in the real image. E.g. a hand
    swung in front of the torso can end up sampling the hand's own correct
    pixel (good) but a point on the far/hidden side of the torso behind
    that hand could still sample the hand's pixel color if it projects
    there (a known cross-contamination limitation of any single-view
    "projected cutout" method — true multi-view disocclusion is exactly the
    Stage B gap already tracked in research/NOTES.md). The dense grid's own
    `DENSE_MAX_3D_NEIGHBOR_M` guard (see decision #2 above / "Fix RGB
    Alignment" in REAL_INTEGRATION_LOG.md) mitigates the *position*-side
    version of this same problem (a cell's 3D placement no longer blends
    across two body parts that only overlap in this frame's 2D projection)
    but does not and cannot fix the *color*-side version described here —
    that would need true multi-view or a real depth buffer, still a Stage B
    gap.
  - The per-point rotation/scale on the (now internal-only) topology proxy
    is a locally-fit oriented disk (2 tangent + 1 normal axis), not a
    globally-consistent thin-plate/surface fit — e.g. at a bone's end cap
    there is no real "next ring" to blend into, so the along-bone tangent
    scale there is derived purely from that bone's own real per-frame
    length, same as every other ring on it.
  - `fit()` recomputes real RVM masks internally by default (see `masks`
    param below) since `stage_preprocess.py` currently only keeps
    `matting.estimate_mask(...).shape` and discards the actual mask array
    before this stage runs — flagged for the Integration phase to instead
    thread real masks from stage_preprocess through stage_reconstruct into
    `fit(masks=...)` to avoid running RVM twice per session. (Now doubly
    important: the dense grid's session bbox needs the real mask ARRAYS,
    not just their shape, for every frame up front.)
  - DENSE GRID-SPECIFIC, this pass: a lit grid cell's 3D position is an
    inverse-distance-weighted blend of its nearest topology-proxy
    neighbours' positions, not a true per-pixel unprojection from real
    camera intrinsics (none available — see the monocular-view limitation
    above). In practice this means a dense cell's position tracks the
    smoothed proxy surface near its real 2D pixel location rather than an
    exact perspective-correct x/y/z for that exact pixel; the color at that
    same cell, by contrast, IS the exact real pixel (step 3) — position
    fidelity and color fidelity are decoupled by design in this pass. The
    k nearest neighbours for that blend are found by 2D pixel distance on
    the CURRENT frame's projection only, which can include a body part
    that merely overlaps the cell in THIS frame's projection (e.g. a raised
    arm passing in front of the torso) while being genuinely far away in
    real 3D — "Fix RGB Alignment" (REAL_INTEGRATION_LOG.md) found this was
    the actual root cause of a real reported "color doesn't track the
    body" bug and added `DENSE_MAX_3D_NEIGHBOR_M` to reject any such
    candidate before blending (see that constant's comment for the real
    measured numbers). This reduces, but — being a single fixed real-3D-
    distance heuristic, not true 3D segmentation — does not perfectly
    eliminate, cross-body-part position contamination.
  - DENSE GRID-SPECIFIC: the k nearest neighbours are chosen with no cap on
    how far the nearest one is allowed to be — "Fix Muddy Color & Depth
    Banding" (REAL_INTEGRATION_LOG.md) found that when real mask-foreground
    extends into a region with NO nearby real topology point at all (this
    project's own real low-light test clip had a real motion-blur/hair
    patch 75-140px from any topology point, vs ~31-33px even at the 99th
    percentile of every other sampled frame), IDW blending against a
    reference that far away doesn't recover a real position — it fabricates
    one, and does so almost identically for a whole contiguous patch of
    different real dense cells (a real measured "position collapse": up to
    330 of one frame's 13,306 real lit cells sharing one exact position).
    Because colour sampling is still the real, independent per-pixel value,
    those collapsed cells carry many real different colours, which the
    renderer's real alpha compositing then blends into a muddy average at
    that one screen location — the actual mechanism behind the reported
    "muddy blob / sparse-looking / banded torso" symptom. `DENSE_MAX_2D_NEIGHBOR_FRAC`
    (a resolution-invariant fraction of the frame diagonal, anchored to
    reproduce the real 45px this was calibrated against at the real
    576x832 frame it was measured on — see "Code Review Fixes" in
    REAL_INTEGRATION_LOG.md) now demotes any cell whose nearest real
    topology point exceeds that distance back to hidden (same real
    hold-previous-frame fallback as an off-mask cell) rather than exporting
    a fabricated position — see that constant's own comment for the real
    measured before/after numbers and the resolution-scaling derivation.
  - DENSE GRID-SPECIFIC: orientation is a real per-frame quaternion but borrowed
    wholesale from the single nearest topology point rather than fit fresh
    to the dense cell's own local neighbourhood. Its magnitude (see
    `DENSE_STD_FRAC`) is tied to the real grid spacing AND to the frontend
    shader's own real Gaussian falloff (half-max radius = half the grid
    spacing), so points tile tightly rather than blur into their neighbours
    — verified quantitatively, not assumed; see REAL_INTEGRATION_LOG.md
    "Tighten & Maximize Density".
  - DENSE GRID-SPECIFIC: no per-cell self-occlusion / depth-buffer test
    either (same limitation as the old topology's color sampling, above) —
    a dense cell samples whatever real pixel its own fixed grid location
    lands on if that pixel is real foreground, regardless of what other
    real body part might be in front of the point IT was assigned 3D
    depth from.

INPUT SHAPE THIS MODULE ACTUALLY EXPECTS (poses):
  `poses[i]` is exactly the dict `pose_smplx.estimate_pose`/
  `estimate_poses_for_clip` returns per frame: keys `detected` (bool),
  `landmarks_world` (33x3 real-world-ish meters, hip-centered, +y DOWN),
  `landmarks_image` (33x4 normalized [0,1] image-space x,y,z,visibility),
  `landmark_names` (33 names, see `pose_smplx.POSE_LANDMARK_NAMES`). This is
  NOT the old `root_translation`/`root_orientation` shape the previous stub
  used — that shape no longer exists anywhere in the real pose worker.

PUBLIC ENTRY POINT: `fit(frame_paths, poses, masks=None) -> list[FrameSplats]`
  — kept positionally compatible with the existing 2-arg call site in
  `stage_reconstruct.py` (`gaussian_avatar.fit(frame_paths, poses)`); the new
  `masks` kwarg is optional so a future Integration pass can supply real
  masks already computed upstream instead of paying for RVM twice.

OUTPUT SHAPE (FrameSplats, v2): `positions`/`colors` unchanged from v1;
`opacities` unchanged from v1; `scales` CHANGES MEANING from v1 (was a
single isotropic radius per point) to a real (N,3) std-dev-per-axis vector;
`rotations` is NEW, a real (N,4) xyzw unit quaternion per point. Applying
`rotations[i]` to the world axes (1,0,0)/(0,1,0)/(0,0,1) gives that point's
three principal axis directions in world space, and `scales[i]` gives the
std-dev along those same three rotated axes, respectively — see
`stage_export.py` for the exact "volumetric4d.frames.v2" wire format this
feeds.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from app.workers import matting
from app.workers.pose_smplx import POSE_LANDMARK_NAMES

logger = logging.getLogger(__name__)

LM = {name: i for i, name in enumerate(POSE_LANDMARK_NAMES)}

# ---------------------------------------------------------------------------
# Viewer coordinate calibration (see module docstring + REAL_INTEGRATION_LOG
# "Avatar Builder" section for the numbers this was checked against).
# MediaPipe world landmarks: +y DOWN, hip-centered, roughly-metric.
# Viewer expects: +y UP, standing figure y roughly in [0, 1.8], centered
# near x=0, z=0 (see frontend/src/viewer/gaussianPlayer.ts camera defaults).
# ---------------------------------------------------------------------------
VIEWER_HIP_HEIGHT_M = 0.9  # approximate real adult hip height off the ground
MASK_FG_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# v2 anisotropic-surfel shaping constants. Each point's real per-frame local
# frame has two "tangent" axes (in-plane with the body's local surface) and
# one "normal" axis (pointing outward, off the surface). The tangent std-devs
# are sized from the real (or, for the fixed-radius sphere clusters,
# canonical) inter-point spacing so neighboring points' ellipses visually
# tile into a continuous sheet; the normal std-dev is deliberately much
# smaller so each point reads as a thin surfel, not a fuzzy ball.
# ---------------------------------------------------------------------------
TANGENT_STD_FRAC = 0.60   # tangent std as a fraction of real inter-point spacing
NORMAL_STD_FRAC = 0.22    # normal std as a fraction of the smaller tangent std
_EPS = 1e-6

# ---------------------------------------------------------------------------
# Dense per-pixel grid sampling ("Dense Per-Pixel Splatting" pass -- see
# REAL_INTEGRATION_LOG.md for the exact measurements these numbers are based
# on). This is now the ONLY point source exported by `fit()`: a FIXED
# screen-space grid of candidate sample points, laid out once per session
# over the real, per-session union of every frame's actual RVM foreground
# mask extent. Each frame, each grid cell independently either lands on
# real foreground (real sampled pixel colour + a real per-frame 3D position
# derived from the topology proxy below) or doesn't (opacity=0, hidden) --
# so the exported point COUNT never changes even though the real foreground
# silhouette size varies, frame to frame, exactly like the existing
# undetected-frame opacity pattern already used elsewhere in this module.
# ---------------------------------------------------------------------------
DENSE_GRID_TARGET_POINTS = 100000  # see log "Tighten & Maximize Density" for the measured size/time tradeoff
DENSE_BBOX_PAD_FRAC = 0.10        # pad the real per-session foreground bbox by 10% on each side
DENSE_K_NEAREST = 4               # topology neighbours used for real per-frame position interpolation
DENSE_IDW_EPS_PX = 1.0            # avoid a divide-by-zero when a grid cell lands exactly on a topology pixel

# ---------------------------------------------------------------------------
# Cross-body-part IDW guard ("Fix RGB Alignment" pass -- see
# REAL_INTEGRATION_LOG.md). The k-nearest topology neighbours above are
# chosen purely by 2D PIXEL distance on that frame's own projection. Real
# measurement (see log) found that in ~8-10% of a frame's real lit dense
# cells, those k pixel-nearest neighbours actually span TWO DIFFERENT
# topology groups (e.g. "torso"+"left_thigh", "head"+"right_upper_arm") --
# some of those are a real, anatomically-continuous joint (elbow/knee/
# shoulder, where two groups meet and SHOULD blend), but many are two
# body parts that only happen to overlap in this frame's 2D projection
# (a raised arm passing in front of the torso, a bent knee near the hip)
# while being genuinely far apart in real 3D. Blending a cell's position
# across the latter case produces a real, wrong, "floating between two
# unrelated body parts" 3D position for a cell whose COLOR is correct --
# exactly the reported "shape is human but the color doesn't track the
# body" symptom. Measured real separation (see log): a real cross-group
# neighbour pair's own 3D distance (in the SAME viewer-space metres
# `topo_positions_viewer` is already in) averages ~0.10m for a genuine
# adjacent joint (p90 0.16m) vs ~0.22m for a same-frame-projection-only
# "bogus" pair (p10 0.13m) -- overlapping distributions, but a real,
# measured gap. DENSE_MAX_3D_NEIGHBOR_M=0.15 was chosen from that real
# sweep (see log for the full table) as the point keeping the large
# majority of genuine joint blends (86%) while rejecting the large
# majority of bogus cross-projection blends (83%) -- not a perfect
# separator (none exists without true 3D segmentation), but a real,
# measured, substantial improvement over not checking real 3D proximity
# at all (the prior behaviour: blend unconditionally on 2D pixel distance
# alone, regardless of real 3D coherence).
DENSE_MAX_3D_NEIGHBOR_M = 0.15

# ---------------------------------------------------------------------------
# "No plausible depth reference nearby" 2D gate ("Fix Muddy Color & Depth
# Banding" pass -- see REAL_INTEGRATION_LOG.md). Real-frame diagnosis of a
# reported muddy/sparse/banded low-light session (0736002671b8) traced the
# actual root cause to real per-frame RVM foreground extending into a
# region (a motion-blurred limb/hair patch in this specific clip) with NO
# nearby real topology-proxy point at all -- the nearest candidate for
# those cells was measured at 75-140px away (576x832 frame), whereas every
# OTHER sampled frame's cells topped out around 31-33px even at their own
# 99th percentile. Blending against a reference that far away doesn't
# recover a real position, it fabricates one: because 1/dist IDW weighting
# barely changes over a few real dense-grid pixels once every candidate is
# that far away, a whole contiguous patch of real, DIFFERENT dense cells
# collapses onto (real, measured) near-identical positions -- one single
# busiest position was shared by 330 of one frame's 13,306 real lit cells.
# Since colour sampling (the next step) is a real, independent, per-pixel
# operation, those collapsed-position cells still carry many real
# DIFFERENT colours -- when the renderer's real back-to-front alpha
# compositing stacks many differently-coloured, sub-1.0-opacity splats at
# the same (collapsed) real screen location, the result is a real, measured
# muddy colour average there, while the true silhouette elsewhere is left
# comparatively sparse because that many dense cells' "point budget" was
# spent on duplicate positions instead of spreading across the body -- and,
# viewed obliquely, those same collapsed-position clusters read as real
# banding. Real measured fix effect (one representative frame): capping the
# single-nearest-neighbour distance at 45px (that pass's original fixed
# constant, since resolution-scaled -- see DENSE_MAX_2D_NEIGHBOR_FRAC's own
# comment and "Code Review Fixes" in REAL_INTEGRATION_LOG.md) cuts the
# real duplicate-position fraction roughly in half (27.96% -> 17.52%) and
# the single busiest collapsed-position cluster by ~80% (330 -> 68 cells) --
# see the log for the full real before/after numbers and the percentile
# sweep this threshold was chosen from (a real, clear gap between ~31-55px
# and ~76-141px, not an arbitrary round number). Cells whose nearest real
# topology reference exceeds this are demoted back to hidden (opacity=0,
# hold the previous frame's real position/colour/rotation) -- the SAME
# real "no trustworthy signal this frame" fallback already used for
# off-mask cells, never a fabricated position.
#
# RESOLUTION SCALING ("Code Review Fixes" pass -- see REAL_INTEGRATION_LOG.md):
# the 45px figure above was measured against ONE specific real clip's frame
# resolution (576x832 -- the session this was tuned on). This app's real
# capture path is not fixed at that resolution (the webcam capture UI,
# frontend/src/pages/Capture.tsx, records at up to 1920x1080), and a bare
# pixel count means a very different real FRACTION of the frame at a
# different resolution -- e.g. 45px is ~5.9% of a 768px-tall frame but only
# ~2.3% of a 1080px-tall one, so the same absolute threshold would silently
# reject far more real cells (mistaking real, merely-more-numerous nearby
# topology points for "no depth reference nearby") at higher resolution, or
# accept implausibly distant ones at lower resolution. Fixed by expressing
# the threshold as a FRACTION of the frame diagonal (resolution-invariant)
# instead of a bare pixel count, anchored so it reproduces exactly 45px at
# the real 576x832 frame this was calibrated against:
#   diag(576, 832)   = sqrt(576^2 + 832^2)     = 1011.9288... px
#   DENSE_MAX_2D_NEIGHBOR_FRAC = 45.0 / 1011.9288...  = 0.0444695...
# Applied per-frame in `_eval_dense_frame` as
# `DENSE_MAX_2D_NEIGHBOR_FRAC * hypot(width, height)`, which reproduces the
# exact same 45.00px at the anchor resolution and scales consistently at
# others -- real numbers this produces (verified in the standalone
# resolution-consistency test, see log):
#   576 x  832 (anchor)  -> 45.00px  (diag 1011.93px)
#   1280 x  720          -> 65.31px  (diag 1468.61px)
#   1920 x 1080          -> 97.96px  (diag 2202.91px)
_DENSE_2D_NEIGHBOR_ANCHOR_W = 576
_DENSE_2D_NEIGHBOR_ANCHOR_H = 832
_DENSE_2D_NEIGHBOR_ANCHOR_PX = 45.0
DENSE_MAX_2D_NEIGHBOR_FRAC = _DENSE_2D_NEIGHBOR_ANCHOR_PX / math.hypot(
    _DENSE_2D_NEIGHBOR_ANCHOR_W, _DENSE_2D_NEIGHBOR_ANCHOR_H
)

# ---------------------------------------------------------------------------
# Dense-grid disk sizing ("Tighten & Maximize Density" pass) -- tied to the
# ACTUAL rendered footprint the frontend shader produces for a given std-dev,
# not a blindly-reused constant from a different geometry.
#
# frontend/src/viewer/gaussianPlayer.ts's fragment shader renders each point
# as a real 2D Gaussian in screen space: alpha(d) = exp(-0.5*(d/sigma)^2) *
# opacity, where d is the pixel distance from the point's projected center
# and sigma is a front-facing surfel's tangent-axis `scale`. Two real facts
# about that falloff matter for choosing
# `scale`, both derived directly from that shader's own math, not assumed:
#   - HALF-MAX radius (alpha has fallen to 50% of its peak) is at
#     d = sigma * sqrt(2*ln(2)) ~= 1.1774*sigma -- the standard FWHM
#     relation for a Gaussian, i.e. this is where a point visually "ends"
#     to the eye.
#   - The shader's own alpha<1/255 DISCARD cutoff (`if (alpha < 0.0039)
#     discard;`) lands at d ~= 3.2*sigma (solving exp(-0.5*d^2)*opacity =
#     1/255 for opacity in {0.6, 0.9}, the module's two real opacity values)
#     -- i.e. a point's real drawn footprint extends over 3x further than
#     its own std-dev, not merely "sigma pixels wide".
#
# The PRIOR version of this constant reused TANGENT_STD_FRAC=0.60 (tuned for
# a completely different geometry -- along-bone/around-tube RING spacing on
# the topology proxy, which is not even exported any more, see decision #5
# in the module docstring) for the dense grid's disk radius too, with no
# check against the shader above. That made each dense point's half-max
# radius ~= 1.1774*0.60 = 0.706x the real grid spacing, i.e. NEIGHBOURING
# points' half-max edges overlapped by roughly 1.4x the spacing between
# them -- exactly the "blurry/hazy" look this pass fixes, not a tight tile.
#
# DENSE_STD_FRAC is chosen instead so a point's own HALF-MAX radius equals
# HALF the real fixed grid spacing -- i.e. two orthogonally-adjacent grid
# points' half-max edges just meet at the midpoint between them, matching
# the task's own quantitative check ("radius on the order of half the grid
# cell spacing, not multiples of it"):
#   0.5 * grid_spacing = 1.1774 * sigma  =>  sigma = grid_spacing / (2 * 1.1774)
DENSE_STD_FRAC = 0.5 / math.sqrt(2.0 * math.log(2.0))  # == ~0.4247

# "Code Review Fixes" pass: the dense_std clamp below ([1e-4, 0.25]) exists
# to bound a genuinely-wrong upstream scale (e.g. a degenerate m_per_px)
# rather than to silently paper over it. The clamp itself was never the bug
# -- but a clamp that actually changes the value is real evidence something
# upstream (grid spacing, or the per-frame m_per_px estimate) produced an
# implausible number, and that was previously invisible. Logged once per
# session (this flag is reset at the top of `fit()`), not per frame, so a
# genuinely bad session surfaces in logs without spamming one line per
# frame for an entire clip.
_DENSE_STD_CLAMP_LOGGED = False


@dataclass
class FrameSplats:
    positions: np.ndarray   # (N, 3) float32
    colors: np.ndarray      # (N, 3) float32, 0..1
    rotations: np.ndarray   # (N, 4) float32, unit quaternion xyzw
    scales: np.ndarray      # (N, 3) float32, std-dev along the point's own rotated axis 0/1/2
    opacities: np.ndarray   # (N,) float32, 0..1


# ---------------------------------------------------------------------------
# Small vector-math helpers (all real, no learned model here — this stage is
# geometry + real-pixel sampling, not a network).
# ---------------------------------------------------------------------------

def _perp_basis_3d(t3: np.ndarray, eps: float = 1e-6):
    """Two unit vectors perpendicular to t3 (and to each other)."""
    n = np.linalg.norm(t3)
    t3u = t3 / n if n > eps else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(t3u, ref))) > 0.97:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    n1 = np.cross(t3u, ref)
    n1 = n1 / max(float(np.linalg.norm(n1)), eps)
    n2 = np.cross(t3u, n1)
    n2 = n2 / max(float(np.linalg.norm(n2)), eps)
    return n1.astype(np.float32), n2.astype(np.float32)


def _perp_2d(v2: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = float(np.linalg.norm(v2))
    if n < eps:
        return np.array([1.0, 0.0], dtype=np.float32)
    u = v2 / n
    return np.array([-u[1], u[0]], dtype=np.float32)


def _fibonacci_sphere(n: int) -> np.ndarray:
    """n deterministic, evenly-spaced unit vectors on a sphere. Frame-
    independent — this is precomputed once as part of the fixed canonical
    point layout, not derived from any input data."""
    i = np.arange(n, dtype=np.float64)
    phi = np.arccos(1.0 - 2.0 * (i + 0.5) / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _normalize_rows(v: np.ndarray, fallback: np.ndarray, eps: float = _EPS) -> np.ndarray:
    """Row-wise normalize an (n,3) array; rows shorter than eps get `fallback`
    (a single (3,) unit vector) instead of blowing up to inf/NaN."""
    n = np.linalg.norm(v, axis=-1)
    safe = np.maximum(n, eps)
    out = v / safe[:, None]
    bad = n < eps
    if np.any(bad):
        out[bad] = fallback
    return out


def _mat_cols_to_quat(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Vectorized, numerically-robust rotation-matrix -> quaternion.

    c0, c1, c2 are (n,3) arrays: the columns of a proper (orthonormal,
    right-handed, det=+1) rotation matrix per point — i.e. c0/c1/c2 ARE the
    point's three principal axis directions in world space. Returns (n,4)
    unit quaternions in xyzw order such that applying quat[i] to the world
    axes (1,0,0)/(0,1,0)/(0,0,1) reproduces c0[i]/c1[i]/c2[i] — exactly the
    contract `stage_export.py`'s "volumetric4d.frames.v2" format documents.
    Standard branch-on-largest-term algorithm (e.g. Shepperd's method),
    vectorized over all n points/branches at once via np.where.
    """
    r00, r10, r20 = c0[..., 0], c0[..., 1], c0[..., 2]
    r01, r11, r21 = c1[..., 0], c1[..., 1], c1[..., 2]
    r02, r12, r22 = c2[..., 0], c2[..., 1], c2[..., 2]
    trace = r00 + r11 + r22

    def s_sqrt(v):
        return np.sqrt(np.clip(v, 1e-12, None))

    # Branch A: trace positive (most common — no reorientation near 180deg).
    ta = s_sqrt(trace + 1.0)
    wa = 0.5 * ta
    sa = 0.5 / ta
    xa = (r21 - r12) * sa
    ya = (r02 - r20) * sa
    za = (r10 - r01) * sa

    # Branch B: r00 the largest diagonal term.
    tb = s_sqrt(1.0 + r00 - r11 - r22)
    xb = 0.5 * tb
    sb = 0.5 / tb
    yb = (r01 + r10) * sb
    zb = (r02 + r20) * sb
    wb = (r21 - r12) * sb

    # Branch C: r11 the largest diagonal term.
    tc = s_sqrt(1.0 + r11 - r00 - r22)
    yc = 0.5 * tc
    sc = 0.5 / tc
    xc = (r01 + r10) * sc
    zc = (r12 + r21) * sc
    wc = (r02 - r20) * sc

    # Branch D: r22 the largest diagonal term.
    td = s_sqrt(1.0 + r22 - r00 - r11)
    zd = 0.5 * td
    sd = 0.5 / td
    xd = (r02 + r20) * sd
    yd = (r12 + r21) * sd
    wd = (r10 - r01) * sd

    case_a = trace > 0
    case_b = (~case_a) & (r00 >= r11) & (r00 >= r22)
    case_c = (~case_a) & (~case_b) & (r11 >= r22)
    case_d = ~(case_a | case_b | case_c)

    x = np.where(case_a, xa, np.where(case_b, xb, np.where(case_c, xc, xd)))
    y = np.where(case_a, ya, np.where(case_b, yb, np.where(case_c, yc, yd)))
    z = np.where(case_a, za, np.where(case_b, zb, np.where(case_c, zc, zd)))
    w = np.where(case_a, wa, np.where(case_b, wb, np.where(case_c, wc, wd)))

    q = np.stack([x, y, z, w], axis=-1).astype(np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-8, 1.0, norm)
    return q / norm


def _tube_points(a3, b3, a2, b2, t_flat, theta_flat, radius_flat, n_along, n_around):
    """Real per-frame tube-surface points for one bone segment (a->b), plus
    the point's real per-frame oriented-surfel axes/scale:
      axis0 (along the bone, tangent)   -- large ("tiles" with the next ring)
      axis1 (around the tube, tangent)  -- large ("tiles" with its neighbors)
      axis2 (outward radial, normal)    -- small (thin surfel, not a tube of fuzz)
    """
    tvec3 = b3 - a3
    l3 = float(np.linalg.norm(tvec3))
    t3u = tvec3 / l3 if l3 > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    n1, n2 = _perp_basis_3d(t3u)

    tvec2 = b2 - a2
    l2 = float(np.linalg.norm(tvec2))
    p2 = _perp_2d(tvec2)
    px_per_m = (l2 / l3) if l3 > 1e-6 else 300.0  # degenerate-segment fallback

    cos_t = np.cos(theta_flat)
    sin_t = np.sin(theta_flat)
    cr = radius_flat * cos_t
    sr = radius_flat * sin_t
    n_pts = t_flat.shape[0]
    world = (
        a3[None, :]
        + t_flat[:, None] * tvec3[None, :]
        + cr[:, None] * n1[None, :]
        + sr[:, None] * n2[None, :]
    )
    pixel = a2[None, :] + t_flat[:, None] * tvec2[None, :] + (px_per_m * cr)[:, None] * p2[None, :]

    axis2 = cos_t[:, None] * n1[None, :] + sin_t[:, None] * n2[None, :]  # outward radial, unit
    axis0 = np.broadcast_to(t3u, (n_pts, 3))                              # along the bone, unit
    axis1 = np.cross(axis2, axis0)                                        # circumferential, unit (right-handed)

    along_spacing = l3 / max(n_along - 1, 1)
    circ_spacing = (2.0 * np.pi * radius_flat) / max(n_around, 1)
    s0 = np.full(n_pts, TANGENT_STD_FRAC * along_spacing, dtype=np.float32)
    s1 = (TANGENT_STD_FRAC * circ_spacing).astype(np.float32)
    s2 = (NORMAL_STD_FRAC * np.minimum(s0, s1)).astype(np.float32)
    scale = np.stack([s0, s1, s2], axis=1)

    return (
        world.astype(np.float32), pixel.astype(np.float32),
        axis0.astype(np.float32), axis1.astype(np.float32), axis2.astype(np.float32),
        scale.astype(np.float32),
    )


def _quad_points(a3, b3, c3, d3, a2, b2, c2, d2, u_flat, v_flat, layer_flat, nu, nv):
    """Real per-frame bilinear-quad points (torso sheet), a->b->c->d in
    winding order (shoulders on top edge, hips on bottom edge). `layer_flat`
    offsets each point along the quad's own normal to give the torso some
    front/back thickness (depth-like, so intentionally NOT reflected in the
    2D pixel projection — see module docstring). Also returns the real
    per-frame oriented-surfel axes/scale for each point:
      axis0 (along quad u, tangent)  -- large
      axis1 (along quad v, tangent)  -- large
      axis2 (sheet normal)           -- small (thin torso sheet, not a slab of fuzz)
    """
    top3 = a3[None, :] * (1 - u_flat)[:, None] + b3[None, :] * u_flat[:, None]
    bot3 = d3[None, :] * (1 - u_flat)[:, None] + c3[None, :] * u_flat[:, None]
    base3 = top3 * (1 - v_flat)[:, None] + bot3 * v_flat[:, None]

    top2 = a2[None, :] * (1 - u_flat)[:, None] + b2[None, :] * u_flat[:, None]
    bot2 = d2[None, :] * (1 - u_flat)[:, None] + c2[None, :] * u_flat[:, None]
    base2 = top2 * (1 - v_flat)[:, None] + bot2 * v_flat[:, None]

    normal = np.cross(b3 - a3, d3 - a3)
    nlen = float(np.linalg.norm(normal))
    normal = normal / nlen if nlen > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

    world = base3 + layer_flat[:, None] * normal[None, :]
    pixel = base2  # depth-like offset intentionally ignored for 2D sampling

    n_pts = u_flat.shape[0]
    normal_b = np.broadcast_to(normal, (n_pts, 3))

    # d(base3)/du (real per-frame derivative of the bilinear surface w.r.t u)
    du_vec = (b3 - a3)[None, :] + v_flat[:, None] * ((c3 - d3) - (b3 - a3))[None, :]
    # d(base3)/dv == bot3 - top3 (already have both)
    dv_vec = bot3 - top3

    du_len = np.linalg.norm(du_vec, axis=1)
    dv_len = np.linalg.norm(dv_vec, axis=1)

    axis0_raw = _normalize_rows(du_vec, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    # orthogonalize against the sheet normal, then re-normalize
    axis0_raw = axis0_raw - (np.sum(axis0_raw * normal_b, axis=1))[:, None] * normal_b
    axis0 = _normalize_rows(axis0_raw, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    axis1 = np.cross(normal_b, axis0)  # unit, orthogonal to both (right-handed)

    step_u = 1.0 / max(nu - 1, 1)
    step_v = 1.0 / max(nv - 1, 1)
    s0 = (TANGENT_STD_FRAC * du_len * step_u).astype(np.float32)
    s1 = (TANGENT_STD_FRAC * dv_len * step_v).astype(np.float32)
    s2 = (NORMAL_STD_FRAC * np.minimum(s0, s1)).astype(np.float32)
    scale = np.stack([s0, s1, s2], axis=1)

    return (
        world.astype(np.float32), pixel.astype(np.float32),
        axis0.astype(np.float32), axis1.astype(np.float32), normal_b.astype(np.float32),
        scale.astype(np.float32),
    )


def _sphere_points(center3, center2, e1, e2, e3, f1, f2, units, radius, px_per_m):
    """Real per-frame sphere-cluster points (head / hand), given a 3-axis
    world basis (e1,e2,e3) and its corresponding 2-axis image basis (f1,f2 —
    the depth-like e3 axis has no 2D counterpart, ignored for pixels). Also
    returns the real per-frame oriented-surfel axes for each point:
      axis0, axis1 (tangent to the sphere at that point) -- large
      axis2 (outward radial)                             -- small (thin
        surfel tangent to the head/hand's real surface, not a fuzzy ball)
    Scale magnitude for sphere clusters is derived from the *canonical*
    (fixed radius, fixed point count) inter-point spacing rather than
    per-frame data, since the sphere's radius/count never change frame to
    frame — only its real per-frame orientation (via e1/e2/e3) does.
    """
    a, b, c = units[:, 0:1], units[:, 1:2], units[:, 2:3]
    offset = a * e1[None, :] + b * e2[None, :] + c * e3[None, :]  # unit (n,3)
    world = center3[None, :] + radius * offset
    pixel = center2[None, :] + px_per_m * radius * (a * f1[None, :] + b * f2[None, :])

    n_pts = units.shape[0]
    axis2 = offset  # already unit: the outward radial direction at that point

    ref1 = np.broadcast_to(e2, (n_pts, 3))
    d1 = np.sum(ref1 * axis2, axis=1)
    axis0_raw = ref1 - d1[:, None] * axis2
    axis0_len = np.linalg.norm(axis0_raw, axis=1)
    # near the two "poles" aligned with e2, fall back to e1 as the reference
    degenerate = axis0_len < 0.15
    if np.any(degenerate):
        ref2 = np.broadcast_to(e1, (n_pts, 3))
        d2 = np.sum(ref2 * axis2, axis=1)
        axis0_raw2 = ref2 - d2[:, None] * axis2
        axis0_raw = np.where(degenerate[:, None], axis0_raw2, axis0_raw)
    axis0 = _normalize_rows(axis0_raw, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    axis1 = np.cross(axis2, axis0)  # unit, orthogonal (right-handed)

    return (
        world.astype(np.float32), pixel.astype(np.float32),
        axis0.astype(np.float32), axis1.astype(np.float32), axis2.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Canonical (frame-independent) point layout — built once at import time.
# This is what guarantees a CONSTANT point count N across every frame.
#
# Density: increased from the v1 layout's 724 total points to _N_TOTAL below
# (see REAL_INTEGRATION_LOG.md "Real Splatting -- Backend" for the exact
# number chosen and the real speed/size measurements that number is based
# on) by raising the ring/segment counts of the same generators (more
# rings/segments per tube, a finer torso grid, denser sphere clusters) —
# no new point-generation kind was introduced.
# ---------------------------------------------------------------------------

_BONE_DEFS = [
    # (name, landmark_a, landmark_b, n_along, n_around, radius_at_a, radius_at_b)
    ("left_upper_arm", "left_shoulder", "left_elbow", 20, 14, 0.065, 0.050),
    ("left_forearm", "left_elbow", "left_wrist", 20, 14, 0.050, 0.035),
    ("right_upper_arm", "right_shoulder", "right_elbow", 20, 14, 0.065, 0.050),
    ("right_forearm", "right_elbow", "right_wrist", 20, 14, 0.050, 0.035),
    ("left_thigh", "left_hip", "left_knee", 24, 14, 0.095, 0.070),
    ("left_shin", "left_knee", "left_ankle", 24, 14, 0.070, 0.050),
    ("right_thigh", "right_hip", "right_knee", 24, 14, 0.095, 0.070),
    ("right_shin", "right_knee", "right_ankle", 24, 14, 0.070, 0.050),
    ("left_foot", "left_ankle", "left_foot_index", 12, 10, 0.050, 0.035),
    ("right_foot", "right_ankle", "right_foot_index", 12, 10, 0.050, 0.035),
]
_HEAD_N = 200
_HEAD_RADIUS = 0.085
_HAND_N = 100
_HAND_RADIUS = 0.038
_TORSO_NU, _TORSO_NV = 24, 20
_TORSO_HALF_THICKNESS = 0.045


def _build_bone_spec(n_along, n_around, r0, r1):
    t_lin = np.linspace(0.0, 1.0, n_along, dtype=np.float32)
    th_lin = np.linspace(0.0, 2 * np.pi, n_around, endpoint=False, dtype=np.float32)
    t_grid, th_grid = np.meshgrid(t_lin, th_lin, indexing="ij")
    t_flat = t_grid.reshape(-1)
    theta_flat = th_grid.reshape(-1)
    radius_flat = (r0 + (r1 - r0) * t_flat).astype(np.float32)
    return t_flat, theta_flat, radius_flat


def _build_torso_spec():
    u_lin = np.linspace(0.0, 1.0, _TORSO_NU, dtype=np.float32)
    v_lin = np.linspace(0.0, 1.0, _TORSO_NV, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u_lin, v_lin, indexing="ij")
    u_flat = u_grid.reshape(-1)
    v_flat = v_grid.reshape(-1)
    # two layers (front/back) for a bit of torso volume
    u2 = np.concatenate([u_flat, u_flat])
    v2 = np.concatenate([v_flat, v_flat])
    layer = np.concatenate([
        np.full(u_flat.shape, _TORSO_HALF_THICKNESS, dtype=np.float32),
        np.full(u_flat.shape, -_TORSO_HALF_THICKNESS, dtype=np.float32),
    ])
    return u2, v2, layer


# Build the ordered list of canonical groups. Each entry carries everything
# needed to evaluate its real per-frame positions/pixels/axes/scale.
_GROUPS: list[dict] = []


def _register(name, kind, n_points, **spec):
    _GROUPS.append({"name": name, "kind": kind, "n": n_points, **spec})


def _sphere_canonical_std(radius: float, n: int) -> tuple[float, float]:
    """Canonical tangent/normal std-dev for a fixed-radius, fixed-count
    fibonacci-sphere point cluster (head/hand): nearest-neighbor spacing on
    a fibonacci sphere of N points and radius R is ~= R*sqrt(4*pi/N)."""
    spacing = radius * np.sqrt(4.0 * np.pi / max(n, 1))
    tangent_std = TANGENT_STD_FRAC * spacing
    normal_std = NORMAL_STD_FRAC * tangent_std
    return float(tangent_std), float(normal_std)


# Head (sphere around nose/eyes/ears)
_head_tstd, _head_nstd = _sphere_canonical_std(_HEAD_RADIUS, _HEAD_N)
_register(
    "head", "head_sphere", _HEAD_N,
    units=_fibonacci_sphere(_HEAD_N), sphere_radius=_HEAD_RADIUS,
    tangent_std=_head_tstd, normal_std=_head_nstd,
)

# Torso (bilinear quad sheet, shoulders->hips)
_torso_u, _torso_v, _torso_layer = _build_torso_spec()
_register(
    "torso", "torso_quad", len(_torso_u),
    u=_torso_u, v=_torso_v, layer=_torso_layer, nu=_TORSO_NU, nv=_TORSO_NV,
)

# Bones (arms/legs/feet)
for _name, _la, _lb, _na, _nr, _r0, _r1 in _BONE_DEFS:
    _t, _th, _rad = _build_bone_spec(_na, _nr, _r0, _r1)
    _register(
        _name, "bone", len(_t),
        t=_t, theta=_th, radius_arr=_rad, la=_la, lb=_lb, n_along=_na, n_around=_nr,
    )

# Hands (small sphere near wrist, blended toward fingertips)
_hand_tstd, _hand_nstd = _sphere_canonical_std(_HAND_RADIUS, _HAND_N)
for _side in ("left", "right"):
    _register(
        f"{_side}_hand", "hand_sphere", _HAND_N,
        units=_fibonacci_sphere(_HAND_N), sphere_radius=_HAND_RADIUS, side=_side,
        tangent_std=_hand_tstd, normal_std=_hand_nstd,
    )

_N_TOTAL = sum(g["n"] for g in _GROUPS)

# name -> (start, end) index range into the flattened (N,...) arrays, useful
# for tests/debugging and for any downstream caller that wants to isolate a
# body part.
POINT_GROUPS: dict[str, tuple[int, int]] = {}
_off = 0
for _g in _GROUPS:
    POINT_GROUPS[_g["name"]] = (_off, _off + _g["n"])
    _off += _g["n"]


# ---------------------------------------------------------------------------
# Per-frame evaluation
# ---------------------------------------------------------------------------

def _world_to_viewer(world_xyz: np.ndarray) -> np.ndarray:
    """MediaPipe world (+y down, hip-centered, ~meters) -> viewer space
    (+y up, ground~0, standing figure roughly y in [0,1.8]). See module
    docstring for the calibration/limitations. Rotations are direction-only
    (no translation), so the same axis flip (negate y, negate z) is applied
    to rotation basis vectors via `_flip_axes_to_viewer` below."""
    x = world_xyz[..., 0]
    y = VIEWER_HIP_HEIGHT_M - world_xyz[..., 1]
    z = -world_xyz[..., 2]
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _flip_axes_to_viewer(axis_xyz: np.ndarray) -> np.ndarray:
    """Apply the same MediaPipe-world -> viewer-space handedness flip used
    for positions (negate y, negate z) to a *direction* vector (no
    translation term applies to a direction). Used on every rotation basis
    axis so the exported quaternions are expressed in the same viewer space
    as `positions`, not MediaPipe's raw coordinate frame."""
    x = axis_xyz[..., 0]
    y = -axis_xyz[..., 1]
    z = -axis_xyz[..., 2]
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _eval_frame_geometry(pose: dict, width: int, height: int):
    """Return (world_all (N,3) mediapipe-space, pixel_all (N,2) pixel coords,
    axis0_all/axis1_all/axis2_all (N,3) mediapipe-space unit axes,
    scale_all (N,3) std-dev per axis) for one frame's real pose landmarks."""
    world_lm = np.asarray(pose["landmarks_world"], dtype=np.float32)  # (33,3)
    image_lm = np.asarray(pose["landmarks_image"], dtype=np.float32)  # (33,4)
    pixel_lm = image_lm[:, :2] * np.array([width, height], dtype=np.float32)

    world_chunks, pixel_chunks = [], []
    axis0_chunks, axis1_chunks, axis2_chunks, scale_chunks = [], [], [], []
    for g in _GROUPS:
        if g["kind"] == "bone":
            a_idx, b_idx = LM[g["la"]], LM[g["lb"]]
            w, p, ax0, ax1, ax2, sc = _tube_points(
                world_lm[a_idx], world_lm[b_idx], pixel_lm[a_idx], pixel_lm[b_idx],
                g["t"], g["theta"], g["radius_arr"], g["n_along"], g["n_around"],
            )
        elif g["kind"] == "torso_quad":
            ls, rs, rh, lh = LM["left_shoulder"], LM["right_shoulder"], LM["right_hip"], LM["left_hip"]
            w, p, ax0, ax1, ax2, sc = _quad_points(
                world_lm[ls], world_lm[rs], world_lm[rh], world_lm[lh],
                pixel_lm[ls], pixel_lm[rs], pixel_lm[rh], pixel_lm[lh],
                g["u"], g["v"], g["layer"], g["nu"], g["nv"],
            )
        elif g["kind"] == "head_sphere":
            idxs = [LM["nose"], LM["left_eye"], LM["right_eye"], LM["left_ear"], LM["right_ear"]]
            center3 = world_lm[idxs].mean(axis=0)
            center2 = pixel_lm[idxs].mean(axis=0)
            le, re, nose = LM["left_ear"], LM["right_ear"], LM["nose"]
            side3 = world_lm[re] - world_lm[le]
            side3n = float(np.linalg.norm(side3))
            side3u = side3 / side3n if side3n > 1e-6 else np.array([1, 0, 0], dtype=np.float32)
            fwd3 = world_lm[nose] - center3
            # The raw ear axis and nose direction are not guaranteed to be
            # perpendicular. _sphere_points assumes an orthonormal basis;
            # without Gram-Schmidt the nominal unit sphere stretches and its
            # derived surfel frames cease to be proper rotations.
            fwd3 = fwd3 - float(np.dot(fwd3, side3u)) * side3u
            fwd3n = float(np.linalg.norm(fwd3))
            if fwd3n > 1e-6:
                fwd3u = fwd3 / fwd3n
            else:
                fwd3u, _ = _perp_basis_3d(side3u)
            up3 = np.cross(side3u, fwd3u)
            up3n = float(np.linalg.norm(up3))
            up3u = up3 / up3n if up3n > 1e-6 else np.array([0, 1, 0], dtype=np.float32)
            # Recompute the third axis from the first two to remove residual
            # floating-point skew and keep all three axes unit/orthogonal.
            fwd3u = np.cross(up3u, side3u)
            side2 = pixel_lm[re] - pixel_lm[le]
            side2n = float(np.linalg.norm(side2))
            side2u = side2 / side2n if side2n > 1e-6 else np.array([1, 0], dtype=np.float32)
            up2u = np.array([0.0, -1.0], dtype=np.float32)  # image "up" == -y (approximation, see docstring)
            px_per_m = (side2n / side3n) if side3n > 1e-6 else 300.0
            w, p, ax0, ax1, ax2 = _sphere_points(center3, center2, side3u, up3u, fwd3u, side2u, up2u,
                                                  g["units"], g["sphere_radius"], px_per_m)
            sc = np.column_stack([
                np.full(g["n"], g["tangent_std"], dtype=np.float32),
                np.full(g["n"], g["tangent_std"], dtype=np.float32),
                np.full(g["n"], g["normal_std"], dtype=np.float32),
            ])
        elif g["kind"] == "hand_sphere":
            side = g["side"]
            wrist_i, index_i, pinky_i, thumb_i = (
                LM[f"{side}_wrist"], LM[f"{side}_index"], LM[f"{side}_pinky"], LM[f"{side}_thumb"]
            )
            finger3 = world_lm[[index_i, pinky_i, thumb_i]].mean(axis=0)
            finger2 = pixel_lm[[index_i, pinky_i, thumb_i]].mean(axis=0)
            center3 = 0.4 * world_lm[wrist_i] + 0.6 * finger3
            center2 = 0.4 * pixel_lm[wrist_i] + 0.6 * finger2
            tangent3 = finger3 - world_lm[wrist_i]
            n1, n2 = _perp_basis_3d(tangent3)
            t3n = float(np.linalg.norm(tangent3))
            tangent3u = tangent3 / t3n if t3n > 1e-6 else np.array([0, 1, 0], dtype=np.float32)
            tangent2 = finger2 - pixel_lm[wrist_i]
            t2n = float(np.linalg.norm(tangent2))
            tangent2u = tangent2 / t2n if t2n > 1e-6 else np.array([0, 1], dtype=np.float32)
            perp2 = _perp_2d(tangent2)
            px_per_m = (t2n / t3n) if t3n > 1e-6 else 300.0
            w, p, ax0, ax1, ax2 = _sphere_points(center3, center2, n1, tangent3u, n2, perp2, tangent2u,
                                                  g["units"], g["sphere_radius"], px_per_m)
            sc = np.column_stack([
                np.full(g["n"], g["tangent_std"], dtype=np.float32),
                np.full(g["n"], g["tangent_std"], dtype=np.float32),
                np.full(g["n"], g["normal_std"], dtype=np.float32),
            ])
        else:
            raise ValueError(f"unknown group kind {g['kind']}")
        world_chunks.append(w)
        pixel_chunks.append(p)
        axis0_chunks.append(ax0)
        axis1_chunks.append(ax1)
        axis2_chunks.append(ax2)
        scale_chunks.append(sc)

    return (
        np.concatenate(world_chunks, axis=0),
        np.concatenate(pixel_chunks, axis=0),
        np.concatenate(axis0_chunks, axis=0),
        np.concatenate(axis1_chunks, axis=0),
        np.concatenate(axis2_chunks, axis=0),
        np.concatenate(scale_chunks, axis=0),
    )


def _compute_session_bbox(
    masks: list[np.ndarray], threshold: float = MASK_FG_THRESHOLD, pad_frac: float = DENSE_BBOX_PAD_FRAC,
) -> tuple[float, float, float, float]:
    """Real per-session normalized foreground bbox (u_min, u_max, v_min,
    v_max): the union, across EVERY real per-frame RVM mask, of where the
    person actually appears in-frame this clip, padded by `pad_frac` on
    each side. Computed for real from the actual masks (not assumed) so
    the fixed dense grid built from this bbox (`_build_dense_grid`)
    comfortably covers the subject across the whole clip's real range of
    motion/framing -- exactly the Fixed-N requirement's own wording."""
    u_min = u_max = v_min = v_max = None
    for mask in masks:
        h, w = mask.shape
        ys, xs = np.nonzero(mask > threshold)
        if ys.size == 0:
            continue
        fu0, fu1 = float(xs.min()) / w, float(xs.max()) / w
        fv0, fv1 = float(ys.min()) / h, float(ys.max()) / h
        if u_min is None:
            u_min, u_max, v_min, v_max = fu0, fu1, fv0, fv1
        else:
            u_min, u_max = min(u_min, fu0), max(u_max, fu1)
            v_min, v_max = min(v_min, fv0), max(v_max, fv1)
    if u_min is None:
        # Fully degenerate session -- no real foreground in ANY frame. Fall
        # back to the whole frame so the fixed grid still exists (every
        # cell will simply be opacity=0 every frame -- an honest "nothing
        # detected" export, not a crash or a fabricated bbox).
        return 0.0, 1.0, 0.0, 1.0
    du = (u_max - u_min) * pad_frac
    dv = (v_max - v_min) * pad_frac
    return (
        max(0.0, u_min - du), min(1.0, u_max + du),
        max(0.0, v_min - dv), min(1.0, v_max + dv),
    )


def _build_dense_grid(
    bbox: tuple[float, float, float, float], ref_w: int, ref_h: int, target_points: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Lay out a FIXED grid of candidate sample points, once per session, in
    normalized image-plane coordinates covering `bbox` (see
    `_compute_session_bbox`). `ref_w`/`ref_h` (a representative real frame's
    pixel dimensions -- constant for one session/source video) are used
    only to pick a grid aspect ratio that matches the real bbox's pixel
    aspect ratio, so cells tile roughly square instead of stretched.
    Returns (u_flat, v_flat, grid_w, grid_h) -- grid_w*grid_h is the
    session's constant point count N."""
    u_min, u_max, v_min, v_max = bbox
    u_span = max(u_max - u_min, 1e-6)
    v_span = max(v_max - v_min, 1e-6)
    px_span = u_span * ref_w
    py_span = v_span * ref_h
    aspect = px_span / max(py_span, 1e-6)  # real bbox width/height ratio, in pixels
    grid_h = max(2, int(round((target_points / max(aspect, 1e-6)) ** 0.5)))
    grid_w = max(2, int(round(target_points / grid_h)))
    u_lin = np.linspace(u_min, u_max, grid_w, dtype=np.float64)
    v_lin = np.linspace(v_min, v_max, grid_h, dtype=np.float64)
    uu, vv = np.meshgrid(u_lin, v_lin, indexing="xy")
    return uu.reshape(-1).astype(np.float32), vv.reshape(-1).astype(np.float32), grid_w, grid_h


def _eval_dense_frame(
    u_flat: np.ndarray, v_flat: np.ndarray, width: int, height: int,
    mask: np.ndarray, frame_rgb: np.ndarray,
    topo_pixel: np.ndarray, topo_positions_viewer: np.ndarray, topo_quat: np.ndarray,
    prev_positions: np.ndarray | None, prev_colors: np.ndarray | None, prev_rotations: np.ndarray | None,
    grid_spacing_u: float, grid_spacing_v: float, detected: bool,
    prev_m_per_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Real per-frame evaluation of every fixed dense-grid cell:

      - Foreground test: the real per-frame RVM mask at that cell's real
        pixel location (step 1's "either lands on real foreground ... or
        doesn't").
      - Colour (step 3): directly the real frame pixel at that location --
        NOT resampled from the topology proxy.
      - Position/depth (step 2): the real per-frame topology proxy
        (`topo_pixel`/`topo_positions_viewer`, from `_eval_frame_geometry` +
        `_world_to_viewer`, already posed and projected this frame) gives
        the nearest-neighbour(s) in 2D pixel space; the grid cell's 3D
        position is an inverse-distance-weighted blend of those neighbours'
        REAL per-frame 3D positions -- i.e. "unproject using the depth (and
        local position) of the nearest points on the posed proxy", the
        simplest camera-model-free way to do this without real intrinsics
        (documented simplification, see module docstring).
      - Orientation (step 4, "nice to have"): the single nearest topology
        point's real per-frame quaternion is reused directly (cheap: it's
        the same nearest-neighbour index the position IDW already looked
        up). The two tangent scales come from the real fixed grid spacing
        converted to meters via the topology's own real per-frame
        pixel<->world scale; the normal scale is thinner so the Gaussian is
        a real oriented surfel rather than an orientation-insensitive sphere.
      - Cells NOT on real foreground this frame: opacity=0 (hidden, exactly
        like the existing undetected-frame pattern) and hold the previous
        frame's real position/colour/rotation so no NaN/garbage is ever
        exported for a momentarily-hidden cell.

    `prev_m_per_px`: the real meters-per-pixel scale held over from the
    last frame that actually computed one (see the "hold last good value"
    fallback below and REAL_INTEGRATION_LOG.md "Code Review Fixes" for why
    this replaced a hardcoded 1.0 default). Returns the (possibly just-held)
    m_per_px used this frame as its 6th element, so `fit()` can carry it
    into the next frame's call.
    """
    n = u_flat.shape[0]
    px = np.clip(u_flat * width, 0.0, width - 1.0)
    py = np.clip(v_flat * height, 0.0, height - 1.0)
    xi = np.round(px).astype(np.int32)
    yi = np.round(py).astype(np.int32)
    fg = mask[yi, xi] > MASK_FG_THRESHOLD

    colors = np.empty((n, 3), dtype=np.float32)
    positions = np.empty((n, 3), dtype=np.float32)
    rotations = np.empty((n, 4), dtype=np.float32)
    opacities = np.zeros(n, dtype=np.float32)

    # "Code Review Fixes" pass: this used to be a hardcoded `1.0`, applied
    # whenever no cell was trustworthy this frame (so the real per-frame
    # py_range/wy_range computation below never ran) -- a fixed 1.0 m/px is
    # an arbitrary, frame-content-independent guess that has no reason to
    # match this session's actual real scale. Hold the last frame's real
    # computed value instead (same "hold the last good value" pattern
    # already used for positions/colors/rotations above/below) -- the
    # existing [1e-4, 0.25] clamp on the resulting dense_std already bounds
    # how far wrong a stale-but-real value can push the on-screen disk size,
    # so this is a correctness/consistency improvement (real value instead
    # of an arbitrary constant), not a fix for a previously-unbounded case.
    m_per_px = prev_m_per_px if prev_m_per_px is not None else 1.0

    # `trustworthy` starts as a copy of the real mask-foreground test and
    # gets individual cells demoted to False below if their nearest real
    # topology reference turns out to be implausibly far in 2D pixel terms
    # (see DENSE_MAX_2D_NEIGHBOR_FRAC's comment) -- i.e. real mask-foreground
    # is necessary but not sufficient for a cell to get a real position
    # this frame; it also needs a real, nearby depth reference to trust.
    trustworthy = fg.copy()

    if fg.any():
        k = min(DENSE_K_NEAREST, topo_pixel.shape[0])
        tree = cKDTree(topo_pixel)
        query = np.stack([px[fg], py[fg]], axis=1)
        dist, idx = tree.query(query, k=k, workers=-1)
        if k == 1:
            dist = dist[:, None]
            idx = idx[:, None]

        # Real "no plausible depth reference nearby" gate (see
        # DENSE_MAX_2D_NEIGHBOR_FRAC's own comment for the real measured
        # evidence this was tuned from): a real mask-foreground cell whose
        # SINGLE nearest topology point is farther than this in 2D pixel
        # distance has no trustworthy real depth signal at all this frame
        # -- blending against a reference that far away doesn't recover a
        # real position, it fabricates one (this is the real, measured
        # mechanism behind session 0736002671b8's reported muddy/sparse/
        # banded look -- see REAL_INTEGRATION_LOG.md "Fix Muddy Color &
        # Depth Banding"). Demote those specific cells back to hidden
        # (same real "hold previous frame" fallback already used for
        # off-mask cells) instead of exporting a fabricated position.
        # Resolution-invariant threshold: DENSE_MAX_2D_NEIGHBOR_FRAC is a
        # fraction of the frame diagonal, anchored so it reproduces exactly
        # the real 45px this was calibrated against at the real 576x832
        # frame it was measured on -- see DENSE_MAX_2D_NEIGHBOR_FRAC's own
        # comment for the derivation and real numbers at other resolutions.
        max_2d_neighbor_px = DENSE_MAX_2D_NEIGHBOR_FRAC * math.hypot(width, height)
        fg_idx = np.flatnonzero(fg)
        too_far = dist[:, 0] > max_2d_neighbor_px
        if np.any(too_far):
            trustworthy[fg_idx[too_far]] = False
            dist = dist[~too_far]
            idx = idx[~too_far]

    if trustworthy.any():
        colors[trustworthy] = frame_rgb[yi[trustworthy], xi[trustworthy]]
        # Preserve RVM's continuous alpha instead of flattening every kept
        # pixel to one constant opacity. This retains soft hair, cloth, and
        # motion-blur transitions and makes the exported Gaussian opacity
        # correspond to the measured foreground confidence.
        peak_opacity = 0.95 if detected else 0.6
        opacities[trustworthy] = np.clip(
            mask[yi[trustworthy], xi[trustworthy]], 0.0, 1.0
        ) * peak_opacity

        neighbor_pos = topo_positions_viewer[idx]

        # Real cross-body-part guard (see DENSE_MAX_3D_NEIGHBOR_M's comment
        # above): the k neighbours above were chosen by 2D pixel distance
        # only, which can span two body parts that merely overlap in THIS
        # frame's 2D projection (e.g. an arm passing in front of the
        # torso) while being genuinely far apart in real 3D. Discard any
        # candidate whose own real 3D position is farther than
        # DENSE_MAX_3D_NEIGHBOR_M from the single-nearest neighbour's real
        # 3D position before blending, so a cell's position is an IDW
        # blend of one spatially-coherent real surface, not an average
        # across two unrelated ones. The nearest neighbour itself is
        # always kept, so there is always at least one valid weight.
        pos_gap_m = np.linalg.norm(neighbor_pos - neighbor_pos[:, 0:1, :], axis=-1)
        coherent = pos_gap_m <= DENSE_MAX_3D_NEIGHBOR_M
        coherent[:, 0] = True

        weights = 1.0 / np.maximum(dist, DENSE_IDW_EPS_PX)
        weights = np.where(coherent, weights, 0.0)
        weights /= weights.sum(axis=1, keepdims=True)
        positions[trustworthy] = np.sum(neighbor_pos * weights[:, :, None], axis=1).astype(np.float32)
        rotations[trustworthy] = topo_quat[idx[:, 0]]  # single-nearest-neighbour real orientation, reused as-is
        # q and -q encode the same rotation, but keeping adjacent frames in
        # the same quaternion hemisphere avoids discontinuities for consumers
        # that interpolate rotations or inspect temporal derivatives.
        if prev_rotations is not None:
            q = rotations[trustworthy]
            prev_q = prev_rotations[trustworthy]
            flip = np.sum(q * prev_q, axis=1) < 0.0
            q[flip] *= -1.0
            rotations[trustworthy] = q

        # Real per-frame meters-per-pixel scale, from the topology proxy's
        # own current body extent (viewer-space y-range) vs. its own pixel
        # y-range this frame -- used only to size the dense disks below,
        # never for position (position comes from the IDW blend above).
        topo_py = topo_pixel[:, 1]
        py_range = float(topo_py.max() - topo_py.min())
        wy_range = float(topo_positions_viewer[:, 1].max() - topo_positions_viewer[:, 1].min())
        if py_range > 1e-3:
            m_per_px = wy_range / py_range

    hidden = ~trustworthy
    if hidden.any():
        if prev_positions is not None:
            positions[hidden] = prev_positions[hidden]
            colors[hidden] = prev_colors[hidden]
            rotations[hidden] = prev_rotations[hidden]
        else:
            # Session's first-ever evaluated frame, and this cell has never
            # been real foreground yet: an honest, non-fabricated default
            # (whole-body centroid / whole-frame average pixel), matching
            # the same "no valid points yet" fallback the module already
            # used before this pass.
            positions[hidden] = topo_positions_viewer.mean(axis=0)
            colors[hidden] = frame_rgb.reshape(-1, 3).mean(axis=0)
            rotations[hidden] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    grid_spacing_px = 0.5 * (grid_spacing_u * width + grid_spacing_v * height)
    dense_std_raw = DENSE_STD_FRAC * grid_spacing_px * m_per_px
    dense_std = float(np.clip(dense_std_raw, 1e-4, 0.25))

    # "Code Review Fixes" pass: the clamp above exists to bound a genuinely
    # wrong upstream scale, but until now it did so silently -- if the real
    # pre-clip value was ever actually outside [1e-4, 0.25], that's real
    # evidence something upstream (grid spacing, or a stale/degenerate
    # m_per_px) produced an implausible number, and nobody would know. Log
    # it once per session (module-level flag, reset at the top of `fit()`),
    # not once per frame, to surface a genuinely bad session without
    # spamming a line per frame for an entire clip.
    global _DENSE_STD_CLAMP_LOGGED
    if not _DENSE_STD_CLAMP_LOGGED and dense_std_raw != dense_std:
        logger.warning(
            "gaussian_avatar: dense_std clamp changed a real computed value "
            "(%.6g -> %.6g, clamp=[1e-4, 0.25]); this indicates an implausible "
            "upstream scale (grid spacing or m_per_px) at least once this "
            "session -- further occurrences this session are not logged.",
            dense_std_raw, dense_std,
        )
        _DENSE_STD_CLAMP_LOGGED = True

    scales = np.empty((n, 3), dtype=np.float32)
    scales[:, 0:2] = dense_std
    scales[:, 2] = max(1e-5, NORMAL_STD_FRAC * dense_std)

    return positions.astype(np.float32), colors.astype(np.float32), rotations, opacities, scales, m_per_px


def fit(frame_paths: list[Path], poses: list[dict], masks: list[np.ndarray] | None = None) -> list[FrameSplats]:
    """Produce one FrameSplats per input frame. See module docstring for the
    approach, the exact `poses[i]` shape expected, and the documented
    limitations. `masks[i]` (HxW float32, 0..1 foreground alpha, matching
    `matting.estimate_mask`'s output) is optional — if omitted, real masks
    are computed here via `matting.estimate_masks_for_clip` (see docstring
    note on the current duplicate-compute vs. stage_preprocess.py).

    CAUTION calling with masks=None: this constructs an RVM matting model
    inside a process that has typically already constructed a MediaPipe
    PoseTracker to produce `poses` -- adversarial verification found that
    exact ordering (MediaPipe first, RVM/torch-CUDA second) can hang the
    process indefinitely on this machine. The real pipeline avoids this by
    always passing real `masks` through from stage_preprocess.py (which
    constructs RVM before MediaPipe); prefer doing the same in any new
    caller rather than relying on this fallback."""
    if not frame_paths:
        raise ValueError("frame_paths must contain at least one frame")
    if len(poses) != len(frame_paths):
        raise ValueError(
            f"frame/pose count mismatch: {len(frame_paths)} frames, {len(poses)} poses"
        )

    if masks is None:
        masks = matting.estimate_masks_for_clip(frame_paths)
    if len(masks) != len(frame_paths):
        raise ValueError(
            f"frame/mask count mismatch: {len(frame_paths)} frames, {len(masks)} masks"
        )
    for i, mask in enumerate(masks):
        if np.asarray(mask).ndim != 2:
            raise ValueError(f"mask[{i}] must be a 2D alpha array")
        if not np.isfinite(mask).all():
            raise ValueError(f"mask[{i}] contains NaN or infinite values")

    # Reset the "already logged this session" clamp-observability flag (see
    # DENSE_STD_FRAC's neighboring comment / _eval_dense_frame) -- each real
    # call to fit() processes one session, so a fresh session should get its
    # own one-time warning if the dense_std clamp actually fires in it.
    global _DENSE_STD_CLAMP_LOGGED
    _DENSE_STD_CLAMP_LOGGED = False

    # --- Fixed, session-wide dense grid layout (computed ONCE, from the
    # real per-frame masks, before touching any per-frame geometry) -- see
    # `_compute_session_bbox`/`_build_dense_grid` and the module docstring's
    # "Dense Per-Pixel Splatting" section. ref_w/ref_h: real per-session
    # mask resolution (RVM's own real per-frame masks are confirmed
    # identical-shape across one clip -- see REAL_INTEGRATION_LOG.md's
    # "Environment & Matting" phase), used only to pick the grid's aspect
    # ratio.
    ref_h, ref_w = masks[0].shape
    session_bbox = _compute_session_bbox(masks)
    u_flat, v_flat, grid_w, grid_h = _build_dense_grid(session_bbox, ref_w, ref_h, DENSE_GRID_TARGET_POINTS)
    n_dense = grid_w * grid_h
    grid_spacing_u = (session_bbox[1] - session_bbox[0]) / max(grid_w - 1, 1)
    grid_spacing_v = (session_bbox[3] - session_bbox[2]) / max(grid_h - 1, 1)

    frames: list[FrameSplats] = []
    prev_positions: np.ndarray | None = None
    prev_colors: np.ndarray | None = None
    prev_rotations: np.ndarray | None = None
    prev_m_per_px: float | None = None

    for frame_path, pose, mask in zip(frame_paths, poses, masks):
        with Image.open(frame_path) as im:
            im = im.convert("RGB")
            width, height = im.size
            frame_rgb = np.asarray(im, dtype=np.float32) / 255.0

        if mask.shape != frame_rgb.shape[:2]:
            mask = np.asarray(
                Image.fromarray((mask * 255).astype(np.uint8)).resize((width, height)),
                dtype=np.float32,
            ) / 255.0

        # Real per-frame skeleton-topology PROXY -- no longer exported
        # directly (see module docstring, decision #5: it looked like a
        # low-poly mannequin on its own). Still built and posed every frame
        # because the dense grid above needs it as its only source of real
        # depth/3D position and (for the orientation nice-to-have) real
        # per-point surface orientation -- exactly per the task's own
        # reasoning for keeping it as an internal reference.
        world_all, pixel_all, axis0_all, axis1_all, axis2_all, _scale_all = _eval_frame_geometry(pose, width, height)
        topo_positions_viewer = _world_to_viewer(world_all)
        topo_quat = _mat_cols_to_quat(
            _flip_axes_to_viewer(axis0_all), _flip_axes_to_viewer(axis1_all), _flip_axes_to_viewer(axis2_all),
        )

        detected = bool(pose.get("detected", True))
        positions, colors, rotations, opacities, scales, m_per_px = _eval_dense_frame(
            u_flat, v_flat, width, height, mask, frame_rgb,
            pixel_all, topo_positions_viewer, topo_quat,
            prev_positions, prev_colors, prev_rotations,
            grid_spacing_u, grid_spacing_v, detected,
            prev_m_per_px,
        )
        prev_positions, prev_colors, prev_rotations = positions, colors, rotations
        prev_m_per_px = m_per_px

        frames.append(FrameSplats(
            positions=positions,
            colors=colors,
            rotations=rotations,
            scales=scales,
            opacities=opacities,
        ))

    # "Code Review Fixes" pass: this was a bare `assert`, which `python -O`
    # strips out entirely -- silently disabling the one check that verifies
    # this module's core contract (constant N across every frame of a
    # session). Same exact check, as a real, non-strippable exception.
    if not all(f.positions.shape[0] == n_dense for f in frames):
        raise RuntimeError("dense grid point count must be constant")
    return frames


# ---------------------------------------------------------------------------
# Standalone test: real frames + real poses/masks -> real, per-frame dense-
# grid stats (constant N, real coverage vs. the real mask, real per-cell
# position/color variation), plus a real stage_export.py-equivalent file
# size/timing measurement. See REAL_INTEGRATION_LOG.md's "Dense Per-Pixel
# Splatting" section for the actual numbers this produced.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import asyncio
    import shutil
    import sys
    import tempfile
    import time

    from app.pipeline import stage_export
    from app.workers import pose_smplx

    frames_dir = Path(
        sys.argv[1] if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent.parent / "sessions" / "4f8d1bdfb85d" / "frames"
    )
    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        raise SystemExit(f"No frames found in {frames_dir}")

    print(f"DENSE_GRID_TARGET_POINTS = {DENSE_GRID_TARGET_POINTS}")
    print(f"(internal topology proxy, depth/orientation reference only, N = {_N_TOTAL})\n")

    print(f"Running real pose estimation over {len(frame_paths)} frames ...")
    t0 = time.time()
    poses = pose_smplx.estimate_poses_for_clip(frame_paths)
    t_pose = time.time() - t0
    print(f"  pose: {t_pose:.2f}s\n")

    print("Running real matting over the same frames ...")
    t0 = time.time()
    masks = matting.estimate_masks_for_clip(frame_paths)
    t_matting = time.time() - t0
    print(f"  matting: {t_matting:.2f}s\n")

    # Real session-wide bbox/grid, exactly as fit() computes it, printed
    # here up front for visibility into what fit() derived from the masks.
    bbox = _compute_session_bbox(masks)
    ref_h, ref_w = masks[0].shape
    u_flat, v_flat, grid_w, grid_h = _build_dense_grid(bbox, ref_w, ref_h, DENSE_GRID_TARGET_POINTS)
    print(f"Real per-session foreground bbox (padded): u=[{bbox[0]:.3f},{bbox[1]:.3f}] "
          f"v=[{bbox[2]:.3f},{bbox[3]:.3f}]")
    print(f"Dense grid: {grid_w} x {grid_h} = {grid_w * grid_h} points (constant N for this session)\n")

    print("Running fit() (real geometry + real dense per-pixel color/position) ...")
    t0 = time.time()
    result = fit(frame_paths, poses, masks=masks)
    t_fit = time.time() - t0
    print(f"  fit: {t_fit:.2f}s for {len(result)} frames ({len(result) / t_fit:.1f} fps)\n")

    n_per_frame = {f.positions.shape[0] for f in result}
    print(f"N per frame across all {len(result)} frames: {n_per_frame} (must be a single constant value)")

    # Real coverage: fraction of the fixed dense grid actually lit (real
    # foreground this frame) vs. the real matting mask's own coverage
    # fraction, per frame -- the concrete "how much more of the person's
    # real silhouette is now covered by real sampled points" evidence.
    lit_frac = np.array([float((f.opacities > 0).mean()) for f in result])
    mask_frac = np.array([float((m > MASK_FG_THRESHOLD).mean()) for m in masks])
    print(f"\nReal dense-grid lit fraction per frame: mean={lit_frac.mean():.4f} "
          f"min={lit_frac.min():.4f} max={lit_frac.max():.4f}")
    print(f"Real matting mask fg fraction per frame (whole-frame denominator): "
          f"mean={mask_frac.mean():.4f} min={mask_frac.min():.4f} max={mask_frac.max():.4f}")
    lit_points = int(round(lit_frac.mean() * (grid_w * grid_h)))
    print(f"Mean real lit points per frame: ~{lit_points} of {grid_w * grid_h} "
          f"({lit_frac.mean() * 100:.1f}% of the fixed grid)\n")

    # Sanity checks: no NaNs, quaternions are real unit quaternions, and a
    # handful of individual dense-cell trajectories genuinely vary
    # frame-to-frame (real motion/content, not a frozen/canned export).
    any_nan = any(
        np.isnan(f.positions).any() or np.isnan(f.colors).any() or np.isnan(f.rotations).any()
        for f in result
    )
    print(f"any NaN anywhere in positions/colors/rotations: {any_nan}")
    all_q = np.concatenate([f.rotations for f in result], axis=0)
    qn = np.linalg.norm(all_q, axis=1)
    print(f"quaternion norm range across all points/frames: [{qn.min():.5f}, {qn.max():.5f}] (should be ~1.0)")

    sample_idx = [0, (grid_w * grid_h) // 4, (grid_w * grid_h) // 2, (3 * grid_w * grid_h) // 4, grid_w * grid_h - 1]
    print("\nReal per-point trajectory samples (position std/range over all frames):")
    for i in sample_idx:
        pos_i = np.stack([f.positions[i] for f in result], axis=0)
        col_i = np.stack([f.colors[i] for f in result], axis=0)
        print(
            f"  point[{i:6d}] pos std=({pos_i.std(0)[0]:.4f},{pos_i.std(0)[1]:.4f},{pos_i.std(0)[2]:.4f}) "
            f"range=({pos_i.max(0)[0]-pos_i.min(0)[0]:.4f},{pos_i.max(0)[1]-pos_i.min(0)[1]:.4f},"
            f"{pos_i.max(0)[2]-pos_i.min(0)[2]:.4f})  color std=({col_i.std(0)[0]:.4f},"
            f"{col_i.std(0)[1]:.4f},{col_i.std(0)[2]:.4f})"
        )

    all_y = np.concatenate([f.positions[:, 1] for f in result])
    print(f"\nWhole-avatar y range across all frames: [{all_y.min():.3f}, {all_y.max():.3f}] "
          f"(viewer expects roughly [0, 1.8])")

    # Real export size/time, via the actual stage_export.py encoder (not a
    # size estimate) -- written to a scratch dir, measured, then deleted.
    tmp_dir = Path(tempfile.mkdtemp(prefix="gaussian_avatar_dense_test_"))
    try:
        t0 = time.time()
        out_path = asyncio.run(stage_export.run(result, tmp_dir, fps=12, on_progress=lambda p, m: asyncio.sleep(0)))
        t_export = time.time() - t0
        size_bytes = out_path.stat().st_size
        print(f"\nReal stage_export.run() output: {out_path.name}, {size_bytes:,} bytes "
              f"({size_bytes / 1e6:.2f} MB) in {t_export:.2f}s for {len(result)} frames")
        print(f"\nTOTAL real wall time (pose+matting+fit+export) for {len(result)} frames: "
              f"{t_pose + t_matting + t_fit + t_export:.2f}s")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
