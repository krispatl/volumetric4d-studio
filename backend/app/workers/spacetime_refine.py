"""Budgeted AbsGS-inspired spatial refinement for conditional 4D Gaussians.

Not the stock 3DGS strategy: native temporal parameters, Adam moments, priors,
lineage and flow indices must all follow changes in primitive topology.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn


@torch.no_grad()
def replace_parameters(scene, optimizer, values, parents, children):
    """Keep survivor Adam moments; reset children while retaining optimizer steps."""
    for name, old in list(scene.named_parameters()):
        new = nn.Parameter(values[name])
        old_state = optimizer.state.pop(old, {})
        new_state = {}
        for key, value in old_state.items():
            if torch.is_tensor(value) and value.shape == old.shape:
                remapped = value[parents].clone()
                remapped[children] = 0
                new_state[key] = remapped
            else:
                new_state[key] = value.clone() if torch.is_tensor(value) else value
        for group in optimizer.param_groups:
            group["params"] = [new if p is old else p for p in group["params"]]
        optimizer.state[new] = new_state
        setattr(scene, name, new)


def remap_tracks(tracks, parents, old_count):
    """Transfer each local observed displacement to descendants, dropping pruned IDs."""
    parent_np = parents.detach().cpu().numpy()
    result = {}
    for index, (other, ids, delta, normalizer) in tracks.items():
        lookup = np.full(old_count, -1, dtype=np.int64)
        lookup[ids] = np.arange(len(ids))
        observation = lookup[parent_np]
        selected = np.flatnonzero(observation >= 0)
        result[index] = (other, selected, delta[observation[selected]], normalizer)
    return result


def lineage_color_loss(colors, lineage, initial_count, samples_per_segment):
    sums = colors.new_zeros(initial_count, 3).index_add_(0, lineage, colors)
    counts = colors.new_zeros(initial_count).index_add_(0, lineage, colors.new_ones(len(colors)))
    means = (sums/counts.clamp_min(1)[:, None]).reshape(-1, samples_per_segment, 3)
    valid = counts.reshape(-1, samples_per_segment) > 0
    pairs = valid[1:] & valid[:-1]
    return ((means[1:]-means[:-1]).square().mean(-1)*pairs).sum()/pairs.sum().clamp_min(1)


class AdaptiveRefiner:
    def __init__(self, count, device, max_points, min_radius=6., grad_threshold=.0008,
                 temporal_split=False, duration=1., min_temporal_scale=.12):
        self.device = device
        self.max_points = max_points
        self.min_radius = min_radius
        self.grad_threshold = grad_threshold
        self.temporal_split = temporal_split
        self.duration = duration
        self.min_temporal_scale = min_temporal_scale
        self.reset(count)

    def reset(self, count):
        self.gradient = torch.zeros(count, device=self.device)
        self.observations = torch.zeros(count, device=self.device)
        self.radius = torch.zeros(count, device=self.device)
        self.visibility = torch.zeros(count, device=self.device)

    @torch.no_grad()
    def observe(self, info, time_opacity):
        gradient = getattr(info["means2d"], "absgrad", None)
        if gradient is None:
            raise RuntimeError("Adaptive refinement requires gsplat absolute gradients")
        ids = info["gaussian_ids"].long()
        gradient = gradient.detach().clone()
        gradient[:, 0] *= info["width"]/2
        gradient[:, 1] *= info["height"]/2
        radii = info["radii"]
        if radii.ndim > 1:
            radii = radii.max(-1).values
        valid = (time_opacity[ids] > .05) & (radii > 0) & torch.isfinite(gradient).all(-1)
        ids = ids[valid]
        self.gradient.index_add_(0, ids, gradient[valid].norm(dim=-1))
        self.observations.index_add_(0, ids, torch.ones(len(ids), device=self.device))
        self.radius.scatter_reduce_(0, ids, radii[valid].float(), reduce="amax")
        self.visibility.scatter_reduce_(0, ids, time_opacity[ids], reduce="amax")

    @torch.no_grad()
    def refine(self, scene, optimizer, priors, lineage, tracks):
        count = len(scene.means)
        score = self.gradient/self.observations.clamp_min(1)
        # Temporal inactivity is NOT evidence that a primitive should be deleted.
        prune = (scene.opacity_logits.sigmoid() < .01) & (self.observations >= 3)
        # Never remove the whole representation, even on bad input.
        if int(prune.sum()) > min(count-1, max(1, count//10)):
            prune.zero_()
        candidate = (self.observations >= 3) & (score >= self.grad_threshold) & (self.radius >= self.min_radius) & ~prune
        candidates = candidate.nonzero().flatten()
        budget = min(max(0, self.max_points-count+int(prune.sum())), max(1, count//12))
        if len(candidates) > budget:
            candidates = candidates[torch.topk(score[candidates], budget).indices]
        split = torch.zeros(count, dtype=torch.bool, device=self.device)
        split[candidates] = True
        survivors = (~prune & ~split).nonzero().flatten()
        parents = torch.cat([survivors, candidates, candidates])
        children = torch.arange(len(parents), device=self.device) >= len(survivors)
        n = len(candidates)
        summary = {"before": count, "after": len(parents), "split": n, "pruned": int(prune.sum()),
                   "observed": int((self.observations > 0).sum()),
                   "max_radius_px": float(self.radius.max()), "max_mean_absgrad": float(score.max())}
        if n == 0 and not prune.any():
            self.reset(count)
            return lineage, tracks, summary
        values = {name: p.detach()[parents].clone() for name, p in scene.named_parameters()}
        prior_values = {name: p[parents].clone() for name, p in priors.items()}
        if n:
            # Symmetric split along the principal axis. The mixture's first two
            # spatial moments match its parent: .5^2 + sqrt(.75)^2 = 1.
            scales = scene.log_scales[candidates].exp()
            axis = scales.argmax(-1)
            axis_vector = torch.nn.functional.one_hot(axis, 3).float()
            q = torch.nn.functional.normalize(scene.quaternions[candidates], dim=-1)
            uv = torch.cross(q[:, :3], axis_vector, dim=-1)
            direction = axis_vector + 2*(q[:, 3:]*uv + torch.cross(q[:, :3], uv, dim=-1))
            offset = .5*scales.gather(1, axis[:, None])*direction
            time_scale = scene.log_time_scales[candidates].exp()
            time_center = scene.time_centers[candidates]
            temporal = ((scene.velocities[candidates].norm(dim=-1)*time_scale > .04) &
                        (time_scale > self.min_temporal_scale) & (time_center-.5*time_scale >= 0) &
                        (time_center+.5*time_scale <= self.duration)) if self.temporal_split else torch.zeros(n, dtype=torch.bool, device=self.device)
            # Temporal children initially trace EXACTLY their parent's trajectory.
            # They can subsequently learn different velocities in shorter intervals.
            offset[temporal] = .5*time_scale[temporal, None]*scene.velocities[candidates][temporal]
            delta = torch.cat([-offset, offset])
            values["means"][children] += delta
            prior_values["means"][children] += delta
            scale_delta = math.log(math.sqrt(.75))*axis_vector.repeat(2, 1)
            scale_delta[temporal.repeat(2)] = 0
            values["log_scales"][children] += scale_delta
            prior_values["log_scales"][children] += scale_delta
            temporal_offset = .5*time_scale*temporal
            time_delta = torch.cat([-temporal_offset, temporal_offset])
            values["time_centers"][children] += time_delta
            prior_values["time_centers"][children] += time_delta
            temporal_scale_delta = math.log(math.sqrt(.75))*temporal.repeat(2)
            values["log_time_scales"][children] += temporal_scale_delta
            prior_values["log_time_scales"][children] += temporal_scale_delta
            summary["temporal_split"] = int(temporal.sum())
            # Match combined peak alpha at the parent center (except near-opaque
            # saturation); this is not an exact radiance-field equivalence.
            alpha = scene.opacity_logits[candidates].sigmoid()
            child_alpha = ((1-torch.sqrt(1-alpha))/math.exp(-1/6)).clamp(1e-4, .99)
            values["opacity_logits"][children] = torch.logit(child_alpha).repeat(2)
        replace_parameters(scene, optimizer, values, parents, children)
        priors.clear(); priors.update(prior_values)
        new_tracks = remap_tracks(tracks, parents, count)
        lineage = lineage[parents]
        self.reset(len(parents))
        return lineage, new_tracks, summary


def image_diagnostics(predicted_alpha, target_alpha, radius=2):
    """Fixed-resolution contour and halo metrics, independent of training loss."""
    p = predicted_alpha.detach()[0, ..., 0].cpu().numpy()
    a = target_alpha.detach()[0, ..., 0].cpu().numpy()
    import cv2
    target = (a > .5).astype(np.uint8)
    pred = (p > .5).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    pb = pred-cv2.erode(pred, kernel)
    tb = target-cv2.erode(target, kernel)
    tolerance = np.ones((2*radius+1, 2*radius+1), np.uint8)
    precision = float((pb*cv2.dilate(tb, tolerance)).sum()/max(1, pb.sum()))
    recall = float((tb*cv2.dilate(pb, tolerance)).sum()/max(1, tb.sum()))
    outside = cv2.dilate(target, tolerance) == 0
    return {"boundary_f1_2px": 2*precision*recall/max(1e-8, precision+recall),
            "alpha_spill_per_foreground_pixel": float(p[outside].sum()/max(1, target.sum()))}
