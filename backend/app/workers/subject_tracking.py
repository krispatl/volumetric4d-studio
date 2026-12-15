"""Selected-person association and conservative instance-gated video matting.

No face recognition: identity continuity uses image-space pose and foreground
color. Ambiguous crossings/lost tracks fail closed, never silently switch people.
MediaPipe masks identify an instance; RVM supplies the fine alpha/foreground.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.workers import pose_smplx as pose


class SubjectLostError(ValueError):
    pass


def appearance(rgb, mask):
    small = cv2.resize(rgb, (160, 160))
    support = (cv2.resize(mask, (160, 160)) > .7).astype(np.uint8)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], support, [12, 8], [0, 180, 0, 256]).ravel()
    return hist / max(float(hist.sum()), 1.)


def choose_subject(landmarks, masks, point, previous=None, previous_appearance=None, colors=None, previous_mask=None):
    if not landmarks:
        raise SubjectLostError("The selected performer is not visible. Trim to a range where they remain visible.")
    scores = []
    for index, (lm, mask) in enumerate(zip(landmarks, masks, strict=True)):
        if previous is None:
            h, w = mask.shape
            x, y = min(w-1, int(point["x"]*w)), min(h-1, int(point["y"]*h))
            scores.append(1 - float(mask[y, x]))
        else:
            ids = np.array([0, 11, 12, 23, 24])
            good = (lm[ids, 3] > .4) & (previous[ids, 3] > .4)
            if good.sum() < 2:
                scores.append(10.)
                continue
            scale = max(.12, float(np.linalg.norm(previous[11, :2]-previous[23, :2])))
            distance = float(np.median(np.linalg.norm(lm[ids[good], :2]-previous[ids[good], :2], axis=1))) / scale
            color_distance = 0. if colors is None else 1 - float(np.minimum(previous_appearance, colors[index]).sum())
            if previous_mask is not None:
                a = cv2.resize(mask, (128, 128)) > .5
                b = cv2.resize(previous_mask, (128, 128)) > .5
                iou = float((a & b).sum()) / max(1, int((a | b).sum()))
                # Turning dancers can have a landmark jump despite a continuous
                # instance silhouette. Use both signals, not detector index.
                scores.append(.5*distance + .4*(1-iou) + .35*color_distance)
            else:
                scores.append(distance + .35 * color_distance)
    order = np.argsort(scores)
    best = int(order[0])
    limit = .65 if previous is None else .8
    if scores[best] > limit or (len(order) > 1 and scores[order[1]]-scores[best] < .12):
        raise SubjectLostError(f"Subject selection is ambiguous or tracking was lost (association costs: {[round(s, 3) for s in scores]}). Choose the torso of one clearly separated person and a shorter range.")
    return best, float(scores[best])


def isolate_alpha(alpha, selected, others=()):
    """A soft safety envelope, not a hard silhouette erosion or a body mesh."""
    if not np.isfinite(alpha).all() or not np.isfinite(selected).all():
        raise ValueError("Matting produced non-finite values")
    h, w = alpha.shape
    selected = cv2.resize(selected.astype(np.float32), (w, h))
    radius = max(2, min(16, round(max(h, w) * .004)))
    support = (selected > .1).astype(np.uint8)
    if not support.any():
        raise SubjectLostError("No reliable instance mask for the selected performer")
    envelope = cv2.dilate(support, np.ones((2*radius+1, 2*radius+1), np.uint8)).astype(np.float32)
    envelope = cv2.GaussianBlur(envelope, (0, 0), max(1, radius/3))
    for other in others:
        other = cv2.resize(other.astype(np.float32), (w, h))
        envelope[(other > .65) & (other > selected + .2)] = 0
    result = np.clip(alpha * envelope, 0, 1)
    core = selected > .7
    if core.sum() < 20 or float(result[core].mean()) < .35:
        raise SubjectLostError("Foreground matting disagrees with the selected person. Try better lighting or a clearer range.")
    return result


class SubjectTracker:
    def __init__(self, point):
        from mediapipe.tasks.python import vision
        self.landmarker = pose._make_landmarker(vision.RunningMode.VIDEO, num_poses=4, segmentation=True)
        self.point = point
        self.previous = None
        self.color = None
        self.previous_mask = None
        self.last_timestamp = -1
        self.fallback = None
        self.missing = 0

    def step(self, path: Path, timestamp_ms: int):
        import mediapipe as mp
        with Image.open(path) as source:
            rgb = np.asarray(source.convert("RGB"))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        timestamp_ms = max(self.last_timestamp + 1, timestamp_ms)
        self.last_timestamp = timestamp_ms
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        for attempt in range(2):
            landmarks = [np.array([[p.x, p.y, p.z, p.visibility] for p in person], dtype=np.float32)
                         for person in result.pose_landmarks]
            masks = [np.asarray(m.numpy_view()).squeeze().copy() for m in (result.segmentation_masks or [])]
            if len(masks) != len(landmarks):
                raise SubjectLostError("The pose model did not return instance masks")
            colors = [appearance(rgb, mask) for mask in masks]
            try:
                chosen, score = choose_subject(landmarks, masks, self.point, self.previous, self.color, colors, self.previous_mask)
                self.missing = 0
                break
            except SubjectLostError as exc:
                if attempt == 0:
                    from mediapipe.tasks.python import vision
                    if self.fallback is None:
                        self.fallback = pose._make_landmarker(vision.RunningMode.IMAGE, num_poses=4, segmentation=True)
                    result = self.fallback.detect(image)
                    continue
                self.missing += 1
                if self.previous is None or self.missing > 3:
                    raise
                # A brief detection gap contributes NO image/pose supervision.
                # Never substitute another person or train against a full mask.
                observation = pose._frame_dict(self.previous, np.zeros((33, 3)), False, len(landmarks))
                observation.update(association_cost=None, skipped_reason=str(exc))
                return observation, np.zeros(rgb.shape[:2], np.float32), []
        self.previous = landmarks[chosen]
        self.previous_mask = masks[chosen]
        self.color = colors[chosen] if self.color is None else .9*self.color + .1*colors[chosen]
        world = np.array([[p.x, p.y, p.z] for p in result.pose_world_landmarks[chosen]], dtype=np.float32)
        observation = pose._frame_dict(self.previous, world, True, len(landmarks))
        observation["association_cost"] = score
        return observation, masks[chosen], [m for i, m in enumerate(masks) if i != chosen]

    def close(self):
        self.landmarker.close()
        if self.fallback is not None:
            self.fallback.close()
