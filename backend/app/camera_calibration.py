"""Measured fixed-rig ChArUco calibration; no guessed camera angles.

World coordinates are the first camera's OpenCV frame, in measured metres.
Every fifth board observation is excluded from calibration and used for checks.
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

BOARD = dict(squares_x=7, squares_y=5, marker_ratio=.7, dictionary="DICT_4X4_100")


def board(square_metres=.04):
    if not np.isfinite(square_metres) or not .005 <= square_metres <= .2:
        raise ValueError("Measure a printed square: supported size is 5–200 mm")
    return cv2.aruco.CharucoBoard((7, 5), square_metres, square_metres*.7,
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def detect(image, target):
    corners, ids, _, _ = cv2.aruco.CharucoDetector(target).detectBoard(image)
    if ids is None or len(ids) < 10:
        return None
    return dict(ids=ids.ravel().tolist(), xy=corners.reshape(-1, 2).tolist())


def _points(observation, target):
    ids = np.asarray(observation['ids'], np.int32)
    xy = np.asarray(observation['xy'], np.float32)
    if len(ids) < 10 or len(set(ids.tolist())) != len(ids) or xy.shape != (len(ids), 2) or not np.isfinite(xy).all() or ids.min() < 0 or ids.max() >= 24:
        raise ValueError("Invalid board correspondences")
    return target.getChessboardCorners()[ids].astype(np.float32), xy


def _pose(obj, xy, k, d):
    ok, r, t = cv2.solvePnP(obj, xy, k, d)
    if not ok: raise ValueError("Could not resolve board pose")
    rotation = cv2.Rodrigues(r)[0]
    if ((obj @ rotation.T + t.ravel())[:, 2] <= 0).any():
        raise ValueError("Board is behind the calibrated camera")
    return r, t


def solve(observations, sizes, square_metres):
    """Observations map camera -> shared sample number -> detected board points."""
    if not 2 <= len(observations) <= 4 or set(observations) != set(sizes):
        raise ValueError("Calibration requires 2–4 synchronized camera recordings")
    target = board(square_metres)
    cameras, audit, splits = {}, {}, {}
    for key, frames in observations.items():
        ids = sorted(frames)
        held = ids[4::5]; train = [i for i in ids if i not in held]
        if len(train) < 16 or len(held) < 4:
            raise ValueError(f"{key}: need at least 20 usable board observations; move/tilt the board through the shared view")
        objects, images = zip(*[_points(frames[i], target) for i in train])
        rms, k, d, rotations, _ = cv2.calibrateCamera(list(objects), list(images), tuple(sizes[key]), None, None,
            flags=cv2.CALIB_FIX_K3, criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT, 100, 1e-8))
        centers = np.array([p.mean(0) for p in images])/np.asarray(sizes[key])
        normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
        diversity = float(np.degrees(np.arccos(np.clip((normals@normals.T).min(), -1, 1))))
        coverage = float(np.linalg.norm(np.ptp(centers, axis=0)))
        if not np.isfinite(k).all() or not np.isfinite(d).all() or rms > 1.5 or diversity < 15 or coverage < .15:
            raise ValueError(f"{key}: weak calibration (RMS {rms:.2f}px, tilt {diversity:.1f}°, coverage {coverage:.2f}). Tilt and move the board; avoid blur.")
        w, h = sizes[key]
        if not (.15*w < k[0,0] < 5*w and .15*h < k[1,1] < 8*h and 0 < k[0,2] < w and 0 < k[1,2] < h):
            raise ValueError("Implausible lens fit; capture more varied board positions")
        errors = []
        for i in held:
            obj, xy = _points(frames[i], target); r, t = _pose(obj, xy, k, d)
            prediction = cv2.projectPoints(obj, r, t, k, d)[0].reshape(-1, 2)
            errors.extend(np.linalg.norm(prediction-xy, axis=1).tolist())
        p95 = float(np.percentile(errors, 95))
        if p95 > 2: raise ValueError(f"{key}: held-out lens error {p95:.2f}px exceeds 2px")
        cameras[key] = dict(intrinsics=k.tolist(), distortion=d.ravel().tolist(), image_size=list(sizes[key]), world_to_camera=np.eye(4).tolist())
        audit[key] = dict(train_views=len(train), held_out_views=len(held), rms_px=float(rms), held_out_p95_px=p95, tilt_span_degrees=diversity, center_span=coverage)
        splits[key] = (set(train), set(held))
    reference = next(iter(cameras)); base = cameras[reference]
    k0, d0 = np.array(base['intrinsics']), np.array(base['distortion'])
    for key in list(cameras)[1:]:
        common = sorted(set(observations[reference]) & set(observations[key]))
        # Exclude any view held out by either camera, never leak it into stereo fit.
        train = [i for i in common if i in splits[reference][0] and i in splits[key][0]]
        held = [i for i in common if i in splits[reference][1] and i in splits[key][1]]
        def matched(i):
            a,b=observations[reference][i],observations[key][i]
            ids=sorted(set(a['ids'])&set(b['ids']))
            if len(ids)<10: return None
            return (target.getChessboardCorners()[ids].astype(np.float32),
                np.array([a['xy'][a['ids'].index(j)] for j in ids],np.float32),
                np.array([b['xy'][b['ids'].index(j)] for j in ids],np.float32))
        training=[matched(i) for i in train]; training=[x for x in training if x is not None]
        validation=[matched(i) for i in held]; validation=[x for x in validation if x is not None]
        if len(training)<12 or len(validation)<3:
            raise ValueError(f"{key}: insufficient simultaneous board overlap with the first camera")
        objects,a,b=map(list,zip(*training)); k,d=np.array(cameras[key]['intrinsics']),np.array(cameras[key]['distortion'])
        rms,_,_,_,_,r,t,_,_=cv2.stereoCalibrate(objects,a,b,k0.copy(),d0.copy(),k.copy(),d.copy(),tuple(sizes[reference]),
            flags=cv2.CALIB_FIX_INTRINSIC,criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT,100,1e-8))
        pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=t.ravel()
        baseline=float(np.linalg.norm(t))
        errors=[]
        for obj,xy0,xy in validation:
            br,bt=_pose(obj,xy0,k0,d0)
            rr=r@cv2.Rodrigues(br)[0];tt=r@bt+t
            pred=cv2.projectPoints(obj,cv2.Rodrigues(rr)[0],tt,k,d)[0].reshape(-1,2)
            errors.extend(np.linalg.norm(pred-xy,axis=1).tolist())
        p95=float(np.percentile(errors,95))
        if not .08 <= baseline <= 10 or rms>2 or p95>3:
            raise ValueError(f"{key}: rig check failed (baseline {baseline:.2f}m, stereo RMS {rms:.2f}px, held-out {p95:.2f}px). Check sync, board size and fixed cameras.")
        cameras[key]['world_to_camera']=pose.tolist()
        audit[key].update(stereo_rms_px=float(rms),stereo_held_out_p95_px=p95,baseline_metres=baseline,stereo_train_views=len(training),stereo_held_out_views=len(validation))
    return dict(convention='opencv_world_to_camera_metres',cameras=cameras), dict(
        method='charuco_fixed_rig_v1',reference_camera=reference,board={**BOARD,'square_metres':square_metres},
        cameras=audit,passed=True,scope='Held-out board reprojection, not proof of performance synchronization, room geometry or unseen-view quality')


def solve_videos(snapshot, square_metres):
    cv2.setNumThreads(2)
    target=board(square_metres); observations={};sizes={}
    settings=snapshot['settings']; duration=settings['duration_seconds']
    for camera in snapshot['cameras']:
        key=camera['id'];frames={}
        reader=imageio_ffmpeg.read_frames(camera['path'],pix_fmt='rgb24',
            input_params=['-protocol_whitelist','file,pipe','-ss',str(settings['sync_marks'][key]+settings['start_seconds'])],
            output_params=['-t',str(duration),'-vf',f'fps={48/duration}','-frames:v','48','-threads','2'])
        try:
            meta=next(reader);w,h=meta['size'];sizes[key]=[w,h]
            if [w,h]!=[camera['width'],camera['height']]:raise ValueError('Calibration decode dimensions changed')
            for i,raw in enumerate(reader):
                found=detect(np.frombuffer(raw,np.uint8).reshape(h,w,3),target)
                if found is not None:frames[i]=found
                if i>=47:break
        finally:reader.close()
        observations[key]=frames
    calibration,audit=solve(observations,sizes,square_metres)
    audit['source_identity']=fingerprint(snapshot)
    return dict(calibration=calibration,audit=audit)


if __name__=='__main__':
    source,output,square=sys.argv[1:]
    result=solve_videos(json.loads(Path(source).read_text()),float(square))
    Path(output).write_text(json.dumps(result,allow_nan=False))
