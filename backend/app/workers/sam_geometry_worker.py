"""Private SAM subprocess: read-only external runtime, no Studio CUDA context.

Only requested training frames enter identity/camera stabilization. Outputs are
MHR meshes, never falsely relabelled SMPL-X parameters or measured geometry.
"""
import argparse
import json
import io
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8'))
    sys.path.insert(0, request['repo'])
    import cv2
    import numpy as np
    import torch
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    from scipy.signal import savgol_filter
    model, cfg = load_sam_3d_body(request['checkpoint'], device='cuda', mhr_path=request['mhr'])
    estimator = SAM3DBodyEstimator(model, cfg)
    records = []
    output = Path(request['output']); output.mkdir(parents=True, exist_ok=True)
    for n, item in enumerate(request['frames']):
        rgb = cv2.cvtColor(cv2.imread(item['path']), cv2.COLOR_BGR2RGB)
        predictions = estimator.process_one_image(rgb, bboxes=np.asarray([item['bbox']], np.float32), inference_type='full')
        if len(predictions) != 1:
            raise RuntimeError(f"SAM did not recover the selected performer in frame {item['index']}")
        records.append(predictions[0])
        print(f"SAM geometry {n+1}/{len(request['frames'])}", flush=True)
    shape = np.median([r['shape_params'] for r in records], axis=0)
    scales = np.median([r['scale_params'] for r in records], axis=0)
    translations = np.asarray([r['pred_cam_t'] for r in records]).reshape(-1, 3)
    # Small smoothing window affects nuisance camera estimates, not pose angles.
    if len(records) >= 5:
        translations = savgol_filter(translations, 5, 2, axis=0, mode='interp')
    focal = float(np.median([r['focal_length'] for r in records]))
    def tensor(x):
        return torch.as_tensor(np.asarray(x), device='cuda', dtype=torch.float32).reshape(1, -1)
    cached_vertices=[];cached_joints=[]
    with torch.inference_mode():
        for item, record, translation in zip(request['frames'], records, translations, strict=True):
            verts, joints = model.head_pose.mhr_forward(
                global_trans=torch.zeros((1, 3), device='cuda'), global_rot=tensor(record['global_rot']),
                body_pose_params=tensor(record['body_pose_params']), hand_pose_params=tensor(record['hand_pose_params']),
                scale_params=tensor(scales), shape_params=tensor(shape), expr_params=tensor(record['expr_params']),
                return_keypoints=True)
            verts = verts[0].cpu().numpy(); joints = joints[0, :70].cpu().numpy()
            if not np.isfinite(verts).all() or not np.isfinite(joints).all() or translation[2] <= .1:
                raise ValueError('Invalid SAM geometry or estimated camera')
            cached_vertices.append(verts);cached_joints.append(joints)
    # Per-frame arrays in one indexed archive avoid hundreds of slow exFAT
    # create/close cycles. Geometry remains individually addressable by index.
    buffer=io.BytesIO()
    np.savez_compressed(buffer,vertices=np.stack(cached_vertices),joints=np.stack(cached_joints),
        translations=translations,focal=focal,shape=shape,scales=scales,
        indices=np.asarray([f['index'] for f in request['frames']]),faces=np.asarray(estimator.faces,np.int32))
    temporary=output/'geometry.tmp';temporary.write_bytes(buffer.getbuffer());temporary.replace(output/'geometry.npz')
    receipt = dict(version=2, identity=request['identity'], provider='sam3d_body', topology='MHR',
                   indices=[f['index'] for f in request['frames']], fixed_identity_shape=True,
                   camera_smoothing='5 training observations, quadratic Savitzky-Golay',
                   held_out_images_used=False, checkpoint=request['checkpoint'],
                   asset_fingerprints=request.get('asset_fingerprints'),adapter_sha256=request.get('adapter_sha256'),
                   gpu=torch.cuda.get_device_name(),peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   torch_version=str(torch.__version__),
                   limits=['Estimated monocular geometry and depth', 'Not SMPL-X', 'Clothing is not recovered by the body mesh'])
    temp = output / 'receipt.tmp'; temp.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    temp.replace(output / 'receipt.json')


if __name__ == '__main__':
    main()
