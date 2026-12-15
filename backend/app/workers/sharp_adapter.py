"""Pure CPU conversion and perspective helpers for the SHARP research path.

SHARP's linear RGB is explicitly converted to the native renderer's display RGB
contract. This preserves per-Gaussian color, not equivalence of nonlinear alpha
blending; actual image comparisons remain a required separate quality gate.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

CV_TO_NATIVE=np.diag([1.,-1.,-1.]).astype(np.float32)


@dataclass(frozen=True)
class PerspectiveCamera:
    viewmat: np.ndarray
    intrinsics: np.ndarray
    camera_model: str = 'pinhole'


def camera_for_image(width,height,focal_px):
    if min(width,height)<=0 or not np.isfinite(focal_px) or focal_px<=0:
        raise ValueError('Positive image size and focal length required')
    view=np.eye(4,dtype=np.float32);view[:3,:3]=CV_TO_NATIVE
    k=np.array([[focal_px,0,width/2],[0,focal_px,height/2],[0,0,1]],np.float32)
    return PerspectiveCamera(view,k)


def project_numpy(points,camera):
    xyz=points@camera.viewmat[:3,:3].T+camera.viewmat[:3,3]
    valid=np.isfinite(xyz).all(-1)
    if getattr(camera,'camera_model','ortho')=='pinhole':
        valid &= xyz[:,2]>1e-5
        xy=xyz[:,:2]/np.maximum(xyz[:,2:3],1e-5)
    else:xy=xyz[:,:2]
    return xy@camera.intrinsics[:2,:2].T+camera.intrinsics[:2,2],valid


def linear_to_srgb(rgb):
    rgb=np.asarray(rgb,np.float32)
    if not np.isfinite(rgb).all() or (rgb<0).any():raise ValueError('Invalid linear RGB')
    return np.where(rgb<=.0031308,12.92*rgb,1.055*np.maximum(rgb,0)**(1/2.4)-.055)


def convert_gaussians(data,*,time=0.,sigma_time=.04,scale=1.):
    """Convert physical SHARP arrays, not log/logit-encoded PLY properties.

    Deliberately does not prune: SHARP can exceed the native 1.2M limit before
    foreground filtering and quality-controlled initialization sampling.
    """
    p=np.asarray(data['mean_vectors'],np.float32);n=len(p)
    sizes=np.asarray(data['singular_values'],np.float32)
    q=np.asarray(data['quaternions'],np.float32)
    rgb=np.asarray(data['colors'],np.float32)
    a=np.asarray(data['opacities'],np.float32).reshape(-1)
    if p.shape!=(n,3) or sizes.shape!=(n,3) or q.shape!=(n,4) or rgb.shape!=(n,3) or a.shape!=(n,):
        raise ValueError('Malformed SHARP geometry arrays')
    if not all(np.isfinite(v).all() for v in (p,sizes,q,rgb,a)) or not np.isfinite([time,sigma_time,scale]).all():
        raise ValueError('Non-finite SHARP geometry')
    if (sizes<=0).any() or sigma_time<=0 or scale<=0 or (a<0).any() or (a>1).any() or (np.linalg.norm(q,axis=1)<1e-8).any():
        raise ValueError('Invalid Gaussian scale, opacity or rotation')
    rotations=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    rows=np.zeros((n,28),np.float32)
    rows[:,:3]=(p@CV_TO_NATIVE.T)*scale
    rows[:,6:10]=Rotation.from_matrix(CV_TO_NATIVE[None]@rotations).as_quat()
    rows[:,10:13]=sizes*scale
    rows[:,13:16]=linear_to_srgb(rgb)
    rows[:,25]=a;rows[:,26]=time;rows[:,27]=sigma_time
    return rows


def foreground_ids(rows,camera,alpha,threshold=.8):
    """Post-inference mask selection; no RGB replacement or silhouette inflation."""
    if alpha.ndim!=2 or not np.isfinite(alpha).all() or alpha.min()<0 or alpha.max()>1:
        raise ValueError('Expected finite alpha in [0,1]')
    uv,valid=project_numpy(rows[:,:3],camera);h,w=alpha.shape
    valid &= (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    xy=np.nan_to_num(uv,nan=0,posinf=0,neginf=0)
    x=xy[:,0].clip(0,w-1).astype(int);y=xy[:,1].clip(0,h-1).astype(int)
    return np.flatnonzero(valid&(alpha[y,x]>=threshold)&(rows[:,25]>1/255))


def subject_depth_ids(rows, camera):
    """Conservative outer-fence rejection of detached depth layers.

    Applied only after alpha selection. Preserves retained coordinates verbatim;
    per-frame location follows real motion. This is a research heuristic, not
    measured geometry. Refuse ambiguous distributions instead of flattening them.
    """
    depth=(rows[:,:3]@camera.viewmat[:3,:3].T+camera.viewmat[:3,3])[:,2]
    if len(depth)<64 or not np.isfinite(depth).all() or (depth<=0).any():
        raise ValueError('Insufficient finite subject depth')
    q1,median,q3=np.quantile(depth,[.25,.5,.75])
    spread=max(float(q3-q1),float(median)*.02)
    lo=max(0.,float(q1-3*spread));hi=float(q3+3*spread)
    keep=np.flatnonzero((depth>=lo)&(depth<=hi))
    if len(keep)<.7*len(depth) or spread>median*.2:
        raise ValueError('Ambiguous SHARP subject depth; manual geometry review required')
    return keep,dict(revision='outer-fence-v1',input_count=len(depth),retained_count=len(keep),
        depth_lower=lo,depth_upper=hi,median_depth=float(median))


def keyframe_indices(train_ids,fps,rate=5.):
    if not train_ids or not np.isfinite(fps) or fps<=0 or rate<=0:raise ValueError('Invalid keyframe schedule')
    ids=np.asarray(sorted(set(train_ids)),int)
    targets=np.arange(ids[0]/fps,ids[-1]/fps+1e-6,1/rate)
    return sorted({int(ids[-1]),*(int(ids[np.argmin(abs(ids-t*fps))]) for t in targets)})
