"""Calibrated projection, triangulated subject bounds and silhouette-hull seeds.

All geometry is in the fixed calibration frame, in metres. A visual hull is
only an initialization: concavities and unseen surfaces remain underconstrained.
"""
import cv2
import numpy as np
from scipy.ndimage import binary_erosion


def project(points, camera):
    view=np.asarray(camera['world_to_camera']); k=np.asarray(camera['intrinsics'])
    xyz=points@view[:3,:3].T+view[:3,3]
    uv=(xyz@k.T)[:,:2]/np.maximum(xyz[:,2:3],1e-8)
    return uv,xyz[:,2]


def triangulate(poses, cameras, max_error=6.):
    keys=list(cameras); points=[]; errors=[]
    for joint in range(33):
        observations=[]
        for key in keys:
            row=np.asarray(poses[key].get('landmarks_image',[]),float)
            if row.ndim!=2 or len(row)<=joint or row.shape[1]<4 or row[joint,3]<.7:continue
            camera=cameras[key]; k=np.asarray(camera['intrinsics']);d=np.asarray(camera['distortion'])
            xy=row[joint,:2]*np.asarray(camera['image_size'])
            if not np.isfinite(xy).all():continue
            xy=cv2.undistortPoints(xy.reshape(1,1,2),k,d,P=k).reshape(2)
            p=k@np.asarray(camera['world_to_camera'])[:3]
            observations.append((xy,p,camera))
        if len(observations)<2:continue
        design=np.stack([row for xy,p,_ in observations for row in (xy[0]*p[2]-p[0],xy[1]*p[2]-p[1])])
        _,_,v=np.linalg.svd(design);h=v[-1]
        if abs(h[3])<1e-8:continue
        point=h[:3]/h[3]; residual=[];front=True
        for xy,_,camera in observations:
            prediction,depth=project(point[None],camera);front &= depth[0]>.1
            residual.append(float(np.linalg.norm(prediction[0]-xy)))
        if front and max(residual)<=max_error:
            points.append(point);errors.append(max(residual))
    if len(points)<8:
        raise ValueError('Too few consistent multi-view body landmarks. Check same-person selection, calibration and synchronization.')
    points=np.asarray(points,np.float32)
    span=np.ptp(points,axis=0)
    if span.max()>3 or span.max()<.3:raise ValueError('Implausible metric body size. Check measured board square size and camera mapping.')
    return points,float(np.percentile(errors,95))


def hull_seed(targets,cameras,bounds,budget,rng,resolution=96):
    low,high=np.asarray(bounds[0]),np.asarray(bounds[1])
    if not np.isfinite([low,high]).all() or (high<=low).any() or (high-low).max()>4:
        raise ValueError('Invalid subject volume bounds')
    dims=np.maximum(12,np.ceil((high-low)/(high-low).max()*resolution).astype(int))
    step=(high-low)/dims
    grid=np.stack(np.meshgrid(*[low[i]+(np.arange(dims[i])+.5)*step[i] for i in range(3)],indexing='ij'),-1)
    points=grid.reshape(-1,3); keep=np.ones(len(points),bool)
    for key,camera in cameras.items():
        _,alpha=targets[key];h,w=alpha.shape;uv,depth=project(points,camera)
        xy=np.rint(uv).astype(int);inside=(depth>.1)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        keep &= inside & (alpha[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1)]>.12)
    occupied=keep.reshape(tuple(dims));surface=occupied & ~binary_erosion(occupied)
    points=points[surface.ravel()]
    if len(points)<64:raise ValueError('Camera silhouettes do not form a usable shared subject. Check calibration, sync and masks.')
    points=points[rng.choice(len(points),min(budget,len(points)),replace=False)]
    # Front-most hull points in each image contribute color; hidden points must
    # not copy sleeve/background RGB through the body from another surface.
    colors=np.zeros_like(points);weights=np.zeros(len(points))
    for key,camera in cameras.items():
        rgb,alpha=targets[key];h,w=alpha.shape;uv,depth=project(points,camera)
        xy=np.rint(uv).astype(int);x=xy[:,0].clip(0,w-1);y=xy[:,1].clip(0,h-1)
        pixel=y*w+x; nearest=np.full(h*w,np.inf);np.minimum.at(nearest,pixel,depth)
        confidence=(depth<=nearest[pixel]+np.linalg.norm(step)*1.5)*alpha[y,x]
        colors+=rgb[y,x]*confidence[:,None];weights+=confidence
    colors/=np.maximum(weights[:,None],1e-6);colors[weights==0]=.35
    return points.astype(np.float32),colors.astype(np.float32),float(np.linalg.norm(step)*.65)
