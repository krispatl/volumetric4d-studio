using UnityEngine;
namespace KrispXR.Volumetric4D
{
    // Coarse rejection only; individual visible splats still use the original
    // stereo GPU culler. No far-plane rejection (the GPU has none).
    public static class ConservativeVisibility
    {
        public static bool MayBeVisible(Bounds centers,float localRadius,float worldScale,
            Matrix4x4 view,Matrix4x4 projection,bool orthographic,float near)
        {
            Vector3 p=view.MultiplyPoint3x4(centers.center),e=centers.extents;
            Vector3 extent=new Vector3(
                Mathf.Abs(view.m00)*e.x+Mathf.Abs(view.m01)*e.y+Mathf.Abs(view.m02)*e.z,
                Mathf.Abs(view.m10)*e.x+Mathf.Abs(view.m11)*e.y+Mathf.Abs(view.m12)*e.z,
                Mathf.Abs(view.m20)*e.x+Mathf.Abs(view.m21)*e.y+Mathf.Abs(view.m22)*e.z);
            float radius=extent.magnitude+localRadius*worldScale,depth=-p.z;
            if(!float.IsFinite(radius)||!float.IsFinite(p.x)||!float.IsFinite(p.y)||!float.IsFinite(depth))return true;
            radius+=.001f*(1+radius+Mathf.Abs(depth)); // fail open at floating-point boundaries
            if(depth+radius<near)return false;
            float fx=Mathf.Abs(projection.m00),fy=Mathf.Abs(projection.m11);
            if(orthographic)return Mathf.Abs(fx*p.x+projection.m03)<=1+radius*fx &&
                Mathf.Abs(fy*p.y+projection.m13)<=1+radius*fy;
            return Mathf.Abs(fx*p.x-projection.m02*depth)<=depth+radius*(fx+1+Mathf.Abs(projection.m02)) &&
                Mathf.Abs(fy*p.y-projection.m12*depth)<=depth+radius*(fy+1+Mathf.Abs(projection.m12));
        }
    }
}
