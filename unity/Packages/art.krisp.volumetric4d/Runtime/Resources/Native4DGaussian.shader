Shader "KrispXR/Native4DGaussian" {
 Properties { _Exposure("Exposure",Float)=1 }
 SubShader {
 Tags {"Queue"="Transparent" "RenderType"="Transparent" "DisableBatching"="True"}
 Pass {
 // RGB accumulates premultiplied color; compositor coverage must be alpha-over,
 // not alpha squared. This preserves RGB on opaque backgrounds too.
 Cull Off ZWrite Off ZTest LEqual Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha
 HLSLPROGRAM
 #pragma target 4.5
 #pragma vertex vert
 #pragma fragment frag
 #pragma multi_compile_instancing
 #pragma instancing_options procedural:Setup
 #include "UnityCG.cginc"
 #include "CaptureData.hlsl"
 StructuredBuffer<uint> _Order;
 float _TimeSeconds, _Exposure, _DisplayDomain;
 uint _Capacity;
 float4x4 _LocalToWorld,_WorldToLocal;
 void Setup(){}
 // SV_InstanceID must remain present in command-buffer variants too. Unity's
 // optional instancing macro removes it in some RenderGraph draw variants.
 struct Input {float4 vertex:POSITION;uint instanceID:SV_InstanceID;};
 struct Output {float4 pos:SV_POSITION;float2 delta:TEXCOORD0;float3 conic:TEXCOORD1;float3 color:TEXCOORD2;float alpha:TEXCOORD3;UNITY_VERTEX_OUTPUT_STEREO};
 float3 rotate(float4 q,float3 v){return v+2*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
 float3 reflectZ(float3 v){return v*float3(1,1,-1);}
 Output vert(Input input){
  Output o;UNITY_SETUP_INSTANCE_ID(input);UNITY_INITIALIZE_OUTPUT(Output,o);UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
  uint eye=0;
  #if defined(UNITY_STEREO_INSTANCING_ENABLED) || defined(UNITY_STEREO_MULTIVIEW_ENABLED)
  eye=unity_StereoEyeIndex;
  #endif
  uint instance=input.instanceID;
  #if defined(UNITY_STEREO_INSTANCING_ENABLED)
  instance>>=1;
  #endif
  uint i=_Order[instance+eye*_Capacity];uint base=i*7;
  float4 a=ReadCaptureData(base),b=ReadCaptureData(base+1),c=ReadCaptureData(base+2),d=ReadCaptureData(base+3);
  float4 e=ReadCaptureData(base+4),f=ReadCaptureData(base+5),g=ReadCaptureData(base+6);
  float dt=_TimeSeconds-g.z;float3 native=a.xyz+float3(a.w,b.xy)*dt;
  float3 local=reflectZ(native);float4x4 localView=mul(UNITY_MATRIX_V,_LocalToWorld);float4 mv=mul(localView,float4(local,1));
  float alpha=g.y*exp(-.5*(dt/g.w)*(dt/g.w));
  float near=max(.01,_ProjectionParams.y);
  o.pos=float4(2,2,2,1);if(!all(isfinite(mv))||-mv.z<=near||alpha<1./255.)return o;
  alpha*=smoothstep(near,near*2,-mv.z);
  float4 q=normalize(float4(b.zw,c.xy));float3 s=float3(c.zw,d.x);
  float3 x=mul((float3x3)localView,reflectZ(rotate(q,float3(s.x,0,0))));
  float3 y=mul((float3x3)localView,reflectZ(rotate(q,float3(0,s.y,0))));
  float3 z=mul((float3x3)localView,reflectZ(rotate(q,float3(0,0,s.z))));
  float2 resolution=_ScreenParams.xy;
  float2 focal=float2(UNITY_MATRIX_P._m00,UNITY_MATRIX_P._m11)*resolution*.5;
  float iz=1./(-mv.z);float3 jx=float3(focal.x*iz,0,focal.x*mv.x*iz*iz),jy=float3(0,focal.y*iz,focal.y*mv.y*iz*iz);
  if(unity_OrthoParams.w>.5){jx=float3(focal.x,0,0);jy=float3(0,focal.y,0);}
  float3 cx=float3(dot(jx,x),dot(jx,y),dot(jx,z)),cy=float3(dot(jy,x),dot(jy,y),dot(jy,z));
  float xx=dot(cx,cx),xy=dot(cx,cy),yy=dot(cy,cy),det0=max(0,xx*yy-xy*xy);
  xx+=.3;yy+=.3;float det=max(1e-12,xx*yy-xy*xy);o.conic=float3(yy,-xy,xx)/det;
  o.alpha=alpha*sqrt(det0/det);
  if(o.alpha<1./255.)return o;
  // Match gsplat's opacity-aware 3.33-sigma rectangular support. Cutting at
  // three sigma discards still-visible tails and changes a dense fitted image.
  float support=min(3.33,sqrt(2*log(o.alpha*255.)));
  float2 radius=ceil(support*sqrt(float2(xx,yy)));
  // Reject pathological near-plane footprints rather than emitting giant arcs.
  if(!all(isfinite(radius))||!all(isfinite(o.conic))||max(radius.x,radius.y)>min(resolution.x,resolution.y)*.5){o.alpha=0;return o;}
  o.delta=input.vertex.xy*radius;
  float3 cameraNative=reflectZ(mul(_WorldToLocal,float4(_WorldSpaceCameraPos,1)).xyz);
  float3 direction=normalize(native-cameraNative),basis=.4886025119*float3(-direction.y,direction.z,-direction.x);
  o.color=max(0,d.yzw+basis.x*e.xyz+basis.y*float3(e.w,f.xy)+basis.z*float3(f.zw,g.x))*_Exposure;
  // Source colors are display-encoded RGB. Linear Unity projects require decode.
  #ifndef UNITY_COLORSPACE_GAMMA
  if(_DisplayDomain<.5)o.color=GammaToLinearSpace(o.color);
  #endif
  o.pos=mul(UNITY_MATRIX_P,mv);o.pos.xy+=o.delta*2/resolution*o.pos.w;return o;
 }
 float4 frag(Output i):SV_Target {
  UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
  float power=-.5*(i.conic.x*i.delta.x*i.delta.x+2*i.conic.y*i.delta.x*i.delta.y+i.conic.z*i.delta.y*i.delta.y);
  float alpha=min(.999,i.alpha*exp(power));clip(alpha-1./255.);return float4(i.color,alpha);
 }
 ENDHLSL
 }
 }
}
