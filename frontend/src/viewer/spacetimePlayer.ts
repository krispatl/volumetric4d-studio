import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { parseSpacetime, evaluatePrimitive, sortActivePrimitives, type SpacetimeData, type SpacetimeManifest } from "./spacetimeData";
import { DEFAULT_RECIPE, normalizeRecipe, sampleTime, sampleWeight, sortEffectPrimitives, type EffectRecipe } from "./effects";

// Instanced screen-aligned quads avoid the hardware gl_PointSize ceiling.
// Conditional 4D geometry and SH1 color are evaluated on the GPU every draw.
const vertex = `
attribute float splatIndex;
uniform sampler2D uData;
uniform vec2 uTextureSize;
uniform vec2 uResolution;
uniform float uTime;
uniform float uExposure;
varying vec2 vDelta;
varying vec3 vConic;
varying vec3 vColor;
varying float vAlpha;
vec4 readTexel(float index) {
  return texture2D(uData, (vec2(mod(index,uTextureSize.x),floor(index/uTextureSize.x))+.5)/uTextureSize);
}
mat3 rotationMatrix(vec4 q) {
  q=normalize(q); float x=q.x,y=q.y,z=q.z,w=q.w;
  return mat3(1.-2.*(y*y+z*z),2.*(x*y+w*z),2.*(x*z-w*y),
              2.*(x*y-w*z),1.-2.*(x*x+z*z),2.*(y*z+w*x),
              2.*(x*z+w*y),2.*(y*z-w*x),1.-2.*(x*x+y*y));
}
void main() {
  float base=splatIndex*7.;
  vec4 a=readTexel(base), b=readTexel(base+1.), c=readTexel(base+2.), d=readTexel(base+3.);
  vec4 e=readTexel(base+4.), f=readTexel(base+5.), g=readTexel(base+6.);
  float dt=uTime-g.z;
  vec3 mean=a.xyz+vec3(a.w,b.xy)*dt;
  float alpha=g.y*exp(-.5*pow(dt/g.w,2.));
  vec4 mv=modelViewMatrix*vec4(mean,1.);
  vAlpha=0.; vDelta=vec2(0.); vConic=vec3(0.); vColor=vec3(0.);
  if (-mv.z < .01 || alpha < 1./255.) { gl_Position=vec4(2.,2.,2.,1.); return; }
  mat3 R=rotationMatrix(vec4(b.zw,c.xy));
  vec3 s=vec3(c.zw,d.x);
  mat3 M=mat3(modelViewMatrix)*R*mat3(s.x,0.,0.,0.,s.y,0.,0.,0.,s.z);
  float iz=1./(-mv.z);
  float fx=projectionMatrix[0][0]*uResolution.x*.5;
  float fy=projectionMatrix[1][1]*uResolution.y*.5;
  vec3 jx=vec3(fx*iz,0.,fx*mv.x*iz*iz), jy=vec3(0.,fy*iz,fy*mv.y*iz*iz);
  vec3 cx=vec3(dot(jx,M[0]),dot(jx,M[1]),dot(jx,M[2]));
  vec3 cy=vec3(dot(jy,M[0]),dot(jy,M[1]),dot(jy,M[2]));
  float xx=dot(cx,cx), xy=dot(cx,cy), yy=dot(cy,cy);
  float det0=max(0.,xx*yy-xy*xy); xx+=.3; yy+=.3;
  float det=max(1e-12,xx*yy-xy*xy);
  vConic=vec3(yy,-xy,xx)/det;
  vAlpha=alpha*sqrt(det0/det);
  float mid=.5*(xx+yy);
  float radius=3.*sqrt(max(.1,mid+sqrt(max(0.,mid*mid-det))));
  vDelta=position.xy*radius;
  vec3 direction=normalize(mean-cameraPosition);
  vec3 basis=.4886025119*vec3(-direction.y,direction.z,-direction.x);
  vColor=max(vec3(0.),d.yzw+basis.x*e.xyz+basis.y*vec3(e.w,f.xy)+basis.z*vec3(f.zw,g.x))*uExposure;
  vec4 clip=projectionMatrix*mv;
  clip.xy += vDelta*2./uResolution*clip.w;
  gl_Position=clip;
}`;
const fragment = `
varying vec2 vDelta;
varying vec3 vConic;
varying vec3 vColor;
varying float vAlpha;
void main() {
  float power=-.5*(vConic.x*vDelta.x*vDelta.x+2.*vConic.y*vDelta.x*vDelta.y+vConic.z*vDelta.y*vDelta.y);
  float alpha=min(.99,vAlpha*exp(power));
  if (power>0. || alpha<1./255.) discard;
  gl_FragColor=vec4(vColor,alpha);
}`;

// Classic's shader above is deliberately unchanged. Effects select a separate
// program; strength zero restores the exact Classic program and sorting path.
const effectVertex = vertex
  .replace("attribute float splatIndex;", "attribute float splatIndex;\nattribute float effectTime;\nattribute float effectWeight;\nuniform float uScale;\nuniform float uDust;")
  .replace("float dt=uTime-g.z;", "float dt=effectTime-g.z;")
  .replace("float alpha=g.y*exp(-.5*pow(dt/g.w,2.));", "float alpha=effectWeight*g.y*exp(-.5*pow(dt/g.w,2.));")
  .replace("vec3 s=vec3(c.zw,d.x);", "vec3 s=vec3(c.zw,d.x)*uScale; s=mix(s,vec3(min(s.x,min(s.y,s.z))),uDust);");

export class SpacetimePlayer {
  private renderer: THREE.WebGLRenderer;
  private camera = new THREE.PerspectiveCamera(45, 1, .01, 100);
  private scene = new THREE.Scene();
  private controls: OrbitControls;
  private data: SpacetimeData | null = null;
  private material: THREE.ShaderMaterial | null = null;
  private geometry: THREE.InstancedBufferGeometry | null = null;
  private texture: THREE.DataTexture | null = null;
  private recipe: EffectRecipe = { ...DEFAULT_RECIPE };
  private order = new Uint32Array(0);
  private depths = new Float32Array(0);
  private playing = false;
  private seconds = 0;
  private previousClock = 0;
  private raf = 0;
  private lastEmittedFrame = -1;
  private dirty = true;
  private observer: ResizeObserver;
  private container: HTMLElement;
  private onFrameChange: (frame: number) => void;

  constructor(container: HTMLElement, onFrameChange: (frame: number) => void) {
    this.container=container; this.onFrameChange=onFrameChange;
    this.renderer=new THREE.WebGLRenderer({alpha:true, antialias:false});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    this.controls=new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping=true;
    this.controls.addEventListener("change",()=>{this.dirty=true;});
    this.controls.minDistance=.2; this.controls.maxDistance=20;
    this.observer=new ResizeObserver(this.resize); this.observer.observe(container);
    this.resize(); this.animate();
  }

  loadBinary(manifest: SpacetimeManifest, buffer: ArrayBuffer) {
    const data=parseSpacetime(buffer);
    if (data.count!==manifest.point_count || Math.abs(data.duration-manifest.duration_seconds)>1e-4 ||
        Math.abs(data.fps-manifest.fps)>1e-4 || manifest.byte_length!==buffer.byteLength ||
        manifest.frame_count!==Math.round(data.duration*data.fps)+1) throw new Error("4DGS manifest/header mismatch");
    this.data=data;
    const maxSize=this.renderer.capabilities.maxTextureSize;
    const width=Math.min(1024,maxSize), height=Math.ceil(data.count*7/width);
    if (height>maxSize) throw new Error("4DGS model exceeds this GPU's texture capacity");
    const pixels=new Float32Array(width*height*4); pixels.set(data.rows);
    this.texture=new THREE.DataTexture(pixels,width,height,THREE.RGBAFormat,THREE.FloatType);
    this.texture.needsUpdate=true;
    const geometry=new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute([-1,-1,0, 1,-1,0, -1,1,0, 1,1,0],3));
    geometry.setIndex([0,1,2,2,1,3]);
    const ids=new Float32Array(data.count * 3);
    for(let i=0;i<data.count;i++) ids[i]=i;
    geometry.setAttribute("splatIndex",new THREE.InstancedBufferAttribute(ids,1).setUsage(THREE.DynamicDrawUsage));
    for (const name of ["effectTime", "effectWeight"]) geometry.setAttribute(name,
      new THREE.InstancedBufferAttribute(new Float32Array(data.count * 3),1).setUsage(THREE.DynamicDrawUsage));
    geometry.instanceCount=data.count;
    const size=this.renderer.getDrawingBufferSize(new THREE.Vector2());
    this.material=new THREE.ShaderMaterial({vertexShader:vertex,fragmentShader:fragment,
      transparent:true,depthWrite:false,depthTest:false,blending:THREE.NormalBlending,
      uniforms:{uData:{value:this.texture},uTextureSize:{value:new THREE.Vector2(width,height)},
        uResolution:{value:size},uTime:{value:0},uExposure:{value:1},uScale:{value:1},uDust:{value:0}}});
    this.geometry=geometry;
    const mesh=new THREE.Mesh(geometry,this.material); mesh.frustumCulled=false; this.scene.add(mesh);
    this.order=new Uint32Array(data.count * 3); this.depths=new Float32Array(data.count * 3);
    for(let i=0;i<data.count;i++) this.order[i]=i;
    const bounds=new THREE.Box3();
    for(let i=0;i<data.count;i++) {
      const point=evaluatePrimitive(data.rows,i,0);
      if(point.opacity>.05) bounds.expandByPoint(new THREE.Vector3(...point.position));
    }
    if(bounds.isEmpty()) bounds.setFromCenterAndSize(new THREE.Vector3(),new THREE.Vector3(2,2,2));
    const center=bounds.getCenter(new THREE.Vector3()), extent=bounds.getSize(new THREE.Vector3());
    const distance=Math.max(extent.y,extent.x/this.camera.aspect)*1.4+extent.z;
    this.camera.position.copy(center).add(new THREE.Vector3(0,0,Math.max(1,distance)));
    this.controls.target.copy(center); this.controls.update();
  }

  private resize = () => {
    this.dirty=true;
    const width=Math.max(1,this.container.clientWidth),height=Math.max(1,this.container.clientHeight);
    this.renderer.setSize(width,height); this.camera.aspect=width/height; this.camera.updateProjectionMatrix();
    if(this.material) this.renderer.getDrawingBufferSize(this.material.uniforms.uResolution.value);
  };

  private draw() {
    if(!this.data||!this.material||!this.geometry) return;
    this.camera.updateMatrixWorld();
    const matrix=this.camera.matrixWorldInverse.elements, rows=this.data.rows;
    const attribute=this.geometry.getAttribute("splatIndex") as THREE.InstancedBufferAttribute;
    const classic=this.recipe.effect === "classic" || this.recipe.strength === 0;
    const viewZ=[matrix[2],matrix[6],matrix[10]];
    const count=classic ? sortActivePrimitives(rows,this.seconds,viewZ,this.order,this.depths)
      : sortEffectPrimitives(rows,this.seconds,viewZ,this.recipe,this.order,this.depths);
    if (classic) attribute.set(this.order.subarray(0,count));
    else {
      const times=this.geometry.getAttribute("effectTime") as THREE.InstancedBufferAttribute;
      const weights=this.geometry.getAttribute("effectWeight") as THREE.InstancedBufferAttribute;
      for (let i=0;i<count;i++) {
        const layer=Math.floor(this.order[i]/this.data.count);
        attribute.setX(i,this.order[i]%this.data.count);
        times.setX(i,sampleTime(this.seconds,layer,this.recipe.strength));
        weights.setX(i,sampleWeight(layer,this.recipe.strength));
      }
      for (const a of [times,weights]) { a.clearUpdateRanges(); a.addUpdateRange(0,count); a.needsUpdate=true; }
    }
    attribute.clearUpdateRanges(); attribute.addUpdateRange(0,count); attribute.needsUpdate=true;
    this.geometry.instanceCount=count;
    this.material.uniforms.uTime.value=this.seconds;
    this.renderer.render(this.scene,this.camera);
    this.dirty=false;
    const frame=Math.round(this.seconds*this.data.fps);
    if(frame!==this.lastEmittedFrame) { this.lastEmittedFrame=frame; this.onFrameChange(frame); }
  }

  private animate = (clock=performance.now()) => {
    this.raf=requestAnimationFrame(this.animate);
    if(this.playing&&this.data&&this.previousClock) this.seconds=(this.seconds+Math.max(0,clock-this.previousClock)/1000)%this.data.duration;
    this.previousClock=clock;
    this.controls.update();
    if(this.playing || this.dirty) this.draw();
  };
  setFrame(frame:number) { if(this.data) this.seconds=Math.max(0,Math.min(this.data.duration,frame/this.data.fps)); this.draw(); }
  setTime(seconds:number) { if(this.data) this.seconds=Math.max(0,Math.min(this.data.duration,seconds)); this.draw(); }
  setExposure(value:number) { if(this.material) this.material.uniforms.uExposure.value=Math.max(.1,Math.min(8,value)); this.dirty=true; }
  setEffect(value: EffectRecipe) {
    this.recipe=normalizeRecipe(value);
    if (this.material) {
      const classic=this.recipe.effect === "classic" || this.recipe.strength === 0;
      const shader=classic ? vertex : effectVertex;
      if (this.material.vertexShader !== shader) { this.material.vertexShader=shader; this.material.needsUpdate=true; }
      this.material.uniforms.uScale.value=this.recipe.effect === "fine" ? 1-.65*this.recipe.strength
        : this.recipe.effect === "dust" ? 1-.45*this.recipe.strength : 1;
      this.material.uniforms.uDust.value=this.recipe.effect === "dust" ? this.recipe.strength : 0;
    }
    this.dirty=true;
  }
  /** Render the actual splats at UHD; never resize a low-resolution screenshot. */
  async export4kPng(): Promise<Blob> {
    if (!this.data || !this.material) throw new Error("Load a native model first");
    const width=3840, height=2160;
    if (this.renderer.capabilities.maxTextureSize < width) throw new Error("This GPU cannot render a 4K target");
    const target=new THREE.WebGLRenderTarget(width,height,{depthBuffer:false,stencilBuffer:false});
    const oldTarget=this.renderer.getRenderTarget(), oldAspect=this.camera.aspect;
    const oldResolution=this.material.uniforms.uResolution.value.clone();
    const pixels=new Uint8Array(width*height*4);
    try {
      this.camera.aspect=width/height; this.camera.updateProjectionMatrix();
      this.material.uniforms.uResolution.value.set(width,height);
      this.renderer.setRenderTarget(target); this.draw();
      this.renderer.readRenderTargetPixels(target,0,0,width,height,pixels);
    } finally {
      this.renderer.setRenderTarget(oldTarget);
      this.camera.aspect=oldAspect; this.camera.updateProjectionMatrix();
      this.material.uniforms.uResolution.value.copy(oldResolution);
      target.dispose(); this.draw();
    }
    const canvas=document.createElement("canvas"); canvas.width=width; canvas.height=height;
    const context=canvas.getContext("2d");
    if (!context) throw new Error("PNG encoding unavailable");
    const image=context.createImageData(width,height);
    // WebGL is bottom-up and its transparent framebuffer stores premultiplied RGB.
    for(let y=0;y<height;y++) for(let x=0;x<width;x++) {
      const source=((height-1-y)*width+x)*4, dest=(y*width+x)*4, alpha=pixels[source+3];
      for(let c=0;c<3;c++) image.data[dest+c]=alpha ? Math.min(255,Math.round(pixels[source+c]*255/alpha)) : 0;
      image.data[dest+3]=alpha;
    }
    context.putImageData(image,0,0);
    return new Promise((resolve,reject)=>canvas.toBlob(blob=>blob ? resolve(blob) : reject(new Error("PNG encoding failed")),"image/png"));
  }
  play() { this.playing=true; this.previousClock=performance.now(); }
  pause() { this.playing=false; }
  get isPlaying() { return this.playing; }
  get currentTime() { return this.seconds; }
  get currentFrame() { return this.data ? this.seconds*this.data.fps : 0; }
  get totalFrames() { return this.data ? Math.round(this.data.duration*this.data.fps)+1 : 0; }
  debugRenderFrame() { this.draw(); }
  get glContextForTest() { return this.renderer.getContext(); }
  dispose() {
    cancelAnimationFrame(this.raf); this.observer.disconnect(); this.controls.dispose();
    this.geometry?.dispose(); this.material?.dispose(); this.texture?.dispose(); this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
