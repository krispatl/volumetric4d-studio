import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { validateManifestV3, type FramesExportV2, type FramesManifestV3 } from "../api/client";

// Per-frame typed-array views feeding the geometry attributes below. The
// v2 JSON loader (load()) builds these by copying number[] -> Float32Array
// (unavoidable — JSON has no binary numbers); the v3-bin loader
// (loadBinary()) builds these as zero-copy VIEWS directly into the fetched
// ArrayBuffer (new Float32Array(buffer, byteOffset, length)) — either way,
// once built, both paths feed the exact same geometry/shader pipeline
// below unchanged.
interface FrameFieldViews {
  positions: Float32Array;
  colors: Float32Array;
  opacities: Float32Array;
  rotations: Float32Array;
  scales: Float32Array;
}

const BINARY_MAGIC = "V4DSPLT1";

/**
 * Parses the "V4DSPLT1" binary frame blob (see LOCKED INTERFACE CONTRACT /
 * REAL_INTEGRATION_LOG.md) into one FrameFieldViews per frame. Every field
 * array is a real zero-copy VIEW into `buffer` (`new Float32Array(buffer,
 * byteOffset, length)`), never a `.slice()`-then-copy.
 *
 * The per-FRAME field layout genuinely is manifest-driven: every offset
 * inside a frame's block is derived from the manifest's frame_stride_bytes /
 * field_order / field_components, so a future field/stride change on the
 * backend doesn't require a frontend code change there.
 *
 * The fixed 24-byte HEADER at the front of `buffer` is NOT manifest-driven,
 * though — its internal byte layout (magic@0, frame_count@8, fps@12,
 * point_count@16, reserved@20) is a hardcoded contract shared between this
 * file and the backend's `stage_export.py` (`struct.pack("<8sIIII", ...)`),
 * and the manifest itself only describes `header_bytes` as an opaque total
 * size, never the header's own internal fields. If that internal layout
 * ever changed, it would need a new magic string (currently "V4DSPLT1") to
 * signal the incompatibility, not just a manifest field.
 *
 * `manifest` is validated (see `validateManifestV3` in `api/client.ts`)
 * before any of the above offset arithmetic runs, so a corrupt/out-of-range
 * manifest fails with a specific error here rather than producing an
 * out-of-bounds or nonsensical TypedArray view.
 */
export function parseBinaryFrames(manifest: FramesManifestV3, buffer: ArrayBuffer): FrameFieldViews[] {
  validateManifestV3(manifest);

  const dv = new DataView(buffer);

  let magic = "";
  for (let i = 0; i < BINARY_MAGIC.length; i++) magic += String.fromCharCode(dv.getUint8(i));
  if (magic !== BINARY_MAGIC) {
    throw new Error(`frames.bin: bad magic "${magic}", expected "${BINARY_MAGIC}"`);
  }

  const frameCount = dv.getUint32(8, true);
  const pointCount = dv.getUint32(16, true);
  if (frameCount !== manifest.frame_count) {
    throw new Error(`frames.bin frame_count (${frameCount}) does not match manifest (${manifest.frame_count})`);
  }
  if (pointCount !== manifest.point_count) {
    throw new Error(`frames.bin point_count (${pointCount}) does not match manifest (${manifest.point_count})`);
  }

  const frames: FrameFieldViews[] = [];
  for (let f = 0; f < frameCount; f++) {
    let offset = manifest.header_bytes + f * manifest.frame_stride_bytes;
    const fields: Partial<FrameFieldViews> = {};
    for (let i = 0; i < manifest.field_order.length; i++) {
      const name = manifest.field_order[i];
      const components = manifest.field_components[i];
      const length = pointCount * components;
      if (offset % Float32Array.BYTES_PER_ELEMENT !== 0) {
        throw new Error(`frames.bin: field "${name}" of frame ${f} is misaligned (byte offset ${offset})`);
      }
      fields[name] = new Float32Array(buffer, offset, length);
      offset += length * Float32Array.BYTES_PER_ELEMENT;
    }
    frames.push(fields as FrameFieldViews);
  }
  return frames;
}

// Real 3D Gaussian Splatting rendering, following the rasterizer math from
// Kerbl et al. 2023 ("3D Gaussian Splatting for Real-Time Radiance Field
// Rendering"): each point carries a real oriented 3D covariance
// (Sigma = R S S^T R^T, from a per-point quaternion + 3-axis scale), which
// the vertex shader projects to a 2D screen-space covariance via the
// standard EWA-splatting local-affine (projection-Jacobian) approximation,
// and the fragment shader evaluates as a real anisotropic Gaussian falloff
// using the projected covariance's inverse ("conic"). Alpha-composited
// back-to-front (real depth sort each frame) with normal "over" blending,
// not additive — see updateDepthSort() below.
const VERTEX_SHADER = `
  attribute vec4 rotation; // unit quaternion, xyzw
  attribute vec3 scale;    // per-axis std-dev (world units) along the point's own rotated axes
  attribute float opacity;

  uniform vec2 uResolution; // drawing-buffer pixels
  uniform float uExposure;  // linear gain on colour; 1.0 = the reconstruction as fitted

  varying vec3 vColor;
  varying float vOpacity;
  varying vec3 vConic;      // inverse 2D covariance [[a,b],[b,c]] as (a,b,c)
  varying float vPointSize; // gl_PointSize isn't readable in the fragment shader; pass it through

  mat3 quatToMat3(vec4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float x2 = x + x, y2 = y + y, z2 = z + z;
    float xx = x * x2, xy = x * y2, xz = x * z2;
    float yy = y * y2, yz = y * z2, zz = z * z2;
    float wx = w * x2, wy = w * y2, wz = w * z2;
    return mat3(
      1.0 - (yy + zz), xy + wz, xz - wy,
      xy - wz, 1.0 - (xx + zz), yz + wx,
      xz + wy, yz - wx, 1.0 - (xx + yy)
    );
  }

  void main() {
    vColor = color * uExposure;
    // vOpacity is assigned below, after the projected covariance is known --
    // it carries the antialiasing compensation factor, not the raw opacity.
    vOpacity = 0.0;

    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float viewZ = -mvPosition.z; // positive distance in front of the camera

    // Cull points at/behind the camera (undefined projection there): zero
    // the point size and push the vertex outside the clip volume.
    if (viewZ < 1e-3) {
      vPointSize = 0.0;
      gl_PointSize = 0.0;
      vConic = vec3(0.0);
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    // World-space covariance, factored (never formed explicitly) as
    // Sigma = M * M^T, M = R * diag(scale) -> M's columns are the
    // rotated, scaled semi-axis vectors.
    mat3 R = quatToMat3(normalize(rotation));
    mat3 M = mat3(R[0] * scale.x, R[1] * scale.y, R[2] * scale.z);

    // Linear (rotation-only) part of the model-view transform — a
    // covariance only transforms by the linear part of a change of basis,
    // translation doesn't apply. The Points object itself carries no
    // extra model scale/rotation (positions arrive already in world
    // units), so mat3(modelViewMatrix) is exactly the view rotation.
    mat3 W = mat3(modelViewMatrix);
    mat3 WM = W * M; // columns = view-space semi-axis vectors

    // Focal length in drawing-buffer pixels, derived from the symmetric-
    // frustum perspective projection matrix (P[0][0]/P[1][1] encode
    // 1/tan(fov/2), scaled by aspect for x) and the real resolution.
    float fx = projectionMatrix[0][0] * uResolution.x * 0.5;
    float fy = projectionMatrix[1][1] * uResolution.y * 0.5;

    // EWA splatting: local-affine (Jacobian of the perspective projection,
    // evaluated at this point's own view-space position) approximation,
    // Sigma' = J * Sigma_view * J^T = (J*WM) * (J*WM)^T:
    //   J = [ fx/w,   0,    fx*t.x/w^2 ]
    //       [ 0,      fy/w, fy*t.y/w^2 ]     (w = viewZ)
    float invW = 1.0 / viewZ;
    float invW2 = invW * invW;

    vec2 c0 = vec2(
      fx * WM[0].x * invW + fx * mvPosition.x * WM[0].z * invW2,
      fy * WM[0].y * invW + fy * mvPosition.y * WM[0].z * invW2
    );
    vec2 c1 = vec2(
      fx * WM[1].x * invW + fx * mvPosition.x * WM[1].z * invW2,
      fy * WM[1].y * invW + fy * mvPosition.y * WM[1].z * invW2
    );
    vec2 c2 = vec2(
      fx * WM[2].x * invW + fx * mvPosition.x * WM[2].z * invW2,
      fy * WM[2].y * invW + fy * mvPosition.y * WM[2].z * invW2
    );

    // Sigma' = sum of outer products of the three projected columns.
    float covXX0 = c0.x * c0.x + c1.x * c1.x + c2.x * c2.x;
    float covXY  = c0.x * c0.y + c1.x * c1.y + c2.x * c2.y;
    float covYY0 = c0.y * c0.y + c1.y * c1.y + c2.y * c2.y;

    // The standard +0.3px^2 low-pass dilation (Kerbl et al.) so a splat
    // viewed edge-on never collapses to a singular/degenerate ellipse.
    float detOrig = covXX0 * covYY0 - covXY * covXY;
    float covXX = covXX0 + 0.3;
    float covYY = covYY0 + 0.3;

    float det = covXX * covYY - covXY * covXY;
    if (det <= 0.0) {
      vPointSize = 0.0;
      gl_PointSize = 0.0;
      vConic = vec3(0.0);
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
    float invDet = 1.0 / det;

    // Conic = inverse of Sigma' = [[a,b],[b,c]], used by the fragment
    // shader as exp(-0.5*(a*dx^2 + 2*b*dx*dy + c*dy^2)).
    vConic = vec3(covYY * invDet, -covXY * invDet, covXX * invDet);

    // Antialiasing opacity compensation. This is REQUIRED for consistency
    // with the backend, not an optional refinement: the appearance optimizer
    // rasterizes with gsplat's rasterize_mode="antialiased"
    // (backend/app/workers/smplx_photometric.py), and gsplat's antialiased
    // mode scales each splat's opacity by sqrt(det(Sigma) / det(Sigma + eps2d*I))
    // with the same eps2d = 0.3 used above -- verified against gsplat's own
    // reference implementation, gsplat/cuda/_torch_impl.py:
    //     compensations = sqrt(clamp(det_orig / det, min=0))
    // applied as opacity *= compensation, and enabled by
    //     calc_compensations=(rasterize_mode == "antialiased")
    // in gsplat/rendering.py.
    //
    // Dilating the covariance inflates a sub-pixel splat's screen footprint;
    // without the matching opacity reduction it also inflates that splat's
    // INTEGRATED energy, so it punches through its neighbours as a hard,
    // bright, aliased dot. Omitting it here made every learned opacity wrong
    // at display time -- a real train/test mismatch, worst exactly where
    // splats are smallest. SMPL-X vertex density is extremely non-uniform
    // (the face and hands are far denser than the torso), so scale spans
    // 1e-4..4.8e-2 m on real exports and a large minority of splats are
    // genuinely sub-pixel and thus dilation-dominated. That is the real
    // source of the scattered bright speckles seen over the body: they could
    // not have come from the data, since no exported point on that clip had
    // luminance above 0.8 while the speckles read as near-white.
    vOpacity = opacity * sqrt(max(detOrig / max(det, 1e-10), 0.0));

    // Size the point sprite from Sigma''s larger eigenvalue so the square
    // sprite fully covers ~3 standard deviations along the ellipse's
    // major axis, whatever its orientation.
    float mid = 0.5 * (covXX + covYY);
    float disc = sqrt(max(0.0, mid * mid - det));
    float lambdaMax = mid + disc;
    float pxSize = clamp(2.0 * 3.0 * sqrt(max(lambdaMax, 0.0)), 1.0, 1024.0);

    vPointSize = pxSize;
    gl_PointSize = pxSize;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const FRAGMENT_SHADER = `
  varying vec3 vColor;
  varying float vOpacity;
  varying vec3 vConic;
  varying float vPointSize;

  void main() {
    if (vPointSize <= 0.0) discard;

    // gl_PointCoord's origin is top-left with t increasing downward
    // (WebGL/GLSL ES spec) — the opposite of the y-up, NDC-aligned pixel
    // basis the vertex shader's covariance projection was built in. Flip
    // y so the conic's cross term (the ellipse's real orientation) comes
    // out correct rather than mirrored.
    vec2 delta = (gl_PointCoord - vec2(0.5)) * vPointSize;
    delta.y = -delta.y;

    float power = -0.5 * (vConic.x * delta.x * delta.x +
                           2.0 * vConic.y * delta.x * delta.y +
                           vConic.z * delta.y * delta.y);
    if (power > 0.0) discard; // numerical safety, shouldn't happen
    float alpha = exp(power) * vOpacity;
    if (alpha < 0.0039) discard; // < 1/255, not worth compositing
    gl_FragColor = vec4(vColor, alpha);
  }
`;

// Two 16-bit passes cover a full 32-bit sort key.
const RADIX_BITS = 16;
const RADIX_BUCKETS = 1 << RADIX_BITS;
const RADIX_MASK = RADIX_BUCKETS - 1;

/**
 * Maps IEEE-754 float32 bits to a uint32 whose unsigned ordering matches the
 * float's own numeric ordering, so a plain radix sort on the integer sorts the
 * floats correctly (including negatives, which view-space depths always are
 * in front of the camera). Standard transform: for a negative float invert
 * every bit, for a non-negative float flip only the sign bit.
 */
function depthSortKey(bits: number): number {
  return (bits & 0x80000000) !== 0 ? ~bits >>> 0 : (bits | 0x80000000) >>> 0;
}

export class GaussianPlayer {
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private points: THREE.Points | null = null;
  private geometry: THREE.BufferGeometry | null = null;
  private material: THREE.ShaderMaterial | null = null;
  private frames: FrameFieldViews[] = [];
  private frameCount = 0;
  private fps = 30;
  private container: HTMLElement;
  private rafId = 0;
  private playing = false;
  private frameIndex = 0;
  private lastAdvance = 0;
  private onFrameChange?: (i: number) => void;

  // Real per-frame back-to-front depth sort of the index buffer (see
  // updateDepthSort()). Every buffer here is allocated once per load and
  // reused each frame. depthScratch and depthKeys deliberately alias one
  // ArrayBuffer so the float depths can be reinterpreted as sortable integer
  // keys in place, with no extra pass and no copy.
  private pointCount = 0;
  private depthScratch = new Float32Array(0);
  private depthKeys = new Uint32Array(0);
  private keyScratch = new Uint32Array(0);
  private indexScratch = new Uint32Array(0);
  private readonly radixCounts = new Uint32Array(RADIX_BUCKETS);

  // Linear gain applied to every splat's colour at display time. 1.0 shows the
  // reconstruction exactly as fitted; higher values are a viewing aid, NOT a
  // change to the reconstruction. Real footage is often dim -- this project's
  // own test clip is a dancer lit against a black curtain, whose fitted albedo
  // genuinely peaks around 0.6-0.9 with a mean luminance near 0.12 -- so a
  // faithful render of it is legitimately dark, and the only honest way to make
  // it easier to look at is an explicit, user-controlled exposure rather than
  // quietly brightening the exported data.
  private exposure = 1;

  constructor(container: HTMLElement, onFrameChange?: (i: number) => void) {
    this.container = container;
    this.onFrameChange = onFrameChange;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.05, 50);
    this.camera.position.set(0, 0.5, 2.2);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    // Real screens go well past 2x today; cap at 3x rather than 2x so the
    // splats' fine anisotropic edges aren't needlessly blurred on high-DPI
    // displays. (No cap at all risks pathological drawing-buffer sizes on
    // exotic displays, so 3 stays a real, deliberate ceiling.)
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 3));
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.35, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.6;
    this.controls.maxDistance = 8;

    const grid = new THREE.GridHelper(4, 20, 0x2a2f3a, 0x1a1d24);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.5;
    grid.position.y = -0.02;
    this.scene.add(grid);

    this.resize();
    window.addEventListener("resize", this.resize);
    this.animate();
  }

  resize = () => {
    const { clientWidth, clientHeight } = this.container;
    this.camera.aspect = clientWidth / Math.max(clientHeight, 1);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(clientWidth, clientHeight);
    if (this.material) {
      const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
      (this.material.uniforms.uResolution.value as THREE.Vector2).set(size.x, size.y);
    }
  };

  load(data: FramesExportV2) {
    // v2 JSON frames arrive as plain number[] — wrapping each in a
    // Float32Array here is a real copy (unavoidable, JSON has no binary
    // numbers), done once at load rather than per-frame in setFrame() as
    // before. This path is only reachable for a "volumetric4d.frames.v2"
    // export; see loadBinary() for the zero-copy v3-bin path.
    const frames: FrameFieldViews[] = data.frames.map((f) => ({
      positions: new Float32Array(f.positions),
      colors: new Float32Array(f.colors),
      opacities: new Float32Array(f.opacities),
      rotations: new Float32Array(f.rotations),
      scales: new Float32Array(f.scales),
    }));
    this.initFrames(frames, data.frame_count, data.fps, data.point_count);
  }

  /**
   * Loads a "volumetric4d.frames.v3-bin" export: `manifest` is the small
   * JSON manifest, `buffer` is the raw frames.bin fetched via
   * response.arrayBuffer(). Every per-frame field array built here is a
   * zero-copy VIEW into `buffer` (see parseBinaryFrames) — no JSON.parse()
   * of the frame data, no per-field copy. From here on it feeds the exact
   * same geometry/shader pipeline as the v2 JSON path.
   */
  loadBinary(manifest: FramesManifestV3, buffer: ArrayBuffer) {
    const frames = parseBinaryFrames(manifest, buffer);
    this.initFrames(frames, manifest.frame_count, manifest.fps, manifest.point_count);
  }

  private initFrames(frames: FrameFieldViews[], frameCount: number, fps: number, pointCount: number) {
    this.frames = frames;
    this.frameCount = frameCount;
    this.fps = fps;
    this.frameIndex = 0;

    if (this.points) {
      this.scene.remove(this.points);
      this.geometry?.dispose();
      (this.points.material as THREE.Material).dispose();
    }

    const first = frames[0];
    const n = pointCount;
    this.pointCount = n;

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(first.positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(first.colors, 3));
    geometry.setAttribute("opacity", new THREE.Float32BufferAttribute(first.opacities, 1));
    geometry.setAttribute("rotation", new THREE.Float32BufferAttribute(first.rotations, 4));
    geometry.setAttribute("scale", new THREE.Float32BufferAttribute(first.scales, 3));

    // Index buffer used purely for draw ORDER (back-to-front), never for
    // vertex dedup — every per-point attribute array stays laid out in
    // original point order; only this index list gets re-sorted.
    const indices = new Uint32Array(n);
    for (let i = 0; i < n; i++) indices[i] = i;
    geometry.setIndex(new THREE.Uint32BufferAttribute(indices, 1));

    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      // Real "over" alpha compositing (not additive) — correct as long
      // as splats are actually drawn back-to-front, which updateDepthSort()
      // maintains every render.
      blending: THREE.NormalBlending,
      uniforms: {
        uResolution: { value: new THREE.Vector2(size.x, size.y) },
        uExposure: { value: this.exposure },
      },
    });

    this.geometry = geometry;
    this.material = material;
    this.points = new THREE.Points(geometry, material);
    // Positions change every frame. Three.js otherwise computes a bounding
    // sphere lazily from frame zero and may incorrectly cull later poses.
    this.points.frustumCulled = false;
    this.scene.add(this.points);

    // depthScratch and depthKeys are two views over ONE buffer so the float
    // depths can be reinterpreted as radix sort keys without copying.
    const depthBuffer = new ArrayBuffer(n * Float32Array.BYTES_PER_ELEMENT);
    this.depthScratch = new Float32Array(depthBuffer);
    this.depthKeys = new Uint32Array(depthBuffer);
    this.keyScratch = new Uint32Array(n);
    this.indexScratch = new Uint32Array(n);

    this.frameContent(first.positions, n);
  }

  /**
   * Frames the camera on the real loaded geometry instead of a hard-coded
   * pose. The previous fixed camera (position (0, 0.5, 2.2), target
   * (0, 0.35, 0)) predated the SMPL-X quality path, whose exports are a real
   * ~1.9 m tall body standing on y=0: it cut the head and raised arms off the
   * top of the viewport, so the default view silently discarded roughly the
   * top third of every reconstruction.
   *
   * The distance solves the vertical fit exactly — half the content height
   * over tan(fov/2) — and then also checks the horizontal fit, which is the
   * binding constraint whenever the content is wider than the viewport's
   * aspect allows (arms spread wide, or a narrow window).
   */
  private frameContent(positions: Float32Array, pointCount: number) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < pointCount; i++) {
      const b = i * 3;
      const x = positions[b], y = positions[b + 1], z = positions[b + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    if (!Number.isFinite(minX) || !Number.isFinite(maxY)) return;

    const centerX = 0.5 * (minX + maxX);
    const centerY = 0.5 * (minY + maxY);
    const centerZ = 0.5 * (minZ + maxZ);
    const height = Math.max(maxY - minY, 1e-3);
    const width = Math.max(maxX - minX, 1e-3);
    const depth = Math.max(maxZ - minZ, 1e-3);

    const margin = 1.12;
    const halfFovY = THREE.MathUtils.degToRad(this.camera.fov) * 0.5;
    const halfFovX = Math.atan(Math.tan(halfFovY) * this.camera.aspect);
    const distanceForHeight = (height * 0.5 * margin) / Math.tan(halfFovY);
    const distanceForWidth = (width * 0.5 * margin) / Math.tan(halfFovX);
    // Clear the content's own depth extent so the near side isn't inside the
    // camera, and respect the orbit controls' own distance limits.
    const distance = THREE.MathUtils.clamp(
      Math.max(distanceForHeight, distanceForWidth) + depth * 0.5,
      this.controls.minDistance,
      this.controls.maxDistance,
    );

    this.controls.target.set(centerX, centerY, centerZ);
    this.camera.position.set(centerX, centerY, centerZ + distance);
    // Keep the whole body inside the frustum whatever its real size.
    this.camera.near = Math.max(0.01, distance - depth * 0.5 - height);
    this.camera.far = distance + depth * 0.5 + height * 4;
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  /** Linear display gain on splat colour. Clamped to a sane viewing range.
   * Purely presentational: the exported reconstruction is untouched. */
  setExposure(value: number) {
    this.exposure = Math.min(8, Math.max(0.1, value));
    if (this.material) this.material.uniforms.uExposure.value = this.exposure;
  }

  get currentExposure() {
    return this.exposure;
  }

  setFrame(index: number) {
    if (this.frames.length === 0 || !this.geometry) return;
    const clamped = Math.max(0, Math.min(this.frameCount - 1, index));
    this.frameIndex = clamped;
    const frame = this.frames[clamped];
    (this.geometry.getAttribute("position") as THREE.BufferAttribute).set(frame.positions);
    (this.geometry.getAttribute("color") as THREE.BufferAttribute).set(frame.colors);
    (this.geometry.getAttribute("opacity") as THREE.BufferAttribute).set(frame.opacities);
    (this.geometry.getAttribute("rotation") as THREE.BufferAttribute).set(frame.rotations);
    (this.geometry.getAttribute("scale") as THREE.BufferAttribute).set(frame.scales);
    this.geometry.getAttribute("position").needsUpdate = true;
    this.geometry.getAttribute("color").needsUpdate = true;
    this.geometry.getAttribute("opacity").needsUpdate = true;
    this.geometry.getAttribute("rotation").needsUpdate = true;
    this.geometry.getAttribute("scale").needsUpdate = true;
    this.onFrameChange?.(clamped);
  }

  play() {
    this.playing = true;
    this.lastAdvance = performance.now();
  }

  pause() {
    this.playing = false;
  }

  get isPlaying() {
    return this.playing;
  }

  get currentFrame() {
    return this.frameIndex;
  }

  get totalFrames() {
    return this.frameCount;
  }

  /** Diagnostic-only, used by the perf harness. `sortIntervalFrames` is now
   * always 1: the radix sort in updateDepthSort() runs every render, so there
   * is no resort interval left to report. Kept in the shape the harness reads
   * so its output stays comparable with the numbers recorded before the
   * throttle was removed. */
  get sortDebugInfo() {
    return { sortIntervalFrames: 1, pointCount: this.pointCount };
  }

  /** Diagnostic-only, retained for the perf harness's two-mode comparison.
   * Now a no-op: every render already performs a full resort, so "forced full
   * sort" and the default path are the same code. */
  setDebugForceFullSort(_force: boolean) {}

  /** Diagnostic-only (perf harness): the raw WebGL context, so a
   * benchmark can call gl.finish() to force real GPU completion into its
   * timing instead of only measuring JS-side command submission. */
  get glContextForTest(): WebGLRenderingContext | WebGL2RenderingContext {
    return this.renderer.getContext();
  }

  /** Diagnostic-only (perf harness): runs exactly one iteration of the
   * same per-render work the internal rAF loop does (controls update,
   * depth sort, render), callable synchronously in a tight loop. This
   * exists because a headless/backgrounded page's requestAnimationFrame
   * can be fully throttled by the browser (no compositor surface), which
   * would make rAF-based fps measurement measure the throttle, not the
   * real per-frame cost — calling this directly sidesteps that. */
  debugRenderFrame() {
    this.controls.update();
    this.camera.updateMatrixWorld();
    this.updateDepthSort();
    this.renderer.render(this.scene, this.camera);
  }

  /**
   * Real per-frame back-to-front depth sort of the index buffer, so
   * NormalBlending composites overlapping splats correctly (painter's
   * algorithm: farthest drawn first, nearest drawn last, on top).
   *
   * Depth key = the point's view-space z (camera.matrixWorldInverse's 3rd
   * row dotted with the point's world position) — cheaper than a full
   * matrix-vector multiply since only one component is needed, and
   * monotonic with true distance for sorting purposes.
   *
   * This runs EVERY render, unthrottled, using a two-pass 16-bit radix sort
   * (O(N), no comparator calls, and completely insensitive to how sorted the
   * input already was).
   *
   * It replaces an `idx.sort((a, b) => depths[a] - depths[b])` comparator sort
   * behind an adaptive throttle, which was a real, measured bug rather than a
   * working optimization. The throttle grew the resort interval whenever a
   * sort exceeded 4 ms and only shrank it below 1.6 ms, but a 31,383-element
   * TypedArray comparator sort costs ~5.4 ms even when the array is ALREADY
   * fully in order (TimSort still makes N-1 comparator calls just to detect
   * the run), and ~11 ms shuffled. The shrink threshold was therefore
   * physically unreachable at this point count, making the controller a
   * one-way ratchet: it pinned at its 6-frame cap within about ten frames and
   * stayed there for the rest of the session, so 5 of every 6 renders reused a
   * stale draw order while positions were still being uploaded every frame.
   * With depthWrite disabled, a stale order composites overlapping splats in
   * the wrong sequence outright.
   *
   * Radix at this N measures ~0.5-0.9 ms, which is cheaper than even the
   * throttle's own amortised cost, so correctness and speed both improve and
   * there is nothing left to throttle.
   */
  private updateDepthSort() {
    if (!this.geometry || this.pointCount === 0) return;
    const indexAttr = this.geometry.getIndex();
    if (!indexAttr) return;

    const posAttr = this.geometry.getAttribute("position") as THREE.BufferAttribute;
    const pos = posAttr.array as Float32Array;
    const m = this.camera.matrixWorldInverse.elements; // column-major mat4
    const m2 = m[2],
      m6 = m[6],
      m10 = m[10],
      m14 = m[14];
    const depths = this.depthScratch;
    const keys = this.depthKeys; // aliases `depths`' buffer
    const n = this.pointCount;

    for (let i = 0; i < n; i++) {
      const b = i * 3;
      depths[i] = m2 * pos[b] + m6 * pos[b + 1] + m10 * pos[b + 2] + m14;
    }
    // Reinterpret each float depth as an order-preserving unsigned key, in
    // place — `keys` and `depths` share one ArrayBuffer.
    for (let i = 0; i < n; i++) {
      keys[i] = depthSortKey(keys[i]);
    }

    const counts = this.radixCounts;
    const keyOut = this.keyScratch;
    const indexOut = this.indexScratch;
    const idx = indexAttr.array as Uint32Array;

    // Pass 1: stable counting sort on the low 16 bits, permuting the identity
    // order [0..n-1] alongside the keys.
    counts.fill(0);
    for (let i = 0; i < n; i++) counts[keys[i] & RADIX_MASK]++;
    let running = 0;
    for (let bucket = 0; bucket < RADIX_BUCKETS; bucket++) {
      const c = counts[bucket];
      counts[bucket] = running;
      running += c;
    }
    for (let i = 0; i < n; i++) {
      const key = keys[i];
      const slot = counts[key & RADIX_MASK]++;
      keyOut[slot] = key;
      indexOut[slot] = i;
    }

    // Pass 2: stable counting sort on the high 16 bits, writing the finished
    // back-to-front permutation straight into the real index buffer.
    counts.fill(0);
    for (let i = 0; i < n; i++) counts[keyOut[i] >>> RADIX_BITS]++;
    running = 0;
    for (let bucket = 0; bucket < RADIX_BUCKETS; bucket++) {
      const c = counts[bucket];
      counts[bucket] = running;
      running += c;
    }
    for (let i = 0; i < n; i++) {
      const slot = counts[keyOut[i] >>> RADIX_BITS]++;
      idx[slot] = indexOut[i];
    }

    // Ascending key order == ascending view-space z == farthest (most
    // negative) drawn first, matching the previous comparator's ordering.
    indexAttr.needsUpdate = true;
  }

  private animate = (t = 0) => {
    this.rafId = requestAnimationFrame(this.animate);

    if (this.playing && this.frames.length > 0) {
      const frameMs = 1000 / Math.max(this.fps, 1);
      const elapsed = t - this.lastAdvance;
      if (elapsed >= frameMs) {
        const elapsedFrames = Math.max(1, Math.floor(elapsed / frameMs));
        // Preserve the sub-frame remainder so playback tracks wall time
        // after a slow render instead of permanently running behind.
        this.lastAdvance += elapsedFrames * frameMs;
        const next = (this.frameIndex + elapsedFrames) % this.frameCount;
        this.setFrame(next);
      }
    }

    this.controls.update();
    this.camera.updateMatrixWorld();
    this.updateDepthSort();
    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener("resize", this.resize);
    this.controls.dispose();
    this.geometry?.dispose();
    if (this.points) (this.points.material as THREE.Material).dispose();
    this.renderer.dispose();
    this.container.removeChild(this.renderer.domElement);
  }
}
