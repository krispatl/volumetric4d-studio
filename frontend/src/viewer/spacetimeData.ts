/** Self-contained native 4DGS format. All times are seconds, rotations xyzw. */
export interface SpacetimeManifest {
  format: "volumetric4d.spacetime.v1";
  point_count: number;
  fps: number;
  duration_seconds: number;
  frame_count: number;
  byte_length: number;
}

export interface SpacetimeData {
  rows: Float32Array;
  count: number;
  fps: number;
  duration: number;
}

export function isSpacetimeManifest(value: { format: string }): value is SpacetimeManifest {
  return value.format === "volumetric4d.spacetime.v1";
}

export function parseSpacetime(buffer: ArrayBuffer): SpacetimeData {
  if (buffer.byteLength < 32) throw new Error("Truncated 4DGS header");
  const view = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 8));
  if (magic !== "V4DGS001" || view.getUint32(8, true) !== 1 ||
      view.getUint32(16, true) !== 1 || view.getUint32(20, true) !== 28) {
    throw new Error("Unsupported native 4DGS format");
  }
  const count = view.getUint32(12, true);
  const fps = view.getFloat32(24, true);
  const duration = view.getFloat32(28, true);
  if (!count || count > 1200000 || buffer.byteLength !== 32 + count * 112 ||
      !Number.isFinite(fps) || fps <= 0 || fps > 240 ||
      !Number.isFinite(duration) || duration <= 0) throw new Error("Invalid 4DGS size or timing");
  const rows = new Float32Array(buffer, 32);
  for (let index = 0; index < count; index++) {
    const offset = index * 28;
    for (let j = 0; j < 28; j++) {
      if (!Number.isFinite(rows[offset+j])) throw new Error("Non-finite 4DGS primitive");
    }
    const norm = Math.hypot(...rows.subarray(offset+6, offset+10));
    if (Math.abs(norm-1) > .001 || rows[offset+10] <= 0 || rows[offset+11] <= 0 ||
        rows[offset+12] <= 0 || rows[offset+27] <= 0 ||
        rows[offset+25] < 0 || rows[offset+25] > 1) throw new Error("Invalid 4DGS covariance or opacity");
  }
  return { rows, count, fps, duration };
}

/** CPU reference for shader conformance tests and sorting. */
export function evaluatePrimitive(rows: Float32Array, index: number, seconds: number,
                                  camera?: readonly number[]) {
  const b = index*28, dt = seconds-rows[b+26];
  const position = [rows[b]+rows[b+3]*dt, rows[b+1]+rows[b+4]*dt, rows[b+2]+rows[b+5]*dt];
  const opacity = rows[b+25]*Math.exp(-.5*(dt/rows[b+27])**2);
  const color = Array.from(rows.subarray(b+13, b+16));
  if (camera) {
    const direction = position.map((v, i) => v-camera[i]);
    const length = Math.max(1e-8, Math.hypot(...direction));
    const basis = [-direction[1], direction[2], -direction[0]].map(v => .4886025119029199*v/length);
    for (let channel = 0; channel < 3; channel++) {
      for (let band = 0; band < 3; band++) color[channel] += basis[band]*rows[b+16+band*3+channel];
      color[channel] = Math.max(0, color[channel]);
    }
  }
  return { position, opacity, color };
}

/** Conservative temporal culling, matching the shader's opacity cutoff exactly. */
export function sortActivePrimitives(rows: Float32Array, seconds: number, viewZ: readonly number[],
                                     order: Uint32Array, depths: Float32Array): number {
  let count=0;
  for(let i=0;i<rows.length/28;i++) {
    const b=i*28, dt=seconds-rows[b+26];
    if(rows[b+25]*Math.exp(-.5*(dt/rows[b+27])**2) < 1/255) continue;
    order[count++]=i;
    depths[i]=viewZ[0]*(rows[b]+rows[b+3]*dt)+viewZ[1]*(rows[b+1]+rows[b+4]*dt)+viewZ[2]*(rows[b+2]+rows[b+5]*dt);
  }
  order.subarray(0,count).sort((a,b)=>depths[a]-depths[b]);
  return count;
}
