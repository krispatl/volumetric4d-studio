import * as THREE from "three";
import type { FramesExportV2 } from "../api/client";

// Synthetic "volumetric4d.frames.v2" generator, used only for local
// performance testing while the real backend export isn't available yet
// in this parallel integration phase. Matches the locked contract
// exactly: N constant per session, positions/colors/opacities/rotations
// (unit quaternion xyzw)/scales (3-axis std-dev) all flattened per the
// spec's layout.
//
// Geometric model: points are laid out on a fibonacci sphere (stable
// per-point identity across frames) around a standing-figure-ish center,
// with a slow whole-cloud rotation + breathing radius each frame so
// real per-frame motion (and therefore real depth-sort churn) exists to
// measure against. Each point's rotation quaternion is built so its
// local +Z axis equals the sphere's outward normal at that point in that
// frame -- i.e. axis 2 (scales.z) is the short "surface normal" axis and
// axes 0/1 (scales.x/scales.y) are the long "tangent" axes, exactly the
// oriented-disk ("surfel") shape the v2 contract specifies.
function fibonacciSphereDir(i: number, n: number): THREE.Vector3 {
  const yFrac = 1 - (2 * i) / Math.max(n - 1, 1); // 1..-1
  const radiusAtY = Math.sqrt(Math.max(0, 1 - yFrac * yFrac));
  const golden = Math.PI * (3 - Math.sqrt(5));
  const theta = golden * i;
  return new THREE.Vector3(Math.cos(theta) * radiusAtY, yFrac, Math.sin(theta) * radiusAtY);
}

// Deterministic pseudo-random in [0,1), no Math.random(), so generated
// test data is reproducible across runs.
function hash01(i: number): number {
  const s = Math.sin(i * 12.9898) * 43758.5453;
  return s - Math.floor(s);
}

export function generateSyntheticV2(pointCount: number, frameCount: number, fps: number): FramesExportV2 {
  const dirs: THREE.Vector3[] = [];
  for (let i = 0; i < pointCount; i++) dirs.push(fibonacciSphereDir(i, pointCount));

  const center = new THREE.Vector3(0, 0.9, 0);
  const baseRadius = 0.55;
  const up = new THREE.Vector3(0, 1, 0);
  const localZ = new THREE.Vector3(0, 0, 1);

  const frames: FramesExportV2["frames"] = [];
  for (let f = 0; f < frameCount; f++) {
    const angle = (f / frameCount) * Math.PI * 2; // one full slow rotation over the clip
    const breathing = 1 + 0.05 * Math.sin(((f / frameCount) * Math.PI * 2) * 3);
    const rotY = new THREE.Quaternion().setFromAxisAngle(up, angle);

    const positions = new Array<number>(pointCount * 3);
    const colors = new Array<number>(pointCount * 3);
    const opacities = new Array<number>(pointCount);
    const rotations = new Array<number>(pointCount * 4);
    const scales = new Array<number>(pointCount * 3);

    for (let i = 0; i < pointCount; i++) {
      const dir = dirs[i].clone().applyQuaternion(rotY);
      const r = baseRadius * (0.85 + 0.15 * hash01(i)) * breathing;
      const pos = center.clone().addScaledVector(dir, r);

      positions[i * 3] = pos.x;
      positions[i * 3 + 1] = pos.y;
      positions[i * 3 + 2] = pos.z;

      // Surface-tangent surfel: local +Z -> outward normal (dir).
      const q = new THREE.Quaternion().setFromUnitVectors(localZ, dir);
      rotations[i * 4] = q.x;
      rotations[i * 4 + 1] = q.y;
      rotations[i * 4 + 2] = q.z;
      rotations[i * 4 + 3] = q.w;

      // Two long tangent axes, one short normal axis -- an oriented disk,
      // not a sphere.
      const tangentScale = 0.03 + 0.01 * hash01(i * 7 + 1);
      const normalScale = 0.005 + 0.002 * hash01(i * 13 + 3);
      scales[i * 3] = tangentScale;
      scales[i * 3 + 1] = tangentScale;
      scales[i * 3 + 2] = normalScale;

      const hue = (i / pointCount + f / frameCount * 0.1) % 1;
      const c = new THREE.Color().setHSL(hue, 0.55, 0.5);
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;

      // Simulate occasional dimmed opacity (pose tracking lost that
      // point/frame), same semantics as v1.
      opacities[i] = (i + f) % 53 === 0 ? 0.35 : 1.0;
    }

    frames.push({ positions, colors, opacities, rotations, scales });
  }

  return {
    format: "volumetric4d.frames.v2",
    frame_count: frameCount,
    fps,
    point_count: pointCount,
    frames,
  };
}
