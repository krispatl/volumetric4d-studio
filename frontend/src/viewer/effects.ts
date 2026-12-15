/** Non-destructive display recipes. No edits to the trained model. */
export type EffectName = "classic" | "fine" | "dust" | "echo";
export interface EffectRecipe { version: 1; effect: EffectName; strength: number }
export const DEFAULT_RECIPE: EffectRecipe = { version: 1, effect: "classic", strength: .65 };
export const EFFECTS: { id: EffectName; name: string; description: string }[] = [
  { id: "classic", name: "Classic Splat", description: "The original renderer, unchanged." },
  { id: "fine", name: "Fine Splat", description: "Tighter Gaussian footprints. A display treatment, not recovered source detail." },
  { id: "dust", name: "Dust", description: "A stable constellation of fine, selectively scattered particles." },
  { id: "echo", name: "Echo", description: "Two fading moments behind the performance, sorted together in 3D." },
];

export function normalizeRecipe(value: unknown): EffectRecipe {
  if (!value || typeof value !== "object") return { ...DEFAULT_RECIPE };
  const r = value as Partial<EffectRecipe>;
  if (r.version !== 1 || !EFFECTS.some(e => e.id === r.effect)) return { ...DEFAULT_RECIPE };
  return { version: 1, effect: r.effect!, strength: typeof r.strength === "number" && Number.isFinite(r.strength)
    ? Math.max(0, Math.min(1, r.strength)) : DEFAULT_RECIPE.strength };
}

export function sampleWeight(layer: number, strength: number) { return layer === 0 ? 1 : (.3 / layer) * strength; }
export function sampleTime(time: number, layer: number, strength: number) { return time - layer * (.08 + .32 * strength); }

/** Integer hash: particle membership never flickers between frames or GPUs. */
export function dustKeep(index: number, strength: number) {
  let h = Math.imul(index + 1, 0x45d9f3b); h = Math.imul(h ^ (h >>> 16), 0x45d9f3b);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296 >= .8 * strength;
}

/** Encoded ids = layer * primitiveCount + id. Global sorting is essential:
 * drawing translucent echoes as separate passes gives incorrect occlusion. */
export function sortEffectPrimitives(rows: Float32Array, time: number, viewZ: readonly number[],
  recipe: EffectRecipe, order: Uint32Array, depths: Float32Array) {
  const n = rows.length / 28, layers = recipe.effect === "echo" ? 3 : 1;
  let count = 0;
  for (let layer = 0; layer < layers; layer++) {
    const t = sampleTime(time, layer, recipe.strength);
    if (t < 0) continue; // Do not invent history before the capture starts.
    const weight = sampleWeight(layer, recipe.strength);
    for (let i = 0; i < n; i++) {
      if (recipe.effect === "dust" && !dustKeep(i, recipe.strength)) continue;
      const b = i * 28, dt = t - rows[b + 26];
      if (weight * rows[b + 25] * Math.exp(-.5 * (dt / rows[b + 27]) ** 2) < 1 / 255) continue;
      const encoded = layer * n + i;
      order[count++] = encoded;
      depths[encoded] = viewZ[0] * (rows[b] + rows[b + 3] * dt) + viewZ[1] * (rows[b + 1] + rows[b + 4] * dt)
        + viewZ[2] * (rows[b + 2] + rows[b + 5] * dt);
    }
  }
  order.subarray(0, count).sort((a, b) => depths[a] - depths[b]);
  return count;
}
