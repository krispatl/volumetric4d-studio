export type SelectionReport = {
  source_size: [number, number]; fps: number; previews: number[];
  matte_core_recovery_version?:number;
  diagnostics: {subject_box: [number, number, number, number]}[];
};

export function parseSelectionReport(value: unknown): SelectionReport | null {
  if (!value || typeof value !== "object") return null;
  const d = value as Record<string, unknown>;
  const dimensions = d.source_size;
  if (!Array.isArray(dimensions) || dimensions.length !== 2 ||
      !dimensions.every(n => Number.isInteger(n) && n > 0 && n <= 16384) ||
      typeof d.fps !== "number" || !Number.isFinite(d.fps) || d.fps <= 0 || d.fps > 30 ||
      !Array.isArray(d.previews) || !Array.isArray(d.diagnostics)) return null;
  const [w, h] = dimensions;
  const diagnostics: SelectionReport["diagnostics"] = [];
  for (const row of d.diagnostics.slice(0, 600)) {
    const box = row?.subject_box;
    if (Array.isArray(box) && box.length === 4 && box.every(Number.isFinite) &&
        box[0] >= 0 && box[1] >= 0 && box[2] <= w && box[3] <= h &&
        box[2] > box[0] && box[3] > box[1]) diagnostics.push({subject_box: box as [number, number, number, number]});
  }
  return {
    source_size: dimensions as [number, number], fps: d.fps,
    matte_core_recovery_version:typeof d.matte_core_recovery_version==='number' && Number.isInteger(d.matte_core_recovery_version) && d.matte_core_recovery_version>0?d.matte_core_recovery_version:undefined,
    previews: [...new Set(d.previews.filter(n => Number.isInteger(n) && n >= 0 && n < 600))].slice(0, 3),
    diagnostics,
  };
}
