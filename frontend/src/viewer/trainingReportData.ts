export interface QualityMetrics {
  masked_psnr_db?: number;
  alpha_iou?: number;
  boundary_f1_2px?: number;
  alpha_spill_per_foreground_pixel?: number;
  frames: {frame:number;alpha_iou?:number;camera?:string}[];
}
export interface TrainingReport {
  point_count: number;
  selected_step: number;
  actual_training_crop_sizes: Record<string, [number, number]>;
  peak_cuda_allocated_mib?: number;
  training_config: { adaptive: boolean; fidelity: boolean; fidelity_revision?:number;render_size?:number;detail_size?:number };
  detail_patch_steps?: number;
  resumed_from_step?: number;
  camera_model?: string;
  camera_training_updates?: Record<string,number>;
  effective_patch_size?: number;
  validation_preview_cameras?: {image:number;camera:string;frame:number}[];
  validation_preview_frames?: number[];
  final_validation?: QualityMetrics;
  fitted_observations?: QualityMetrics;
  diagnostic_phase?: 'all_observations_fit';
  matte_core_recovery_version?:number;
}

const object = (value: unknown): Record<string, unknown> => value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? value : undefined;
const cameraId = (value: unknown): value is string => typeof value === 'string' && /^[a-zA-Z0-9_-]{1,64}$/.test(value);
const imageSize = (value: unknown) => typeof value === 'number' && Number.isInteger(value) && value>0 && value<=4096 ? value : undefined;
const frameIndex = (value: unknown): value is number => typeof value === 'number' && Number.isInteger(value) && value>=0 && value<600;

/** Multi-view jobs must never expose monocular rebuilding or finishing actions. */
export function isCalibratedMultiview(report: TrainingReport): boolean {
  return report.camera_model === 'calibrated_pinhole';
}

function parseMetrics(value:unknown):QualityMetrics|undefined {
  const validation=object(value);
  if(!Array.isArray(validation.frames))return undefined;
  return {
    masked_psnr_db:finite(validation.masked_psnr_db),alpha_iou:finite(validation.alpha_iou),
    boundary_f1_2px:finite(validation.boundary_f1_2px),
    alpha_spill_per_foreground_pixel:finite(validation.alpha_spill_per_foreground_pixel),
    frames:validation.frames.slice(0,600).map(object).filter(row=>typeof row.frame==='number' && Number.isInteger(row.frame) && row.frame>=0 && row.frame<600).map(row=>({
      frame:row.frame as number,
      ...(cameraId(row.camera)?{camera:row.camera}:{}),
      ...(finite(row.alpha_iou)!==undefined && (row.alpha_iou as number)>=0 && (row.alpha_iou as number)<=1?{alpha_iou:row.alpha_iou as number}:{}),
    })),
  };
}

/** A missing/corrupt optional report must not take down a valid scene viewer. */
export function parseTrainingReport(value: unknown): TrainingReport | null {
  const data=object(value), count=finite(data.point_count), step=finite(data.selected_step);
  if (count === undefined || !Number.isInteger(count) || count < 1 || count > 1200000 ||
      step === undefined || !Number.isInteger(step) || step < 0) return null;
  const sizes: Record<string,[number,number]> = {};
  for (const [key,size] of Object.entries(object(data.actual_training_crop_sizes)).slice(0,600)) {
    if (Array.isArray(size) && size.length === 2 && size.every(v => typeof v === "number" && Number.isInteger(v) && v > 0 && v <= 4096)) sizes[key]=[size[0],size[1]];
  }
  const updates=Object.fromEntries(Object.entries(object(data.camera_training_updates)).filter(([key,value])=>
    cameraId(key) && typeof value==='number' && Number.isSafeInteger(value) && value>=0 && value<=10000000).slice(0,4)) as Record<string,number>;
  const previews=Array.isArray(data.validation_preview_cameras) ? data.validation_preview_cameras.map(object).filter(row=>
    frameIndex(row.image) && cameraId(row.camera) && frameIndex(row.frame)).slice(0,4).map(row=>({image:row.image as number,camera:row.camera as string,frame:row.frame as number})) : undefined;
  return {
    point_count:count, selected_step:step, actual_training_crop_sizes:sizes,
    peak_cuda_allocated_mib:finite(data.peak_cuda_allocated_mib),
    training_config:{adaptive:object(data.training_config).adaptive === true, fidelity:object(data.training_config).fidelity === true,
      fidelity_revision:finite(object(data.training_config).fidelity_revision),
      render_size:imageSize(object(data.training_config).render_size),detail_size:imageSize(object(data.training_config).detail_size)},
    detail_patch_steps:finite(data.detail_patch_steps), resumed_from_step:finite(data.resumed_from_step),
    camera_model:typeof data.camera_model === 'string' ? data.camera_model : undefined,
    camera_training_updates:Object.keys(updates).length ? updates : undefined,
    effective_patch_size:imageSize(data.effective_patch_size),
    validation_preview_cameras:previews,
    validation_preview_frames:Array.isArray(data.validation_preview_frames) ?
      [...new Set(data.validation_preview_frames.filter((v):v is number=>typeof v === 'number' && Number.isInteger(v) && v>=0 && v<600))].slice(0,6) : undefined,
    final_validation:parseMetrics(data.final_validation),
    fitted_observations:parseMetrics(data.fitted_observations),
    diagnostic_phase:data.diagnostic_phase==='all_observations_fit'?'all_observations_fit':undefined,
    matte_core_recovery_version:finite(data.matte_core_recovery_version),
  };
}
