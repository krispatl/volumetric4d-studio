import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, API_BASE } from "../api/client";
import { isCalibratedMultiview, parseTrainingReport, type TrainingReport } from "./trainingReportData";

/** Diagnostics never prevent a valid model from loading. Older reports work too. */
export function TrainingDiagnostics({ id }: { id: string }) {
  const [report, setReport] = useState<TrainingReport | null>(null);
  const [open, setOpen] = useState(false);
  const [busy,setBusy]=useState(false),[error,setError]=useState<string|null>(null);
  const request=useRef<AbortController|null>(null);
  const navigate=useNavigate();
  const [pointBudget,setPointBudget]=useState(400000);
  const [geometryProvider,setGeometryProvider]=useState("smplx");
  const [initialization,setInitialization]=useState<'body'|'sharp'>('body');
  useEffect(()=>()=>request.current?.abort(),[id]);
  async function rebuild(){
    if(request.current && !request.current.signal.aborted)return;
    const controller=new AbortController();request.current=controller;setBusy(true);setError(null);
    try{
      const session=await api.rebuildFidelity(id,pointBudget,geometryProvider,controller.signal,initialization);
      if(!controller.signal.aborted)navigate(`/sessions/${session.id}`);
    }catch(e){if(!controller.signal.aborted)setError(e instanceof Error?e.message:'Could not start rebuild');}
    finally{if(!controller.signal.aborted){setBusy(false);request.current=null;}}
  }
  async function refine(){
    if(request.current && !request.current.signal.aborted)return;
    const controller=new AbortController();request.current=controller;setBusy(true);setError(null);
    try{
      const session=await api.refineFidelity(id,controller.signal);
      if(!controller.signal.aborted)navigate(`/sessions/${session.id}`);
    }catch(e){if(!controller.signal.aborted)setError(e instanceof Error?e.message:'Could not start finishing');}
    finally{if(!controller.signal.aborted){setBusy(false);request.current=null;}}
  }
  useEffect(() => {
    // Viewer keys this component by session id, resetting state on navigation.
    const controller = new AbortController();
    fetch(api.trainingReportUrl(id), { signal: controller.signal })
      .then(r => { if (!r.ok) throw new Error("Report unavailable"); return r.json(); })
      .then(value => { if (!controller.signal.aborted) setReport(parseTrainingReport(value)); })
      .catch(() => { /* Report is optional. */ });
    return () => controller.abort();
  }, [id]);
  if (!report) return null;
  const multi = isCalibratedMultiview(report);
  const sizes = Object.values(report.actual_training_crop_sizes ?? {}).map(size => Math.max(...size));
  const fitted=report.diagnostic_phase==='all_observations_fit';
  const validation = fitted ? report.fitted_observations : report.final_validation;
  const weakFrames=validation?.frames.filter(frame=>frame.alpha_iou !== undefined && frame.alpha_iou<.6) ?? [];
  const hasWhite = typeof validation?.alpha_spill_per_foreground_pixel === "number";
  const previewFrames = report.validation_preview_frames ?? validation?.frames.slice(0,3).map(row=>row.frame) ?? [];
  const previews = multi ? report.validation_preview_cameras ?? [] : previewFrames.map(frame=>({image:frame,frame,camera:undefined}));
  const number = (value: number | undefined, digits = 2) => typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
  return <details className="panel" style={{ padding:"10px 14px", marginBottom:12, fontSize:12 }} onToggle={e => setOpen(e.currentTarget.open)}>
    <summary style={{ cursor:"pointer" }}>Quality diagnostics · {report.point_count?.toLocaleString()} splats
      {sizes.length > 0 && ` · ${Math.max(...sizes)}px actual crop`}
      {multi ? " · Fidelity MV1 · calibrated cameras" : report.training_config?.fidelity ? " · Fidelity" : report.training_config?.adaptive && " · adaptive"}
      {weakFrames.length>0 && ` · review ${weakFrames.length} weak frame${weakFrames.length===1 ? "" : "s"}`}
    </summary>
    {open && <div style={{ maxHeight:300, overflowY:"auto", paddingTop:8 }}>
      {!multi && report.training_config.fidelity && <fieldset disabled={busy} style={{marginBottom:12}}>
        <legend>New Fidelity R5 reconstruction · original preserved</legend>
        <label>Stored model budget <select value={pointBudget} onChange={e=>setPointBudget(Number(e.target.value))}>
          <option value={400000}>400K · comparison baseline</option><option value={800000}>800K · more detail</option><option value={1200000}>1.2M · maximum candidate</option>
        </select></label>{" "}
        <label>Geometry guide <select value={geometryProvider} onChange={e=>setGeometryProvider(e.target.value)}>
          <option value="smplx">SMPL-X</option><option value="sam3d_body">SAM 3D Body · experimental</option>
        </select></label>{" "}
        <button className="btn" onClick={()=>void rebuild()}>{busy?'Queuing…':'Rebuild from original clip'}</button>
        <label> Initialization <select value={initialization} onChange={e=>setInitialization(e.target.value as 'body'|'sharp')}>
          <option value="body">Current Fidelity</option><option value="sharp">Fidelity + SHARP · Experimental research</option>
        </select></label>
        {initialization==='sharp' && <p>Non-commercial research only. Uses perspective SHARP geometry and temporal training; preserves this capture. Not a proven quality upgrade.</p>}
        <p>Reuses your selected performer and time range. Runs on the dedicated Fidelity work volume; at least 15 GB free required. SAM supplies estimated body geometry, not invented skin or clothing detail. Neither option promises unseen-view accuracy.</p>
      </fieldset>}
      {!multi && report.training_config.fidelity_revision===3 && <p><button className="btn" disabled={busy} onClick={refine}>{busy?'Queuing finishing…':'Refine Fidelity + Pico'}</button> Creates a new capture; preserves this original. Fits all source frames and optimizes both mobile budgets.</p>}
      {error && <p role="alert">{error}</p>}
      <p>Checkpoint {report.selected_step} · peak training CUDA allocation {number(report.peak_cuda_allocated_mib === undefined ? undefined : report.peak_cuda_allocated_mib/1024)} GiB.
        {sizes.length > 0 && ` Training crops: ${Math.min(...sizes)}–${Math.max(...sizes)}px on the longest side. A 4K render does not add missing source detail.`}</p>
      {!multi && report.training_config.fidelity && <p>{number(report.detail_patch_steps,0)} original-resolution patch steps.
        {(report.resumed_from_step ?? 0)>0 && ` Recovered optimizer state from step ${report.resumed_from_step}.`}
        {" "}Full-frame supervision progresses up to 2048px; detail patches use up to 4096px source crops, without upscaling.</p>}
      {multi && <>
        <p>One model supervised by every calibrated perspective camera, using corrected lens distortion and view-independent captured color. No monocular repainting or finishing pass.</p>
        <p>Configured evaluation limit: {number(report.training_config.render_size,0)}px. Training patches: at most {number(report.effective_patch_size,0)}px, sampled from source images up to {number(report.training_config.detail_size,0)}px without upscaling.
          {(report.resumed_from_step ?? 0)>0 && ` Recovered optimizer state from step ${report.resumed_from_step}.`}</p>
        {report.camera_training_updates && <p>Training updates: {Object.entries(report.camera_training_updates).map(([camera,updates])=>`${camera}: ${updates.toLocaleString()}`).join(' · ')}.</p>}
        <p>To train another budget, return to the multi-camera take. Calibration and synchronized observations must remain attached to every view.</p>
      </>}
      {report.camera_model === 'fixed_capture_orthographic_gauge' && <p>Fidelity motion cleanup: one fixed capture coordinate system, foreground-normalized halo suppression, and bounded splat growth. Assumes a stationary camera; depth remains estimated.</p>}
      {report.camera_model === 'sharp_estimated_pinhole' && <p>SHARP-assisted Fidelity research: perspective geometry, training-only keyframes and confidence-checked motion. Focal length, scale and unseen surfaces remain estimated.</p>}
      {!multi && (report.training_config.fidelity_revision??0)>=3 && <p>Revision 3: shorter, non-collapsing motion windows, forward/backward-checked dense motion guidance, and source-anchored view-independent color. Optical flow is estimated; occluded motion and unseen surfaces are still uncertain.</p>}
      {fitted && <p>{(report.training_config.fidelity_revision??0)>=5?'Revision 5: full-master active-budget exports; no whole-clip pruning.':'Revision 4 finishing: tighter spatial support and source-refitted mobile reduction.'} Final fitting uses all observations; these metrics are in-sample, not held-out validation.</p>}
      {(report.matte_core_recovery_version??0)>0 && <p>Opaque-core matte recovery restores high-confidence missing sleeve/leg interiors using original video pixels. {(report.training_config.fidelity_revision??0)>=5?'Rebuild training and finishing use the same cleaned target set.':'The pre-finishing scores below used the earlier masks and are not directly comparable to the repaired-target fit.'}</p>}
      {validation && <p>{fitted?'Final source-frame fit (in-sample)':'Validation'}: {number(validation.masked_psnr_db)} dB · silhouette IoU {number(validation.alpha_iou,3)}
        {hasWhite && <> · boundary F1 {number(validation.boundary_f1_2px,3)} · alpha spill {number(validation.alpha_spill_per_foreground_pixel,3)} (lower is better)</>}
      </p>}
      {weakFrames.length>0 && <p style={{color:"#f1c580"}}>Review frames {weakFrames.map(f=>`${f.camera ? `${f.camera}/` : ''}${f.frame}`).join(", ")}: silhouette overlap is below 0.6.
        The average score hides these weaker moments. Ghosting can reflect motion, occlusion, or pose/camera fitting errors; more output pixels alone will not fix them.</p>}
      {fitted && report.final_validation && <p>Pre-finishing withheld-frame checkpoint scores retained: {number(report.final_validation.masked_psnr_db)} dB · IoU {number(report.final_validation.alpha_iou,3)}. Those frames also supervise the final finishing pass.</p>}
      <p className="text-tertiary">{multi ? 'Validation timestamps are withheld from training in every camera and used for checkpoint selection. Scores average the evaluated camera/frame pairs; these are not independent novel-view or 3D ground truth. Recurrent matting still shares temporal context.' : <>{fitted?'All valid source frames supervise this final asset.':'These frames select the checkpoint.'} Estimated/interpolated cameras and temporally processed masks are not independent novel-view or 3D ground truth.</>}</p>
      {multi ? <p>One preview per calibrated camera at the same withheld timestamp; not ranked by error.</p> : report.validation_preview_frames && <p>Worst silhouette matches appear first, followed by early reference frames.</p>}
      {hasWhite && previews.map(preview => <figure key={`${preview.image}-${preview.camera ?? ''}`} style={{ margin:"12px 0" }}>
        <a href={`${API_BASE}/sessions/${encodeURIComponent(id)}/export/validation/${preview.image}/white`} target="_blank" rel="noreferrer">
          <img loading="lazy" src={`${API_BASE}/sessions/${encodeURIComponent(id)}/export/validation/${preview.image}/white`}
            alt={`${fitted?'Fitted source':'Validation'} ${preview.camera ? `camera ${preview.camera}, ` : ''}frame ${preview.frame}: target left, reconstruction right, on white`} style={{ width:"100%", maxHeight:250, objectFit:"contain", background:"white" }} />
        </a>
        <figcaption>{preview.camera && `Camera ${preview.camera} · `}Frame {preview.frame}: target left · reconstruction right. White reveals faint halos.</figcaption>
      </figure>)}
    </div>}
  </details>;
}
