import {useEffect,useState} from 'react';
import {useNavigate} from 'react-router-dom';
import {multicam,type MultiTake} from './multicam';
import {SubjectPicker} from './SubjectPicker';
import type {SubjectPoint} from './subject';

const input={padding:8,background:'var(--bg-1)',color:'var(--text-primary)',border:'1px solid var(--border-subtle)',borderRadius:6};

export function MultiFidelity({take,disabled,onUpdate,action}:{take:MultiTake;disabled:boolean;onUpdate:(take:MultiTake)=>void;action:(run:()=>Promise<void>)=>Promise<void>}){
  const navigate=useNavigate();
  const [calibrations,setCalibrations]=useState<MultiTake[]>([]),[loadError,setLoadError]=useState('');
  const [square,setSquare]=useState(40),[source,setSource]=useState(''),[mapping,setMapping]=useState<Record<string,string>>({});
  const [unchanged,setUnchanged]=useState(false),[confirmed,setConfirmed]=useState(false),[budget,setBudget]=useState(400000);
  const [subjects,setSubjects]=useState<Record<string,SubjectPoint>>({});
  const [operation,setOperation]=useState('');
  useEffect(()=>{let cancelled=false;void multicam.list().then(values=>{if(!cancelled)setCalibrations(values.filter(v=>v.settings.calibration_audit?.passed));}).catch(e=>{if(!cancelled)setLoadError(e.message);});return()=>{cancelled=true;};},[take.id,take.revision]);
  const locked=disabled||take.cameras.length<2||!take.settings.sync_marks;
  const selected=calibrations.find(v=>v.id===source),audit=take.settings.calibration_audit;
  return <section className="panel" style={{padding:20,marginTop:24}} aria-label="Calibrated multi-camera Fidelity">
    <h2>Calibrated multi-camera Fidelity · MV1</h2>
    {operation&&<p role="status">{operation}</p>}
    <p>One shared moving model, trained against every camera. Save alignment first. Keep all cameras fixed, lock focus/zoom/exposure where possible, and disable digital stabilization. Camera movement or a lens change requires a new calibration.</p>
    <details><summary>1. Measure the camera rig with a board take</summary>
      <p>Create a separate take containing simultaneous board recordings from the same cameras. Align those clips using a shared clap/flash. Slowly tilt and move the board through the shared capture area for 10–20 seconds, holding each pose briefly. The first camera must share board views with every other camera.</p>
      <p><a className="btn" href={multicam.board()} download>Download ChArUco board</a> Print flat without stretching. Measure one printed square with a ruler; image pixels do not specify physical size.</p>
      <label>Measured square width (mm) <input aria-label="Measured board square millimetres" type="number" min={5} max={200} step={.1} value={Number.isFinite(square)?square:''} disabled={locked} onChange={e=>setSquare(e.target.valueAsNumber)} style={input}/></label>{' '}
      <button className="btn" disabled={locked||!Number.isFinite(square)||square<5||square>200} onClick={()=>void action(async()=>{setOperation('Measuring lenses and the shared rig; checking held-out board views…');try{onUpdate(await multicam.calibrate(take,square));}finally{setOperation('');}})}>Solve calibration from this board take</button>
      <p className="text-secondary">This checks held-out board reprojection and rejects weak fits. It does not prove synchronization during a moving performance. Calibration can take a few minutes.</p>
    </details>
    <h3>2. Apply the measured rig to this performance</h3>
    {loadError&&<p role="alert">Could not load calibrations: {loadError}</p>}
    <select aria-label="Measured calibration take" disabled={locked} value={source} style={input} onChange={e=>{setSource(e.target.value);setMapping({});setUnchanged(false);}}>
      <option value="">Choose a calibrated board take</option>{calibrations.map(c=><option key={c.id} value={c.id}>{c.name}</option>)}
    </select>
    {selected&&<div>{take.cameras.map(camera=><p key={camera.id}><label>{camera.label} ({camera.filename}) matches{' '}
      <select aria-label={`${camera.label} calibrated camera`} disabled={locked} value={mapping[camera.id]??''} style={input} onChange={e=>setMapping(previous=>({...previous,[camera.id]:e.target.value}))}>
        <option value="">Select the same physical camera</option>{selected.cameras.map(c=><option key={c.id} value={c.id}>{c.label} · {c.filename} · {c.width}×{c.height}</option>)}
      </select></label></p>)}
      <label><input type="checkbox" checked={unchanged} disabled={locked} onChange={e=>setUnchanged(e.target.checked)}/> Same physical cameras, positions, lens/zoom, focus, stabilization and resolution as the board take.</label>
      <p><button className="btn" disabled={locked||!unchanged||take.cameras.some(c=>!mapping[c.id])||new Set(Object.values(mapping)).size!==take.cameras.length} onClick={()=>void action(async()=>onUpdate(await multicam.applyCalibration(take,source,mapping,unchanged)))}>Apply measured calibration</button></p>
    </div>}
    {audit?.passed?<div role="status"><p>Measured calibration accepted. Board-check errors:</p><ul>{Object.entries(audit.cameras).map(([id,row])=><li key={id}>{id}: lens RMS {row.rms_px.toFixed(2)} px · held-out {row.held_out_p95_px.toFixed(2)} px{row.stereo_held_out_p95_px!==undefined?` · rig check ${row.stereo_held_out_p95_px.toFixed(2)} px`:''}</li>)}</ul></div>:<p role="status">No measured calibration attached. Imported matrices alone do not unlock training.</p>}
    <h3>3. Select the same performer in every view</h3>
    {take.cameras.map(c=>c.state==='ready'?<div key={c.id}><h4>{c.label} · {c.filename}</h4><SubjectPicker key={`${c.id}:${take.settings.start_seconds}:${take.settings.sync_marks?.[c.id]}`} src={multicam.video(take.id,c.id)} start={(take.settings.start_seconds??0)+(take.settings.sync_marks?.[c.id]??0)} value={subjects[c.id]??null} disabled={locked} required onChange={value=>setSubjects(previous=>{const next={...previous};if(value)next[c.id]=value;else delete next[c.id];return next;})}/></div>:null)}
    <p><label>Maximum model budget <select aria-label="Multi-camera point budget" style={input} value={budget} disabled={locked} onChange={e=>setBudget(Number(e.target.value))}><option value={400000}>400K</option><option value={800000}>800K</option><option value={1200000}>1.2M</option></select></label></p>
    <p><label><input type="checkbox" checked={confirmed} disabled={locked} onChange={e=>setConfirmed(e.target.checked)}/> I checked that movement aligns in every view, selected the same person, and the rig has not moved.</label></p>
    <button className="btn btn-primary" disabled={locked||!audit?.passed||!confirmed||take.cameras.some(c=>!subjects[c.id])} onClick={()=>void action(async()=>{const result=await multicam.reconstruct(take,subjects,confirmed,budget);navigate(`/sessions/${result.session_id}`);})}>Reconstruct multi-camera Fidelity</button>
    <p className="text-secondary">Quality-first offline processing: calibrated perspective, lossless selected-person masks, native-resolution patches, adaptive splat refinement and resumable checkpoints on D:. This experimental path does not invent unseen detail or replace existing captures.</p>
  </section>;
}
