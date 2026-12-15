import {useEffect,useRef,useState} from 'react';
import {useSearchParams} from 'react-router-dom';
import {multicam,type MultiTake} from '../capture/multicam';
import {alignmentProblem} from '../capture/multiAlignment';
import {MultiWebcam} from '../capture/MultiWebcam';
import {fileProblem} from '../capture/media';
import {MultiFidelity} from '../capture/MultiFidelity';

const field={padding:10,borderRadius:6,background:'var(--bg-1)',color:'var(--text-primary)',border:'1px solid var(--border-subtle)'};
export function MultiCapture(){
  const [search,setSearch]=useSearchParams();const selectedId=search.get('take');
  const [takes,setTakes]=useState<MultiTake[]>([]),[take,setTake]=useState<MultiTake|null>(null);
  const [name,setName]=useState('Multi-angle performance'),[error,setError]=useState(''),[message,setMessage]=useState('');
  const [busy,setBusy]=useState(false),[pending,setPending]=useState<File[]>([]);
  const [recording,setRecording]=useState(false);
  const [marks,setMarks]=useState<Record<string,number>>({}),[start,setStart]=useState(0),[duration,setDuration]=useState(3);
  const [calibration,setCalibration]=useState<unknown>(null),[dirty,setDirty]=useState(false);
  const videos=useRef<Record<string,HTMLVideoElement|null>>({});const abort=useRef<AbortController|null>(null);
  const mounted=useRef(true);
  useEffect(()=>{mounted.current=true;return()=>{mounted.current=false;abort.current?.abort();};},[]);
  useEffect(()=>{
    if(!pending.length&&!recording&&!busy)return;
    const protect=(event:BeforeUnloadEvent)=>{event.preventDefault();event.returnValue='';};
    window.addEventListener('beforeunload',protect);
    return()=>window.removeEventListener('beforeunload',protect);
  },[pending.length,recording,busy]);
  function accept(value:MultiTake){setTake(value);setMarks(value.settings.sync_marks??{});setStart(value.settings.start_seconds??0);setDuration(value.settings.duration_seconds??3);setCalibration(value.settings.calibration??null);setDirty(false);}
  useEffect(()=>{
    let cancelled=false;
    void Promise.all([multicam.list(),selectedId?multicam.get(selectedId):Promise.resolve(null)]).then(([list,value])=>{
      if(!cancelled){setTakes(list);if(value)accept(value);else setTake(null);}
    }).catch(e=>{if(!cancelled)setError(String(e.message));});
    return()=>{cancelled=true;};
  },[selectedId]);
  async function action(run:()=>Promise<void>){setBusy(true);setError('');setMessage('');try{await run();}catch(e){if(mounted.current)setError(e instanceof Error?e.message:String(e));}finally{if(mounted.current)setBusy(false);}}
  async function upload(){
    if(!take)return;
    abort.current=new AbortController();
    const files=[...pending];let current=take;
    for(let i=0;i<files.length;i++){
      const problem=fileProblem(files[i]);if(problem)throw new Error(problem);
      setMessage(`Saving angle ${i+1} of ${files.length}… Original files stay on D:.`);
      current=await multicam.upload(current.id,files[i],`Camera ${current.cameras.length+1}`,abort.current.signal);
      if(!mounted.current)return;
      accept(current);setPending(previous=>previous.filter(f=>f!==files[i]));
    }
    setMessage('Camera files saved. Mark the same visible clap/flash in every angle.');
  }
  const problem=take?alignmentProblem(take.cameras,marks,start,duration):null;
  function previewAligned(){
    if(!take||problem)return;
    for(const camera of take.cameras){const video=videos.current[camera.id];if(video){video.pause();video.currentTime=marks[camera.id]+start;}}
    setMessage('All views positioned at the same shared time. Scrub the shared slider to inspect alignment. Browser previews are not a frame-accurate playback clock.');
  }
  function updateTime(time:number){if(take)for(const c of take.cameras){const v=videos.current[c.id];if(v){v.pause();v.currentTime=(marks[c.id]??0)+time;}}}
  return <div style={{padding:36,maxWidth:1200,margin:'0 auto'}}>
    <h1>Multi-angle capture</h1>
    <p className="text-secondary">Record once, observe from several angles. One-camera capture remains available under New Capture.</p>
    <p className="panel" role="status" style={{padding:16}}>Capture, calibrate and reconstruct one shared Fidelity model from 2–4 cameras. Measured board calibration is required for joint training; imported matrices alone are not treated as measured calibration. Single-camera capture remains separate.</p>
    {error&&<p role="alert" style={{color:'var(--danger)'}}>{error}</p>}{message&&<p role="status">{message}</p>}
    <div style={{display:'flex',gap:12,flexWrap:'wrap'}}>
      <input aria-label="Take name" style={field} value={name} maxLength={120} disabled={busy||recording} onChange={e=>setName(e.target.value)}/>
      <button className="btn btn-primary" disabled={busy||recording||pending.length>0||!name.trim()} onClick={()=>void action(async()=>{const value=await multicam.create(name.trim());setPending([]);setSearch({take:value.id});})}>New multi-angle take</button>
      <select aria-label="Saved multi-angle takes" style={field} value={selectedId??''} disabled={busy||recording||pending.length>0} onChange={e=>{setPending([]);setSearch(e.target.value?{take:e.target.value}:{});}}><option value="">Select saved take</option>{takes.map(t=><option key={t.id} value={t.id}>{t.name}</option>)}</select>
    </div>
    {take&&<>
      <h2>{take.name}</h2>
      <label className="btn">Add videos from phones / cameras<input type="file" aria-label="Additional camera videos" multiple accept=".mp4,.mov,.webm,.mkv,.avi,.m4v" disabled={busy||recording||take.cameras.length+pending.length>=4} onChange={e=>{
        const files=Array.from(e.target.files??[]);e.target.value='';
        if(files.length+pending.length+take.cameras.length>4){setError('Choose at most four angles per take.');return;}
        const invalid=files.map(fileProblem).find(Boolean);if(invalid){setError(invalid);return;}setPending(previous=>[...previous,...files]);
      }}/></label>
      <MultiWebcam disabled={busy||take.cameras.length+pending.length>=4} maxCameras={4-take.cameras.length-pending.length} onBusyChange={setRecording} onFiles={files=>setPending(previous=>[...previous,...files])}/>
      {pending.length>0&&<div className="panel" style={{padding:16,marginTop:16}}><h3>Ready to save</h3>{pending.map((f,i)=><p key={`${f.name}-${i}`}>{f.name} · {(f.size/1024**2).toFixed(1)} MB <button className="btn" disabled={busy} onClick={()=>setPending(previous=>previous.filter((_,j)=>j!==i))}>Remove</button></p>)}<button className="btn btn-primary" disabled={busy} onClick={()=>void action(upload)}>Save camera videos</button>{busy&&<button className="btn" onClick={()=>abort.current?.abort()}>Cancel upload</button>}</div>}
      <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit,minmax(280px,1fr))',gap:16,marginTop:24}}>{take.cameras.map(c=><section className="panel" key={c.id} style={{padding:16}}>
        <h3>{c.label??'Uploading camera…'}</h3><p className="text-secondary">{c.filename} · {c.width} × {c.height} · {c.duration_seconds?.toFixed(2)} s</p>
        {c.state==='ready'&&<><video ref={el=>{videos.current[c.id]=el;}} src={multicam.video(take.id,c.id)} controls muted playsInline preload="metadata" aria-label={`${c.label} review`} style={{width:'100%'}} onError={()=>setError('A video could not be previewed. Use a browser-compatible MP4/WebM to align it here.')}/>
          <button className="btn" disabled={busy} onClick={()=>{setMarks(previous=>({...previous,[c.id]:videos.current[c.id]?.currentTime??0}));setDirty(true);}}>Use this frame as sync marker</button>
          <label> Marker time (s) <input type="number" aria-label={`${c.label} sync marker`} min={0} step={.001} style={{...field,width:110}} disabled={busy} value={Number.isFinite(marks[c.id])?marks[c.id]:''} onChange={e=>{setMarks(previous=>({...previous,[c.id]:e.target.valueAsNumber}));setDirty(true);}}/></label>
          <p className="text-tertiary" style={{fontSize:11}}>Calibration ID: {c.id}</p></>}
      </section>)}</div>
      {take.cameras.length>0&&<section className="panel" style={{padding:20,marginTop:20}}>
        <h2>Align & select the shared range</h2><p>Find the same clap/flash in each view, then mark it. Time zero means that event, not the start of each file. Keep cameras stationary throughout the take.</p>
        <label>Start after marker (s) <input type="number" style={field} min={0} step={.01} value={Number.isFinite(start)?start:''} disabled={busy} onChange={e=>{setStart(e.target.valueAsNumber);setDirty(true);}}/></label>{' '}
        <label>Duration (s) <input type="number" style={field} min={.5} max={20} step={.01} value={Number.isFinite(duration)?duration:''} disabled={busy} onChange={e=>{setDuration(e.target.valueAsNumber);setDirty(true);}}/></label>
        {problem&&<p role="status">{problem}</p>}
        <div style={{display:'flex',gap:12,marginTop:16,flexWrap:'wrap'}}><button className="btn" disabled={busy||!!problem} onClick={previewAligned}>Align previews</button>
          <button className="btn btn-primary" disabled={busy||!!problem} onClick={()=>void action(async()=>{accept(await multicam.save(take,marks,start,duration,calibration));setMessage('Alignment saved. This does not start reconstruction.');})}>Save alignment</button>
          {!dirty&&take.settings.sync_marks&&<a className="btn" href={multicam.manifest(take.id)} target="_blank" rel="noreferrer">Open input manifest</a>}
        </div>
        <label>Shared preview time<input aria-label="Shared preview time" type="range" min={Number.isFinite(start)?start:0} max={Number.isFinite(start+duration)?start+duration:20} step={.001} disabled={busy||!!problem} defaultValue={start} onChange={e=>updateTime(e.target.valueAsNumber)} style={{width:'100%',margin:'16px 0'}}/></label>
        <details><summary>Camera calibration JSON (inspection only)</summary><p>Import lens intrinsics, distortion and world-to-camera poses for inspection. This checks structure only and cannot unlock training. Use the measured board workflow below.</p>
          <input aria-label="Import camera calibration" type="file" accept=".json" disabled={busy} onChange={e=>{const f=e.target.files?.[0];e.target.value='';if(f)void action(async()=>{if(f.size>65536)throw new Error('Calibration JSON exceeds 64 KB');setCalibration(JSON.parse(await f.text()));setDirty(true);setMessage('Calibration loaded locally; save alignment to validate and store it.');});}}/>
          <p>{calibration?'Calibration loaded (save to validate).':'No calibration loaded.'}</p><button className="btn" disabled={busy} onClick={()=>{setCalibration(null);setDirty(true);}}>Clear calibration</button>
        </details>
      </section>}
      <MultiFidelity key={`${take.id}:${take.revision}`} take={take} disabled={busy||recording||dirty||pending.length>0} onUpdate={accept} action={action}/>
    </>}
    <p className="text-tertiary" style={{marginTop:24}}>Start with front + side, overlapping views and fixed cameras. Use the same lens/zoom throughout. A moving camera around a moving person is not simultaneous multi-view capture. Phone lens stabilization and variable frame rates need checking before joint reconstruction.</p>
  </div>;
}
