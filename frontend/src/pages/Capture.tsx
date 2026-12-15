import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type ReconstructionMode } from "../api/client";
import { cameraProblem, fileProblem, MAX_CLIP_SECONDS, rangeProblem, recordingMime } from "../capture/media";
import {SubjectPicker} from "../capture/SubjectPicker";
import type {SubjectPoint} from "../capture/subject";

type CaptureState = "idle" | "requesting" | "live" | "recording" | "stopping" | "review" | "uploading";
const fieldStyle = {padding:"10px 12px",borderRadius:8,border:"1px solid var(--border-subtle)",background:"var(--bg-1)",color:"var(--text-primary)"};

export function Capture() {
  const navigate = useNavigate();
  const [state, setState] = useState<CaptureState>("idle");
  const [name, setName] = useState("");
  const [mode, setMode] = useState<ReconstructionMode>("native4d_fidelity");
  const [initialization,setInitialization]=useState<'body'|'sharp'>('body');
  const [subject,setSubject]=useState<SubjectPoint|null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [device, setDevice] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [seconds, setSeconds] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [source, setSource] = useState("upload");
  const [preview, setPreview] = useState("");
  const [sourceDuration, setSourceDuration] = useState<number | null>(null);
  const [start, setStart] = useState(0);
  const [duration, setDuration] = useState<number>(MAX_CLIP_SECONDS);
  const [progress, setProgress] = useState(0);
  const [storageWarning, setStorageWarning] = useState("");
  const video = useRef<HTMLVideoElement>(null);
  const review = useRef<HTMLVideoElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | undefined>(undefined);
  const timeout = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const upload = useRef<AbortController | null>(null);
  const pendingSession = useRef<string | null>(null);
  const mounted = useRef(false);
  const cameraRequest = useRef(0);
  const recordingBad = useRef(false);

  function clearTimers() { clearInterval(timer.current); clearTimeout(timeout.current); }
  function releaseCamera() {
    cameraRequest.current++;
    stream.current?.getTracks().forEach(t => { t.onended=null; t.stop(); });
    stream.current=null;
    if (video.current) video.current.srcObject=null;
  }
  useEffect(() => {
    mounted.current=true;
    void api.health().then(health=>{
      if(mounted.current && health.storage_free_bytes !== undefined && health.storage_free_bytes < 5*1024**3)
        setStorageWarning(`Only ${(health.storage_free_bytes/1024**3).toFixed(1)} GB is free on the capture drive. Upload needs 2 GB free plus the video. Fidelity also stores lossless frames and checkpoints: start with a short range; 10 GB or more is recommended.`);
    }).catch(()=>{ /* Upload provides an actionable connection error if Studio is offline. */ });
    return () => {
      mounted.current=false; clearTimers(); upload.current?.abort();
      if (recorder.current) {
        recorder.current.onstop=null; recorder.current.ondataavailable=null; recorder.current.onerror=null;
        if (recorder.current.state !== "inactive") recorder.current.stop();
      }
      releaseCamera();
    };
  }, []);
  useEffect(() => {
    return () => {if(preview) URL.revokeObjectURL(preview);};
  }, [preview]);

  function reviewFile(next: File, origin: string, knownDuration: number | null = null) {
    const problem=fileProblem(next);
    if (problem) { if(origin==="webcam") {releaseCamera();setState("idle");} setError(problem); return; }
    releaseCamera(); clearTimers(); pendingSession.current=null;
    setFile(next); setPreview(URL.createObjectURL(next)); setSource(origin); setSourceDuration(knownDuration);
    setStart(0); setDuration(Math.min(MAX_CLIP_SECONDS,knownDuration ?? MAX_CLIP_SECONDS));
    setSubject(null);
    setState("review"); setError(""); setMessage("Review your take. Nothing is uploaded until you choose Reconstruct.");
  }
  async function openCamera(selected=device) {
    releaseCamera(); const token=cameraRequest.current;
    setState("requesting"); setError(""); setMessage("");
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser does not support camera access here");
      const next=await navigator.mediaDevices.getUserMedia({audio:false, video:{
        width:{ideal:3840},height:{ideal:2160},...(selected ? {deviceId:{exact:selected}} : {})}});
      if (!mounted.current || token !== cameraRequest.current) { next.getTracks().forEach(t=>t.stop()); return; }
      stream.current=next;
      if (video.current) video.current.srcObject=next;
      const track=next.getVideoTracks()[0], settings=track.getSettings();
      track.onended=()=>{
        recordingBad.current=true;
        if (recorder.current?.state === "recording") recorder.current.stop();
        clearTimers(); releaseCamera(); setState("idle"); setError("Camera disconnected. Reconnect it and record another take.");
      };
      setDevice(settings.deviceId ?? selected); setState("live");
      setMessage(`Camera: ${settings.width ?? "?"} × ${settings.height ?? "?"} at ${settings.frameRate?.toFixed(0) ?? "?"} fps. 4K requested; actual resolution depends on your camera. No audio is recorded.`);
      const available=await navigator.mediaDevices.enumerateDevices();
      if (mounted.current && token === cameraRequest.current) setDevices(available.filter(d=>d.kind === "videoinput"));
    } catch (e) {
      if (mounted.current && token === cameraRequest.current) { releaseCamera(); setState("idle"); setError(cameraProblem(e)); }
    }
  }
  function stopRecording() {
    if (recorder.current?.state !== "recording") return;
    clearTimers(); setState("stopping"); recorder.current.stop();
  }
  function startRecording() {
    if (!stream.current || state !== "live") return;
    setError(""); recordingBad.current=false;
    try {
      if (typeof MediaRecorder === "undefined") throw new Error("Video recording is not supported. Upload a video instead.");
      const mime=recordingMime(type=>MediaRecorder.isTypeSupported(type));
      const next=new MediaRecorder(stream.current,{...(mime ? {mimeType:mime} : {}),videoBitsPerSecond:40_000_000});
      const chunks: Blob[]=[]; const began=performance.now();
      next.ondataavailable=e=>{if(e.data.size) chunks.push(e.data);};
      next.onerror=()=>{
        recordingBad.current=true; clearTimers(); releaseCamera(); setState("idle");
        setError("The camera encoder failed. Your recording was not uploaded. Try another camera or upload a file.");
      };
      next.onstop=()=>{
        clearTimers(); recorder.current=null;
        if (!mounted.current || recordingBad.current) return;
        const type=next.mimeType || mime || "video/webm";
        const ext=type.includes("mp4") ? "mp4" : "webm";
        reviewFile(new File(chunks,`capture.${ext}`,{type}),"webcam",Math.min(MAX_CLIP_SECONDS,(performance.now()-began)/1000));
      };
      recorder.current=next; next.start(1000); setState("recording"); setSeconds(0);
      timer.current=setInterval(()=>setSeconds(Math.min(MAX_CLIP_SECONDS,Math.floor((performance.now()-began)/1000))),250);
      timeout.current=setTimeout(()=>{
        if(next.state === "recording") {clearTimers(); setState("stopping"); next.stop();}
      },MAX_CLIP_SECONDS*1000);
    } catch (e) { clearTimers(); recorder.current=null; setError(String(e)); setState("live"); }
  }
  async function reconstruct() {
    if (!file || upload.current) return;
    const problem=rangeProblem(start,duration,sourceDuration);
    if (problem) {setError(problem); return;}
    if(mode==="native4d_fidelity" && !subject) {setError("Select the performer on the first frame before starting Fidelity.");return;}
    const controller=new AbortController(); upload.current=controller;
    setState("uploading"); setError(""); setProgress(0); review.current?.pause();
    try {
      if (pendingSession.current) {
        const existing=await api.getSession(pendingSession.current,controller.signal);
        if (existing.status !== "created") {
          if (existing.status === "uploading") throw new Error("The previous upload is still being validated. Wait a moment, then retry.");
          if (mounted.current) navigate(`/sessions/${existing.id}`);
          return;
        }
      } else {
        const session=await api.createSession(name.trim() || file.name,source,controller.signal);
        pendingSession.current=session.id;
      }
      await api.uploadVideo(pendingSession.current,file,file.name,mode,{start,duration,signal:controller.signal,
        initializationProvider:mode==='native4d_fidelity'?initialization:'body',
        subject:mode.startsWith("native4d") ? subject : null,
        onProgress:pct=>{if(mounted.current) setProgress(pct);}});
      if(mounted.current) navigate(`/sessions/${pendingSession.current}`);
    } catch (e) { if(mounted.current) {setError(e instanceof Error ? e.message : String(e)); setState("review");} }
    finally {upload.current=null;}
  }
  const reviewing=state === "review" || state === "uploading";
  const busy=["recording","stopping","uploading","requesting"].includes(state);
  const problem=rangeProblem(start,duration,sourceDuration);
  return <div style={{padding:"36px 40px",maxWidth:1000}}>
    <h1 style={{margin:0,fontSize:28}}>New performance</h1>
    <p className="text-secondary">One camera. Record or choose a video, review the take, then reconstruct locally.</p>
    <div style={{display:"flex",gap:12,flexWrap:"wrap",margin:"22px 0"}}>
      <input aria-label="Capture name" placeholder="Name this performance" maxLength={160} value={name} onChange={e=>setName(e.target.value)} disabled={state==="uploading"} style={{...fieldStyle,flex:1,minWidth:180}}/>
      <select aria-label="Reconstruction mode" value={mode} onChange={e=>setMode(e.target.value as ReconstructionMode)} disabled={busy} style={{...fieldStyle,flex:2,minWidth:220}}>
        <option value="native4d_fidelity">Fidelity · selected subject / 4K detail patches / up to 400k</option>
        <option value="native4d_ultra">Ultra 4DGS · 2K training / up to 240k splats</option>
        <option value="native4d_adaptive">Adaptive Ultra · experimental refinement</option>
        <option value="native4d">Native 4DGS · 768px / up to 64k splats</option>
        <option value="quality">Body avatar · SMPL-X appearance fitting</option>
        <option value="fast">Fast preview · 2.5D proxy</option>
      </select>
    </div>
    {mode==='native4d_fidelity' && <label>Fidelity initialization <select aria-label="Fidelity initialization" value={initialization} disabled={busy} onChange={e=>setInitialization(e.target.value as 'body'|'sharp')}>
      <option value="body">Current Fidelity</option><option value="sharp">Fidelity + SHARP · Experimental</option>
    </select>{initialization==='sharp' && <p className="text-secondary">Non-commercial research. SHARP geometry plus temporal Fidelity training; original RGB retained, heavy work on D:. Quality improvement is not yet validated. Existing rendering stays unchanged.</p>}</label>}
    {error && <p role="alert" style={{color:"var(--danger)"}}>{error}</p>}
    {storageWarning && <p role="status" className="panel" style={{padding:14,color:"#ffbd78",fontSize:13}}>{storageWarning}</p>}
    {message && <p role="status" className="text-secondary" style={{fontSize:13}}>{message}</p>}
    <div className="panel" style={{aspectRatio:"16/9",position:"relative",overflow:"hidden",background:"#080a0d",display:"grid",placeItems:"center"}}>
      <video ref={video} autoPlay muted playsInline aria-label="Live camera" style={{width:"100%",height:"100%",objectFit:"contain",display:state==="live" || state==="recording" || state==="stopping" ? "block" : "none",transform:"scaleX(-1)"}}/>
      {reviewing && <video ref={review} key={preview} src={preview} controls playsInline aria-label="Review video" style={{width:"100%",height:"100%",objectFit:"contain"}}
        onLoadedMetadata={e=>{
          const d=e.currentTarget.duration;
          if(Number.isFinite(d) && d>0) {setSourceDuration(d); setDuration(value=>Math.min(value,d));}
        }} onPlay={e=>{if(e.currentTarget.currentTime<start || e.currentTarget.currentTime>=start+duration) e.currentTarget.currentTime=start;}}
        onTimeUpdate={e=>{if(e.currentTarget.currentTime>=start+duration) {e.currentTarget.pause(); e.currentTarget.currentTime=start;}}}
        onError={()=>setMessage("This browser could not preview the video. You can still submit it for local format validation, or choose MP4/WebM.")}/>} 
      {state==="idle" && <button className="btn btn-primary" onClick={()=>void openCamera()}>Enable camera</button>}
      {state==="requesting" && <span className="text-secondary">Requesting camera access…</span>}
      {state==="recording" && <span className="mono" style={{position:"absolute",top:16,left:16,background:"#000b",padding:10,color:"#ff8f85"}}>● REC {seconds} / {MAX_CLIP_SECONDS}s</span>}
      {state==="stopping" && <span style={{position:"absolute",background:"#000b",padding:16}}>Finishing recording…</span>}
    </div>
    <div style={{display:"flex",gap:12,flexWrap:"wrap",marginTop:18,alignItems:"center"}}>
      {state==="live" && <>
        <button className="btn btn-primary" onClick={startRecording}>● Record take</button>
        <select aria-label="Camera" value={device} onChange={e=>{setDevice(e.target.value); void openCamera(e.target.value);}} style={fieldStyle}>
          {devices.map((d,i)=><option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i+1}`}</option>)}
        </select>
        <button className="btn" onClick={()=>{releaseCamera(); setState("idle");}}>Turn camera off</button>
      </>}
      {state==="recording" && <button className="btn btn-danger" onClick={stopRecording}>■ Stop & review</button>}
      {state==="requesting" && <button className="btn" onClick={()=>{releaseCamera(); setState("idle");}}>Cancel camera request</button>}
      <button className="btn" disabled={busy} onClick={()=>input.current?.click()}>Choose video</button>
      <input ref={input} type="file" aria-label="Video file" accept=".mp4,.webm,.mov,.mkv,.avi,.m4v" style={{display:"none"}}
        onChange={e=>{const next=e.target.files?.[0]; if(next) reviewFile(next,"upload"); e.target.value="";}}/>
    </div>
    {reviewing && <div className="panel" style={{padding:20,marginTop:20}}>
      <h2 style={{fontSize:16,margin:"0 0 14px"}}>Review & select a range</h2>
      <p className="text-secondary" style={{fontSize:13}}>{file?.name} · {((file?.size ?? 0)/1024**2).toFixed(1)} MB · {sourceDuration ? `${sourceDuration.toFixed(2)} seconds` : "duration checked when processing"}</p>
      <div style={{display:"flex",gap:16,flexWrap:"wrap",alignItems:"center"}}>
        <label>Start (s) <input aria-label="Start seconds" type="number" min={0} step={.1} value={Number.isFinite(start) ? start : ""} disabled={state==="uploading"}
          onChange={e=>{const n=e.target.valueAsNumber; setStart(n); setSubject(null); if(review.current && Number.isFinite(n)) review.current.currentTime=n;}} style={{...fieldStyle,width:100}}/></label>
        <label>Duration (s) <input aria-label="Duration seconds" type="number" min={.5} max={MAX_CLIP_SECONDS} step={.1} value={Number.isFinite(duration) ? duration : ""} disabled={state==="uploading"}
          onChange={e=>setDuration(e.target.valueAsNumber)} style={{...fieldStyle,width:100}}/></label>
        <button className="btn btn-primary" disabled={state==="uploading" || !!problem || (mode==="native4d_fidelity" && !subject)} onClick={()=>void reconstruct()}>Reconstruct selected range</button>
        <button className="btn" disabled={state==="uploading"} onClick={()=>{setFile(null); setPreview(""); pendingSession.current=null; setState("idle"); setError(""); setMessage("");}}>Discard take</button>
      </div>
      {problem && <p style={{color:"var(--danger)",fontSize:13}}>{problem}</p>}
      {mode.startsWith("native4d") && <SubjectPicker key={`${preview}:${start}`} src={preview} start={start} value={subject} onChange={setSubject} disabled={state==="uploading"} required={mode==="native4d_fidelity"}/>}
      {mode==="native4d_fidelity" && <p className="text-secondary" style={{fontSize:13}}>Quality-first offline processing: lossless foreground targets, up to 30 observations/s, 16,000 optimization steps, original-resolution patches up to 4096px, and resumable checkpoints. This can take substantially longer than Ultra. No AI upscaling or invented source detail.</p>}
      {state==="uploading" && <div style={{marginTop:18}}><progress aria-label="Upload progress" max={1} value={progress} style={{width:"100%"}}/>
        <p role="status">{progress>=1 ? "Validating video locally…" : `Uploading ${Math.round(progress*100)}%`}</p>
        <button className="btn" onClick={()=>upload.current?.abort()}>Cancel upload</button></div>}
    </div>}
    <p className="text-tertiary" style={{fontSize:12,lineHeight:1.7,marginTop:22}}>
      Start with 3–8 seconds. Keep one person fully visible, with even lighting and a stationary camera.
      Recordings stop at 20 seconds; longer files stay intact while only your selected 0.5–20 second range is reconstructed (1 GB upload limit).
      Ultra uses up to 2048-pixel subject crops; it does not invent missing source detail. A single camera cannot verify hidden surfaces.
      Use Multi-angle capture to save and align extra camera recordings; joint reconstruction is a separate upcoming stage.
    </p>
  </div>;
}
