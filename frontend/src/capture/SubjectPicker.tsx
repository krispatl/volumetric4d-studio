import {useEffect, useRef, useState} from "react";
import {subjectAt, type SubjectPoint} from "./subject";

export function SubjectPicker({src,start,value,onChange,disabled,required}: {
  src:string;start:number;value:SubjectPoint|null;onChange:(value:SubjectPoint|null)=>void;disabled:boolean;required:boolean;
}) {
  const canvas=useRef<HTMLCanvasElement>(null);
  const [ready,setReady]=useState(false), [error,setError]=useState("");
  const [dimensions,setDimensions]=useState("");
  const [cursor,setCursor]=useState<SubjectPoint>({x:.5,y:.5});
  useEffect(()=>{
    if (!Number.isFinite(start) || start<0) return;
    const video=document.createElement("video");
    let cancelled=false;
    video.muted=true;video.preload="auto";
    const draw=()=>{
      if(cancelled || !canvas.current || video.readyState<2 || video.seeking) return;
      const c=canvas.current, scale=Math.min(1,1280/video.videoWidth);
      c.width=Math.round(video.videoWidth*scale);c.height=Math.round(video.videoHeight*scale);
      c.getContext("2d")?.drawImage(video,0,0,c.width,c.height);
      setDimensions(`${video.videoWidth} × ${video.videoHeight}`);setReady(true);
    };
    video.onloadeddata=()=>{if(Math.abs(video.currentTime-start)>.001) video.currentTime=start;else draw();};
    video.onseeked=draw;
    video.onerror=()=>setError("Cannot decode the selection frame. Use an MP4 or WebM that previews correctly for Fidelity.");
    video.src=src;video.load();
    return ()=>{cancelled=true;video.pause();video.onloadeddata=null;video.onseeked=null;video.onerror=null;video.removeAttribute("src");video.load();};
  },[src,start]);
  return <section style={{marginTop:18}} aria-label="Subject selection">
    <h3 style={{fontSize:16}}>Select your performer {required ? "· required for Fidelity" : "· optional"}</h3>
    <p className="text-secondary" style={{fontSize:13}}>Click the torso on this first frame of the selected range. Only that person will be reconstructed. Changing the start time clears your selection.</p>
    {error && <p role="alert">{error}</p>}
    {!ready && !error && <p>Loading selection frame…</p>}
    <div style={{position:"relative",maxWidth:720,display:ready ? "block" : "none"}}>
      <canvas ref={canvas} aria-label="Choose performer on first frame" role="button" tabIndex={disabled ? -1 : 0}
        aria-disabled={disabled} style={{display:"block",width:"100%",height:"auto",cursor:disabled ? "default" : "crosshair",borderRadius:8}}
        onClick={e=>{if(!disabled && ready) {const p=subjectAt(e.clientX,e.clientY,e.currentTarget.getBoundingClientRect());if(p) {onChange(p);setCursor(p);}}}}
        onKeyDown={e=>{if(disabled || !ready) return;
          if(e.key==="Enter" || e.key===" ") {e.preventDefault();onChange(cursor);}
          if(e.key.startsWith("Arrow")) {e.preventDefault();onChange(null);setCursor(p=>({x:Math.max(0,Math.min(1,p.x+(e.key==="ArrowLeft" ? -.02 : e.key==="ArrowRight" ? .02 : 0))),y:Math.max(0,Math.min(1,p.y+(e.key==="ArrowUp" ? -.02 : e.key==="ArrowDown" ? .02 : 0)))}));}}}/>
      <span aria-hidden style={{position:"absolute",left:`${(value ?? cursor).x*100}%`,top:`${(value ?? cursor).y*100}%`,transform:"translate(-50%,-50%)",pointerEvents:"none",color:value ? "#9fe7be" : "white",fontSize:30,textShadow:"0 1px 4px black"}}>⊕</span>
    </div>
    <p role="status" style={{fontSize:12}}>{dimensions}{value ? " · Performer selected. Identity and masks are checked during preprocessing." : " · No performer selected. Arrow keys move the crosshair; Enter selects."}</p>
    {value && <button className="btn" disabled={disabled} onClick={()=>onChange(null)}>Clear subject selection</button>}
  </section>;
}
