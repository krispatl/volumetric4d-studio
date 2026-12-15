import {useEffect,useRef,useState} from 'react';
import {cameraProblem,recordingMime} from './media';

export function MultiWebcam({onFiles,disabled,maxCameras=4,onBusyChange}:{onFiles:(files:File[])=>void;disabled:boolean;maxCameras?:number;onBusyChange:(busy:boolean)=>void}) {
  const [devices,setDevices]=useState<MediaDeviceInfo[]>([]);
  const [selected,setSelected]=useState<string[]>([]);
  const [state,setState]=useState<'idle'|'opening'|'recording'|'stopping'>('idle');
  const [error,setError]=useState('');
  const streams=useRef<MediaStream[]>([]);
  const recorders=useRef<MediaRecorder[]>([]);
  const previews=useRef<(HTMLVideoElement|null)[]>([]);
  const timeout=useRef<ReturnType<typeof setTimeout>|undefined>(undefined);
  const mounted=useRef(true);
  useEffect(()=>{onBusyChange(state!=='idle');},[state,onBusyChange]);
  useEffect(()=>{mounted.current=true;return()=>{
    mounted.current=false;clearTimeout(timeout.current);
    recorders.current.forEach(r=>{if(r.state!=='inactive')r.stop();});
    streams.current.forEach(s=>s.getTracks().forEach(t=>t.stop()));
  };},[]);
  async function discover(){
    setError('');setState('opening');
    try{
      const permission=await navigator.mediaDevices.getUserMedia({video:true,audio:false});
      permission.getTracks().forEach(t=>t.stop());
      const available=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
      if(mounted.current){setDevices(available);setSelected(available.slice(0,Math.min(2,maxCameras)).map(d=>d.deviceId));}
    }catch(e){if(mounted.current)setError(cameraProblem(e));}
    finally{if(mounted.current)setState('idle');}
  }
  function stop(){
    clearTimeout(timeout.current);setState('stopping');
    recorders.current.forEach(r=>{if(r.state!=='inactive')r.stop();});
  }
  async function record(){
    setError('');setState('opening');
    const opened=await Promise.allSettled(selected.map(deviceId=>navigator.mediaDevices.getUserMedia({
      video:{deviceId:{exact:deviceId},width:{ideal:1920},height:{ideal:1080},frameRate:{ideal:30}},audio:false})));
    const acquired=opened.flatMap(r=>r.status==='fulfilled'?[r.value]:[]);
    streams.current=acquired;
    if(!mounted.current||opened.some(r=>r.status==='rejected')){
      acquired.forEach(s=>s.getTracks().forEach(t=>t.stop()));
      if(mounted.current){setState('idle');setError('Could not open every selected camera. Check USB bandwidth and whether another app is using one.');}
      return;
    }
    const completed:Promise<File>[]=[];
    let failed=false;
    try{
      recorders.current=acquired.map((stream,index)=>{
        if(previews.current[index])previews.current[index]!.srcObject=stream;
        const mime=recordingMime(type=>MediaRecorder.isTypeSupported(type));
        const recorder=new MediaRecorder(stream,{...(mime?{mimeType:mime}:{}),videoBitsPerSecond:12_000_000});
        const chunks:Blob[]=[];
        completed.push(new Promise<File>((resolve,reject)=>{
          recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data);};
          recorder.onerror=()=>{failed=true;reject(new Error('A camera recorder failed.'));recorders.current.forEach(r=>{if(r.state!=='inactive')r.stop();});};
          recorder.onstop=()=>{
            const type=recorder.mimeType||'video/webm';
            resolve(new File(chunks,`webcam-${index+1}-${Date.now()}.${type.includes('mp4')?'mp4':'webm'}`,{type}));
          };
        }));
        stream.getVideoTracks().forEach(track=>{track.onended=()=>{failed=true;recorders.current.forEach(r=>{if(r.state!=='inactive')r.stop();});};});
        return recorder;
      });
      // Start only after every device/recorder is ready. This is software sync,
      // not exposure sync: the operator still marks a shared visible clap/flash.
      recorders.current.forEach(r=>r.start(1000));setState('recording');
      timeout.current=setTimeout(stop,20_000);
      const results=await Promise.allSettled(completed);
      if(mounted.current){
        const files=results.flatMap(r=>r.status==='fulfilled'&&r.value.size?[r.value]:[]);
        if(failed||files.length!==selected.length)setError('A device stopped unexpectedly. Review every retained clip before using this take.');
        if(files.length)onFiles(files);
      }
    }catch(e){if(mounted.current)setError(cameraProblem(e));}
    finally{
      clearTimeout(timeout.current);
      recorders.current.forEach(r=>{if(r.state!=='inactive')r.stop();});
      acquired.forEach(s=>s.getTracks().forEach(t=>{t.onended=null;t.stop();}));
      streams.current=[];recorders.current=[];
      if(mounted.current)setState('idle');
    }
  }
  const busy=disabled||state!=='idle';
  return <section className="panel" style={{padding:20,marginTop:20}}>
    <h2>Connected webcams</h2>
    <p className="text-secondary">Record 2–4 cameras together, up to 20 seconds. Show a clap/flash to every camera. No microphone is recorded; these are not hardware-synchronized exposures.</p>
    <button className="btn" disabled={busy} onClick={()=>void discover()}>Find cameras</button>
    <div style={{display:'flex',gap:16,flexWrap:'wrap',margin:'12px 0'}}>{devices.map((d,i)=><label key={d.deviceId}>
      <input type="checkbox" disabled={busy||(!selected.includes(d.deviceId)&&selected.length>=maxCameras)} checked={selected.includes(d.deviceId)} onChange={e=>setSelected(previous=>e.target.checked?[...previous,d.deviceId].slice(0,maxCameras):previous.filter(id=>id!==d.deviceId))}/>{d.label||`Camera ${i+1}`}
    </label>)}</div>
    <div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit,minmax(180px,1fr))',gap:12}}>{selected.map((id,i)=><video key={id} ref={el=>{previews.current[i]=el;}} autoPlay muted playsInline aria-label={`Live angle ${i+1}`} style={{width:'100%',background:'#080a0d'}}/>)}</div>
    {state==='recording'?<button className="btn btn-danger" onClick={stop}>Stop all & review</button>:<button className="btn btn-primary" disabled={busy||selected.length<2||selected.length>maxCameras} onClick={()=>void record()}>{state==='idle'?'Record selected cameras':state==='opening'?'Opening cameras…':'Finishing recordings…'}</button>}
    {error&&<p role="alert">{error}</p>}
  </section>;
}
