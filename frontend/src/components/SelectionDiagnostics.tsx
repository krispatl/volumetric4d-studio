import {useEffect,useState} from "react";
import {API_BASE} from "../api/client";
import {parseSelectionReport, type SelectionReport} from "../capture/selectionReport";

export function SelectionDiagnostics({id,refresh=false}:{id:string;refresh?:boolean}) {
  const [report,setReport]=useState<SelectionReport|null>(null);
  useEffect(()=>{
    const controller=new AbortController();let timer:ReturnType<typeof setTimeout>;
    const read=async()=>{
      try {
        const response=await fetch(`${API_BASE}/sessions/${id}/selection/report.json`,{signal:controller.signal});
        if(response.ok) {const data=parseSelectionReport(await response.json());if(!controller.signal.aborted) setReport(data);}
      } catch { /* Optional diagnostics must not block an existing capture. */ }
      finally {if(refresh && !controller.signal.aborted) timer=setTimeout(()=>void read(),5000);}
    };void read();return ()=>{controller.abort();clearTimeout(timer);};
  },[id,refresh]);
  if(!report) return null;
  const heights=report.diagnostics.map(d=>d.subject_box?.[3]-d.subject_box?.[1]).filter(Number.isFinite);
  return <details className="panel" style={{padding:14,marginBottom:14}}>
    <summary>Selected-person matte · {report.source_size.join(" × ")} source · {report.fps.toFixed(2)} observations/s</summary>
    <p className="text-secondary" style={{fontSize:12}}>Original → {report.matte_core_recovery_version?'pre-repair matte → selected performer with opaque-core recovery':'raw RVM matte → isolated performer with foreground-color recovery'}. {heights.length>0 && <>Subject height: {Math.min(...heights)}–{Math.max(...heights)} source pixels. </>}These are estimated masks, not ground truth.</p>
    {report.matte_core_recovery_version && <p className="text-secondary" style={{fontSize:12}}>High-confidence selected-person interiors can restore missing sleeve/leg opacity from the real video. Uncertain edges retain the matting model’s detail; no adjacent-frame silhouettes or generated pixels are substituted.</p>}
    {report.previews.map(n=><a key={n} href={`${API_BASE}/sessions/${id}/selection/preview_${String(n).padStart(4,"0")}.jpg`} target="_blank" rel="noreferrer">
      <img loading="lazy" alt={`Subject isolation comparison at observation ${n}`} src={`${API_BASE}/sessions/${id}/selection/preview_${String(n).padStart(4,"0")}.jpg`} style={{width:"100%",display:"block",marginTop:8}}/>
    </a>)}
  </details>;
}
