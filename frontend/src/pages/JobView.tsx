import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, type StudioSession } from "../api/client";
import { PipelineTracker } from "../components/PipelineTracker";
import { StatusBadge } from "../components/StatusBadge";
import {SelectionDiagnostics} from "../components/SelectionDiagnostics";

export function JobView() {
  const { id } = useParams<{ id: string }>();
  const navigate=useNavigate();
  const [session,setSession]=useState<StudioSession | null>(null);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);
  useEffect(()=>{
    if(!id) return;
    const controller=new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    // SQLite is authoritative. Polling also catches worker-process progress,
    // completed jobs after a refresh, and reconnects after server restarts.
    const poll=async()=>{
      try {
        const next=await api.getSession(id,controller.signal);
        if(controller.signal.aborted) return;
        setSession(next); setError("");
        if(next.status==="complete") navigate(`/sessions/${id}/view`,{replace:true});
      } catch(e) {
        if(!controller.signal.aborted) setError(`Connection unavailable: ${String(e)}. Retrying automatically…`);
      } finally {if(!controller.signal.aborted) timer=setTimeout(()=>void poll(),2000);}
    };
    void poll();
    return ()=>{controller.abort(); clearTimeout(timer);};
  },[id,navigate]);
  async function action(kind: "cancel" | "retry") {
    if(!id || busy) return;
    setBusy(true); setError("");
    try {
      await (kind==="cancel" ? api.cancelJob(id) : api.retryJob(id));
      setSession(await api.getSession(id));
    } catch(e) {setError(String(e));}
    finally {setBusy(false);}
  }
  const retryable=session && ["error","cancelled","interrupted"].includes(session.status) && session.video_path;
  let candidate: {point_budget?: number; geometry_provider?: string} | undefined;
  try { candidate=JSON.parse(session?.meta_json ?? '{}').fidelity_candidate; } catch { /* Optional legacy metadata. */ }
  return <div style={{padding:"40px 48px",maxWidth:800}}>
    <Link className="btn" to="/">Back to Library</Link>
    {error && <p role="alert" style={{color:"var(--danger)"}}>{error}</p>}
    {!session ? <p>Loading session…</p> : <>
      <div style={{display:"flex",gap:16,justifyContent:"space-between",alignItems:"center",margin:"24px 0"}}>
        <h1 style={{fontSize:26,margin:0}}>{session.name}</h1><StatusBadge status={session.status}/>
      </div>
      <p className="text-secondary">Reconstruction runs locally, one GPU job at a time. You can leave this page; keep Studio running.</p>
      {candidate && <p>Fidelity R5 candidate · {typeof candidate.point_budget==='number'?candidate.point_budget.toLocaleString():'—'} stored budget · {candidate.geometry_provider==='sam3d_body'?'SAM 3D Body (MHR)':'SMPL-X'} geometry guide · session {session.id}. Original capture preserved.</p>}
      {session.status==="queued" && <p role="status">Waiting for the GPU. The queue survives a Studio restart.</p>}
      {session.status==="created" && <p>No video was received. <Link to="/capture">Start a new capture</Link>.</p>}
      {session.status==="uploading" && <p>Video upload or validation is in progress.</p>}
      {session.status==="processing" && !session.current_stage && <p role="status">{session.progress_message ?? "Starting reconstruction worker…"}</p>}
      <PipelineTracker currentStage={session.current_stage} status={session.status} pct={session.progress_pct} message={session.progress_message ?? "Starting…"}/>
      {id && <SelectionDiagnostics id={id} refresh={session.status==="processing"}/>}
      {session.error_message && <div className="panel" style={{padding:18,marginTop:18}}>
        <p role="alert" style={{color:"var(--danger)"}}>{session.error_message.split("\n")[0]}</p>
        {session.error_message.includes("\n") && <details><summary>Technical details</summary><pre style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere",fontSize:12}}>{session.error_message}</pre></details>}
      </div>}
      <div style={{display:"flex",gap:12,marginTop:20}}>
        {["queued","processing"].includes(session.status) && <button className="btn btn-danger" disabled={busy} onClick={()=>void action("cancel")}>{busy ? "Stopping…" : "Cancel reconstruction"}</button>}
        {retryable && <button className="btn btn-primary" disabled={busy} onClick={()=>void action("retry")}>{busy ? "Queuing…" : "Retry reconstruction"}</button>}
      </div>
      {retryable && <p className="text-secondary" style={{fontSize:12}}>Your original video and selection are retained. Fidelity resumes its latest matching optimizer checkpoint when available; other modes restart reconstruction.</p>}
    </>}
  </div>;
}
