import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type StudioSession } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";

function formatDate(iso: string) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function Library() {
  const [sessions, setSessions] = useState<StudioSession[] | null>(null);
  const [error, setError] = useState("");
  const [trash, setTrash] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);

  const refresh = () => api.listSessions(trash).then(s=>{setSessions(s);setError("");}).catch(e=>setError(`Studio unavailable: ${String(e)}. Retrying…`));

  useEffect(() => {
    let cancelled=false;
    const poll=()=>api.listSessions(trash).then(s=>{if(!cancelled) {setSessions(s);setError("");}})
      .catch(e=>{if(!cancelled) setError(`Studio unavailable: ${String(e)}. Retrying…`);});
    void poll();
    const id = setInterval(()=>void poll(), 4000);
    return () => {cancelled=true;clearInterval(id);};
  }, [trash]);

  const handleDelete = async (id: string) => {
    // No preventDefault/stopPropagation needed here: the delete button is a
    // sibling of the card's <Link>, not nested inside it (see the card
    // markup below), so clicking it never triggers the anchor's navigation
    // in the first place.
    setBusy(id);
    try {await (trash ? api.restoreSession(id) : api.deleteSession(id)); await refresh();}
    catch(e) {setError(String(e));}
    finally {setBusy(null);}
  };

  return (
    <div style={{ padding: "40px 48px", maxWidth: 1200 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 32 }}>
        <div>
          <h1 style={{ fontSize: 28, fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>{trash ? "Trash" : "Capture Library"}</h1>
          <p className="text-secondary" style={{ marginTop: 6 }}>
            {trash ? "Original videos and trained models are retained. Restore any capture below." : "Every monocular capture and its reconstructed 4D avatar, in one place."}
          </p>
        </div>
        <Link to="/capture" className="btn btn-primary">
          + New Capture
        </Link>
        <button className="btn" onClick={()=>{setSessions(null);setTrash(v=>!v);}}>{trash ? "Back to Library" : "Trash"}</button>
      </div>

      {error && <p role="alert" style={{color:"var(--danger)"}}>{error}</p>}
      {sessions === null && <div className="text-secondary">Loading…</div>}

      {sessions && sessions.length === 0 && (
        <div className="panel fade-in" style={{ padding: 48, textAlign: "center" }}>
          <div style={{ fontSize: 15, fontWeight: 600, marginBottom: 8 }}>{trash ? "Trash is empty" : "No captures yet"}</div>
          <p className="text-secondary" style={{ marginBottom: 20 }}>
            Record from your webcam to create your first 4D human avatar.
          </p>
          <Link to="/capture" className="btn btn-primary">
            Start capturing
          </Link>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: 18 }}>
        {sessions?.map((s) => (
          // The card is a plain <div>, NOT itself a <Link>/<a> -- a <button>
          // nested inside an <a> is invalid HTML and breaks keyboard/
          // assistive-tech navigation (the delete button would be
          // unreachable/ambiguous as a focus stop inside the anchor's own
          // tab stop). The Link and the delete button are separate siblings
          // here instead, positioned via CSS to preserve the original look.
          <div key={s.id} className="panel fade-in" style={{ padding: 20, position: "relative", overflow: "hidden" }}>
            <Link to={`/sessions/${s.id}`} style={{ display: "block" }}>
              <div
                style={{
                  height: 120,
                  borderRadius: "var(--radius-md)",
                  background:
                    s.status === "complete"
                      ? "linear-gradient(135deg, rgba(47,230,196,0.18), rgba(139,123,255,0.18))"
                      : "var(--bg-2)",
                  marginBottom: 16,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <span style={{ fontSize: 12, color: "var(--text-tertiary)" }}>
                  {s.status === "complete" ? "Open 4D performance" : s.source}
                </span>
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                <div>
                  <div style={{ fontWeight: 600, fontSize: 15 }}>{s.name}</div>
                  <div className="text-tertiary" style={{ fontSize: 12, marginTop: 4 }}>
                    {formatDate(s.created_at)}
                  </div>
                </div>
                <StatusBadge status={s.status} />
              </div>
            </Link>
            <button
              className="btn btn-danger"
              style={{ marginTop: 16, padding: "6px 12px", fontSize: 12 }}
              onClick={() => void handleDelete(s.id)}
              disabled={busy === s.id || ["queued", "processing", "uploading"].includes(s.status)}
            >
              {trash ? "Restore" : "Move to trash"}
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
