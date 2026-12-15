import type { SessionStatus } from "../api/client";

const STYLES: Record<SessionStatus, { color: string; bg: string; label: string; pulse?: boolean }> = {
  created: { color: "#9ba0ae", bg: "rgba(155,160,174,0.14)", label: "Created" },
  uploading: { color: "#ffb84d", bg: "rgba(255,184,77,0.14)", label: "Uploading", pulse: true },
  cancelled: { color: "#9ba0ae", bg: "rgba(155,160,174,0.14)", label: "Cancelled" },
  interrupted: { color: "#ffb84d", bg: "rgba(255,184,77,0.14)", label: "Interrupted" },
  queued: { color: "#ffb84d", bg: "rgba(255,184,77,0.14)", label: "Queued" },
  processing: { color: "#8b7bff", bg: "rgba(139,123,255,0.16)", label: "Processing", pulse: true },
  complete: { color: "#2fe6c4", bg: "rgba(47,230,196,0.14)", label: "Complete" },
  error: { color: "#ff6b6b", bg: "rgba(255,107,107,0.14)", label: "Error" },
};

export function StatusBadge({ status }: { status: SessionStatus }) {
  const s = STYLES[status] ?? STYLES.created;
  return (
    <span className="badge" style={{ color: s.color, background: s.bg }}>
      <span className={`badge-dot${s.pulse ? " pulse" : ""}`} />
      {s.label}
    </span>
  );
}
