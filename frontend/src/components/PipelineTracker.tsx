interface Stage {
  key: string;
  label: string;
  hint: string;
}

const STAGES: Stage[] = [
  { key: "preprocess", label: "Pose & Matting", hint: "Frame extraction, selected-person tracking and matting" },
  { key: "reconstruct", label: "Gaussian Fitting", hint: "Reconstructing the selected representation" },
  { key: "export", label: "Export", hint: "Saving the model and playback data" },
  { key: "done", label: "Complete", hint: "Ready to view" },
];

function stageState(stageKey: string, currentStage: string | null, status: string): "done" | "active" | "pending" {
  const order = STAGES.map((s) => s.key);
  const curIdx = order.indexOf(currentStage ?? "");
  const idx = order.indexOf(stageKey);
  if (status === "complete") return "done";
  if (["error", "cancelled", "interrupted"].includes(status)) return idx < curIdx ? "done" : "pending";
  if (status !== "processing") return "pending";
  if (curIdx === -1) return "pending";
  if (idx < curIdx) return "done";
  if (idx === curIdx) return "active";
  return "pending";
}

export function PipelineTracker({
  currentStage,
  status,
  pct,
  message,
}: {
  currentStage: string | null;
  status: string;
  pct: number;
  message: string;
}) {
  return (
    <div className="panel" style={{ padding: 28 }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
        {STAGES.map((stage) => {
          const state = stageState(stage.key, currentStage, status);
          return (
            <div key={stage.key} style={{ display: "flex", gap: 16, alignItems: "flex-start" }}>
              <div
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: "50%",
                  flexShrink: 0,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 13,
                  fontWeight: 700,
                  background:
                    state === "done"
                      ? "var(--accent-teal-dim)"
                      : state === "active"
                      ? "var(--accent-violet-dim)"
                      : "var(--bg-2)",
                  color: state === "done" ? "var(--accent-teal)" : state === "active" ? "var(--accent-violet)" : "var(--text-tertiary)",
                  border: `1px solid ${state === "pending" ? "var(--border-subtle)" : "transparent"}`,
                }}
                className={state === "active" ? "pulse" : undefined}
              >
                {state === "done" ? "✓" : STAGES.indexOf(stage) + 1}
              </div>
              <div style={{ flex: 1 }}>
                <div
                  style={{
                    fontSize: 14,
                    fontWeight: 600,
                    color: state === "pending" ? "var(--text-tertiary)" : "var(--text-primary)",
                  }}
                >
                  {stage.label}
                </div>
                <div style={{ fontSize: 12, color: "var(--text-tertiary)", marginTop: 2 }}>{stage.hint}</div>
                {state === "active" && (
                  <div style={{ marginTop: 10 }}>
                    <div
                      style={{
                        height: 6,
                        borderRadius: 4,
                        background: "var(--bg-2)",
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          height: "100%",
                          width: `${Math.round(pct * 100)}%`,
                          background: "var(--accent-gradient)",
                          transition: "width 0.3s ease",
                        }}
                      />
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 6 }}>
                      {message} — {Math.round(pct * 100)}%
                    </div>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
