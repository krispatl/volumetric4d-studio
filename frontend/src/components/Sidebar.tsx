import { NavLink } from "react-router-dom";

const linkStyle = (active: boolean): React.CSSProperties => ({
  display: "flex",
  alignItems: "center",
  gap: 10,
  padding: "10px 14px",
  borderRadius: "var(--radius-sm)",
  fontSize: 14,
  fontWeight: 500,
  color: active ? "var(--text-primary)" : "var(--text-secondary)",
  background: active ? "var(--bg-2)" : "transparent",
  border: active ? "1px solid var(--border-subtle)" : "1px solid transparent",
});

export function Sidebar() {
  return (
    <aside
      style={{
        borderRight: "1px solid var(--border-subtle)",
        padding: "24px 16px",
        display: "flex",
        flexDirection: "column",
        gap: 24,
        position: "sticky",
        top: 0,
        height: "100vh",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "0 6px" }}>
        <div
          style={{
            width: 28,
            height: 28,
            borderRadius: 8,
            background: "var(--accent-gradient)",
            boxShadow: "var(--shadow-glow-teal)",
          }}
        />
        <div style={{ fontSize: 15, fontWeight: 700, letterSpacing: "-0.01em" }}>Volumetric4D</div>
      </div>

      <nav style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        <NavLink to="/" style={({ isActive }) => linkStyle(isActive)}>
          Library
        </NavLink>
        <NavLink to="/capture" style={({ isActive }) => linkStyle(isActive)}>
          New Capture
        </NavLink>
        <NavLink to="/multicam" style={({ isActive }) => linkStyle(isActive)}>Multi-angle capture</NavLink>
      </nav>

      <div style={{ marginTop: "auto", padding: "12px 6px", fontSize: 12, color: "var(--text-tertiary)" }}>
        <div>Native 4DGS · local GPU</div>
        <div>Monocular human capture · experimental</div>
      </div>
    </aside>
  );
}
