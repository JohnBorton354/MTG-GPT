import { PURPOSES, purposeInfo, type Purpose } from "../types";

interface Props {
  scores: Record<string, number>;
  winner: string;
}

/**
 * Horizontal bar per route, fixed categorical color + order (never re-sorted/recolored by
 * value) per the identity-by-entity rule. Direct percentage labels since there are only 5 bars.
 */
export default function ConfidenceBars({ scores, winner }: Props) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
      {PURPOSES.map((p) => {
        const value = scores[p.id] ?? 0;
        const pct = Math.round(value * 100);
        return (
          <div key={p.id} style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
            <div
              style={{
                width: "11rem",
                fontSize: "0.82rem",
                color: p.id === winner ? "var(--text-primary)" : "var(--text-secondary)",
                fontWeight: p.id === winner ? 600 : 400,
                flexShrink: 0,
              }}
            >
              {p.label}
            </div>
            <div
              style={{
                flex: 1,
                height: "10px",
                background: "var(--gridline)",
                borderRadius: "4px",
                position: "relative",
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  width: `${pct}%`,
                  background: p.color,
                  borderRadius: "4px",
                  transition: "width 0.3s ease",
                }}
              />
            </div>
            <div className="tabular-nums muted" style={{ width: "3rem", textAlign: "right", fontSize: "0.82rem" }}>
              {pct}%
            </div>
          </div>
        );
      })}
      <div className="secondary-text" style={{ fontSize: "0.82rem", marginTop: "0.2rem" }}>
        Routed to: <strong>{purposeInfo(winner as Purpose).label}</strong>
      </div>
    </div>
  );
}
