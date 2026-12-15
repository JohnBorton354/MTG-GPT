import type { ModelDef } from "../types";
import { purposeInfo } from "../types";

const STATUS_COLOR: Record<ModelDef["status"], string> = {
  untrained: "var(--text-muted)",
  training: "var(--status-warning)",
  paused: "var(--status-warning)",
  trained: "var(--status-good)",
};

export function StatusBadge({ status }: { status: ModelDef["status"] }) {
  return (
    <span className="badge" style={{ color: STATUS_COLOR[status], background: "transparent", border: `1px solid ${STATUS_COLOR[status]}` }}>
      <span className="badge-dot" style={{ background: STATUS_COLOR[status] }} />
      {status}
    </span>
  );
}

export function PurposeBadge({ purpose }: { purpose: ModelDef["purpose"] }) {
  const info = purposeInfo(purpose);
  return (
    <span className="badge" style={{ color: info.color, background: "transparent", border: `1px solid ${info.color}` }}>
      <span className="badge-dot" style={{ background: info.color }} />
      {info.label}
    </span>
  );
}
