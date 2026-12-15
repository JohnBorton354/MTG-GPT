/** Human-readable elapsed time between two epoch-ms timestamps, e.g. "2m 14s" or "850ms". */
export function formatDuration(startedAt: number, finishedAt?: number): string {
  if (finishedAt == null) return "—";
  const ms = Math.max(0, finishedAt - startedAt);
  if (ms < 1000) return `${ms}ms`;
  const totalSeconds = Math.round(ms / 1000);
  const h = Math.floor(totalSeconds / 3600);
  const m = Math.floor((totalSeconds % 3600) / 60);
  const s = totalSeconds % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}
