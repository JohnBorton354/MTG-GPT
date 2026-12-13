import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TrainingPoint } from "../types";

/** A single-metric companion to LossChart, for the real-run-only fields (lr, gradNorm) that
 * live on a completely different scale than loss - sharing one y-axis with loss would squash
 * whichever series is numerically smaller, so each gets its own small chart instead. Points
 * missing this metric (every simulated point, and any real point logged before the metric
 * existed) are filtered out rather than rendered as a gap. */
export default function MetricChart({
  points,
  dataKey,
  name,
  color,
}: {
  points: TrainingPoint[];
  dataKey: "lr" | "gradNorm";
  name: string;
  color: string;
}) {
  const data = points.filter((p) => p[dataKey] != null);
  if (data.length === 0) return null;
  return (
    <ResponsiveContainer width="100%" height={140}>
      <LineChart data={data} margin={{ top: 4, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="var(--gridline)" vertical={false} />
        <XAxis dataKey="step" tick={{ fill: "var(--text-muted)", fontSize: 10 }} stroke="var(--baseline)" />
        <YAxis tick={{ fill: "var(--text-muted)", fontSize: 10 }} stroke="var(--baseline)" width={46} />
        <Tooltip
          contentStyle={{ background: "var(--surface-1)", border: "1px solid var(--border)", fontSize: "0.74rem" }}
          labelStyle={{ color: "var(--text-primary)" }}
        />
        <Line type="monotone" dataKey={dataKey} name={name} stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}
