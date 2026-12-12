import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TrainingPoint } from "../types";

export default function LossChart({ points }: { points: TrainingPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={points} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid stroke="var(--gridline)" vertical={false} />
        <XAxis
          dataKey="step"
          tick={{ fill: "var(--text-muted)", fontSize: 11 }}
          stroke="var(--baseline)"
          label={{ value: "step", position: "insideBottom", offset: -2, fill: "var(--text-muted)", fontSize: 11 }}
        />
        <YAxis tick={{ fill: "var(--text-muted)", fontSize: 11 }} stroke="var(--baseline)" width={38} />
        <Tooltip
          contentStyle={{ background: "var(--surface-1)", border: "1px solid var(--border)", fontSize: "0.78rem" }}
          labelStyle={{ color: "var(--text-primary)" }}
        />
        <Legend wrapperStyle={{ fontSize: "0.78rem" }} />
        <Line type="monotone" dataKey="loss" name="train loss" stroke="var(--series-blue)" strokeWidth={2} dot={false} isAnimationActive={false} />
        <Line type="monotone" dataKey="valLoss" name="val loss" stroke="var(--series-aqua)" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}
