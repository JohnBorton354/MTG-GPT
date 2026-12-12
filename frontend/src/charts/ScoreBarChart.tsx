import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export interface ScoreDatum {
  name: string;
  score: number; // 0..1
  simulated: boolean;
}

export default function ScoreBarChart({ data }: { data: ScoreDatum[] }) {
  const pct = data.map((d) => ({ ...d, pct: Math.round(d.score * 100) }));
  return (
    <ResponsiveContainer width="100%" height={Math.max(160, pct.length * 46)}>
      <BarChart data={pct} layout="vertical" margin={{ top: 4, right: 36, bottom: 4, left: 4 }}>
        <CartesianGrid stroke="var(--gridline)" horizontal={false} />
        <XAxis type="number" domain={[0, 100]} tick={{ fill: "var(--text-muted)", fontSize: 11 }} stroke="var(--baseline)" />
        <YAxis
          type="category"
          dataKey="name"
          width={180}
          tick={{ fill: "var(--text-secondary)", fontSize: 12 }}
          stroke="var(--baseline)"
        />
        <Tooltip
          contentStyle={{ background: "var(--surface-1)", border: "1px solid var(--border)", fontSize: "0.78rem" }}
          formatter={(value, _n, p) => [`${value}%${p.payload.simulated ? " (simulated)" : ""}`, "score"]}
        />
        <Bar dataKey="pct" fill="var(--series-blue)" radius={[0, 4, 4, 0]} barSize={18} isAnimationActive={false}>
          <LabelList dataKey="pct" position="right" formatter={(v: unknown) => `${v}%`} fill="var(--text-secondary)" fontSize={11} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
