import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useLiveStore } from "../store/useLiveStore";

export function WinProbBar() {
  const prediction = useLiveStore((s) => s.prediction);
  const history = useLiveStore((s) => s.probHistory);
  const a = prediction?.player_a_win_prob ?? 0.5;
  const b = prediction?.player_b_win_prob ?? 0.5;

  return (
    <div className="rounded-xl border border-gray-700 bg-court-panel p-4">
      <h2 className="mb-3 text-lg font-semibold">Win Probability</h2>
      <div className="mb-2 flex h-8 overflow-hidden rounded-full">
        <div className="bg-green-500 transition-all duration-500" style={{ width: `${a * 100}%` }} />
        <div className="bg-orange-500 transition-all duration-500" style={{ width: `${b * 100}%` }} />
      </div>
      <div className="mb-4 flex justify-between text-sm">
        <span>Player A {(a * 100).toFixed(1)}%</span>
        <span>Player B {(b * 100).toFixed(1)}%</span>
      </div>
      <div className="h-40">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={history}>
            <XAxis dataKey="ts" hide />
            <YAxis domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
            <Tooltip formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
            <Line type="monotone" dataKey="a" stroke="#22c55e" dot={false} strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}