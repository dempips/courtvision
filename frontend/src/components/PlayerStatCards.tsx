import { useLiveStore } from "../store/useLiveStore";
import type { PlayerStats } from "../types/protocol";

function Card({ label, stats }: { label: string; stats: PlayerStats | undefined }) {
  const s = stats;
  return (
    <div className="rounded-xl border border-gray-700 bg-court-panel p-4">
      <h3 className="mb-3 text-base font-semibold text-green-400">Player {label}</h3>
      <dl className="grid grid-cols-2 gap-2 text-sm">
        <dt className="text-gray-400">Avg shot</dt>
        <dd>{s?.avg_shot_speed_mps != null ? `${s.avg_shot_speed_mps.toFixed(1)} m/s` : "—"}</dd>
        <dt className="text-gray-400">Top shot</dt>
        <dd>{s?.top_shot_speed_mps != null ? `${s.top_shot_speed_mps.toFixed(1)} m/s` : "—"}</dd>
        <dt className="text-gray-400">Distance</dt>
        <dd>{(s?.distance_m ?? 0).toFixed(0)} m</dd>
        <dt className="text-gray-400">Movement</dt>
        <dd>{(s?.movement_speed_mps ?? 0).toFixed(1)} m/s</dd>
        <dt className="text-gray-400">Serves</dt>
        <dd>{s?.serve_count ?? 0}</dd>
        <dt className="text-gray-400">Confidence</dt>
        <dd>{((s?.confidence ?? 0) * 100).toFixed(0)}%</dd>
      </dl>
    </div>
  );
}

export function PlayerStatCards() {
  const players = useLiveStore((s) => s.analytics?.players);
  return (
    <div className="grid grid-cols-2 gap-4">
      <Card label="A" stats={players?.A} />
      <Card label="B" stats={players?.B} />
    </div>
  );
}