import { useState } from "react";
import { useLiveStore } from "../store/useLiveStore";

const W = 300;
const H = 140;
const COURT_L = 23.77;
const COURT_W = 10.97;

function heatColor(value: number, max: number): string {
  if (max <= 0 || value <= 0) return "transparent";
  const t = Math.min(1, value / max);
  const r = Math.round(255 * t);
  const g = Math.round(180 * (1 - t));
  return `rgba(${r},${g},40,${0.25 + t * 0.55})`;
}

export function CourtHeatmap() {
  const [side, setSide] = useState<"A" | "B">("A");
  const analytics = useLiveStore((s) => s.analytics);
  const conf = analytics?.court_confidence ?? "stale";
  const heatmap = analytics?.heatmaps?.[side];
  const player = analytics?.players[side];
  const grid = heatmap?.grid ?? [];
  const maxVal = grid.flat().reduce((m, v) => Math.max(m, v), 0);

  const px = player?.court_x != null ? (player.court_x / COURT_L) * (W - 10) + 5 : null;
  const py = player?.court_y != null ? (player.court_y / COURT_W) * (H - 10) + 5 : null;

  return (
    <div className="rounded-xl border border-gray-700 bg-court-panel p-4">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-lg font-semibold">Court Heatmap</h2>
        <div className="flex gap-2">
          {(["A", "B"] as const).map((p) => (
            <button
              key={p}
              onClick={() => setSide(p)}
              className={`rounded px-3 py-1 text-sm ${side === p ? "bg-green-600" : "bg-gray-700"}`}
            >
              {p}
            </button>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded bg-green-950/40">
        <rect x="5" y="5" width={W - 10} height={H - 10} fill="none" stroke="#fff" strokeWidth="1" />
        <line x1={W / 2} y1="5" x2={W / 2} y2={H - 5} stroke="#fff" strokeWidth="0.5" />
        <line x1="5" y1={H / 2} x2={W - 5} y2={H / 2} stroke="#fff" strokeWidth="0.5" />
        {heatmap &&
          grid.map((row, y) =>
            row.map((value, x) => {
              const cellW = (W - 10) / heatmap.bins_x;
              const cellH = (H - 10) / heatmap.bins_y;
              return (
                <rect
                  key={`${x}-${y}`}
                  x={5 + x * cellW}
                  y={5 + y * cellH}
                  width={cellW + 0.5}
                  height={cellH + 0.5}
                  fill={heatColor(value, maxVal)}
                />
              );
            }),
          )}
        {px != null && py != null && (
          <circle
            cx={px}
            cy={py}
            r="5"
            fill={side === "A" ? "#22c55e" : "#f97316"}
            stroke="#fff"
            strokeWidth="1"
          />
        )}
      </svg>
      <p className="mt-2 text-xs text-gray-400">
        Court confidence: {conf}
        {maxVal > 0 ? ` · coverage bins: ${grid.flat().filter((v) => v > 0).length}` : " · waiting for court positions"}
      </p>
    </div>
  );
}