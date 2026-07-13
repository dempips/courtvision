import { useLiveStore } from "../store/useLiveStore";

async function post(path: string, body?: object) {
  await fetch(`/api${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
}

const POINT_LABELS: Record<number, string> = { 0: "0", 1: "15", 2: "30", 3: "40", 4: "AD" };

function formatPoint(value: number): string {
  return POINT_LABELS[value] ?? String(value);
}

export function ScorePanel() {
  const prediction = useLiveStore((s) => s.prediction);
  const analytics = useLiveStore((s) => s.analytics);
  const score = analytics?.score ?? prediction?.score;
  const fromVideo = analytics?.score != null;

  return (
    <div className="rounded-xl border border-gray-700 bg-court-panel p-4">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-lg font-semibold">Score</h2>
        {fromVideo && <span className="text-xs text-green-400">from video</span>}
      </div>
      {score ? (
        <div className="mb-4 grid grid-cols-3 gap-2 text-center text-sm">
          <div>
            <div className="text-gray-400">Points</div>
            <div className="text-xl">
              {formatPoint(score.p1_points)} - {formatPoint(score.p2_points)}
            </div>
          </div>
          <div>
            <div className="text-gray-400">Games</div>
            <div className="text-xl">
              {score.p1_games} - {score.p2_games}
            </div>
          </div>
          <div>
            <div className="text-gray-400">Sets</div>
            <div className="text-xl">
              {score.p1_sets} - {score.p2_sets}
            </div>
          </div>
        </div>
      ) : (
        <p className="mb-4 text-sm text-gray-500">Reading score from video…</p>
      )}
      <div className="flex gap-2">
        <button className="flex-1 rounded bg-green-600 py-2 text-sm" onClick={() => post("/score/point", { player: "A" })}>
          Point A
        </button>
        <button className="flex-1 rounded bg-orange-600 py-2 text-sm" onClick={() => post("/score/point", { player: "B" })}>
          Point B
        </button>
        <button className="rounded bg-gray-700 px-3 py-2 text-sm" onClick={() => post("/score/reset")}>
          Reset
        </button>
      </div>
    </div>
  );
}