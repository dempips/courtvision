import { useLiveStore } from "../store/useLiveStore";

export function RallyFeed() {
  const rallies = useLiveStore((s) => s.rallies);
  return (
    <div className="rounded-xl border border-gray-700 bg-court-panel p-4">
      <h2 className="mb-3 text-lg font-semibold">Rally Feed</h2>
      <ul className="max-h-48 space-y-2 overflow-y-auto text-sm">
        {rallies.length === 0 && <li className="text-gray-500">No rallies yet</li>}
        {rallies.map((r) => (
          <li key={r.rally_id} className="rounded bg-gray-800/80 px-3 py-2">
            Rally #{r.rally_id} — {r.length_shots} shots, {r.duration_s.toFixed(1)}s
            {r.winner ? ` · Winner ${r.winner}` : ""}
          </li>
        ))}
      </ul>
    </div>
  );
}