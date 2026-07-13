import { useState } from "react";

async function startSession(source: string, url: string) {
  const res = await fetch("/api/session/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source, url }),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Session start failed (${res.status})`);
  }
}

async function stopSession() {
  await fetch("/api/session/stop", { method: "POST" });
}

export function StreamSetupModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [source, setSource] = useState<"file" | "webcam" | "rtsp" | "hls">("file");
  const [url, setUrl] = useState("data/samples/clip30s.mp4");

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div className="w-full max-w-md rounded-xl border border-gray-700 bg-court-panel p-6">
        <h2 className="mb-4 text-xl font-semibold">Stream Setup</h2>
        <label className="mb-2 block text-sm text-gray-400">Source type</label>
        <select
          className="mb-4 w-full rounded bg-gray-800 p-2"
          value={source}
          onChange={(e) => setSource(e.target.value as typeof source)}
        >
          <option value="file">Local file</option>
          <option value="webcam">Webcam</option>
          <option value="rtsp">RTSP</option>
          <option value="hls">HLS</option>
        </select>
        <label className="mb-2 block text-sm text-gray-400">URL / path / index</label>
        <input
          className="mb-6 w-full rounded bg-gray-800 p-2"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
        />
        <div className="flex gap-2">
          <button
            className="flex-1 rounded bg-green-600 py-2"
            onClick={async () => {
              try {
                await startSession(source, url);
                onClose();
              } catch (err) {
                alert(err instanceof Error ? err.message : "Failed to start session");
              }
            }}
          >
            Start
          </button>
          <button className="rounded bg-red-700 px-4 py-2" onClick={() => stopSession()}>
            Stop
          </button>
          <button className="rounded bg-gray-700 px-4 py-2" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}