import { useLiveStore } from "../store/useLiveStore";

export function VideoPanel() {
  const frame = useLiveStore((s) => s.videoFrame);
  const connected = useLiveStore((s) => s.videoConnected);
  return (
    <div className="rounded-xl border border-gray-700 bg-court-panel p-3">
      <div className="mb-2 flex items-center justify-between text-sm text-gray-400">
        <span>Live Feed</span>
        <span className={connected ? "text-green-400" : "text-red-400"}>
          {connected ? "Connected" : "Disconnected"}
        </span>
      </div>
      <div className="aspect-video overflow-hidden rounded-lg bg-black">
        {frame ? (
          <img src={frame} alt="Annotated stream" className="h-full w-full object-contain" />
        ) : (
          <div className="flex h-full items-center justify-center text-gray-500">Waiting for video…</div>
        )}
      </div>
    </div>
  );
}