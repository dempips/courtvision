import { useState } from "react";
import { useLiveSocket, useVideoSocket } from "./hooks/useWebSocket";
import { CourtHeatmap } from "./components/CourtHeatmap";
import { PlayerStatCards } from "./components/PlayerStatCards";
import { RallyFeed } from "./components/RallyFeed";
import { ScorePanel } from "./components/ScorePanel";
import { StreamSetupModal } from "./components/StreamSetupModal";
import { VideoPanel } from "./components/VideoPanel";
import { WinProbBar } from "./components/WinProbBar";
import { useLiveStore } from "./store/useLiveStore";

export default function App() {
  useLiveSocket();
  useVideoSocket();
  const [modalOpen, setModalOpen] = useState(true);
  const connected = useLiveStore((s) => s.connected);
  const analytics = useLiveStore((s) => s.analytics);

  return (
    <div className="min-h-screen p-4 lg:p-6">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">CourtVision Live</h1>
          <p className="text-sm text-gray-400">Real-time tennis analytics & win prediction</p>
        </div>
        <div className="flex items-center gap-4 text-sm">
          <span className={connected ? "text-green-400" : "text-yellow-400"}>
            WS {connected ? "live" : "connecting"}
          </span>
          {analytics && (
            <span className="text-gray-400">
              {analytics.fps.toFixed(1)} fps · queue {analytics.queue_depth}
            </span>
          )}
          <button className="rounded bg-green-700 px-4 py-2" onClick={() => setModalOpen(true)}>
            Stream
          </button>
        </div>
      </header>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="xl:col-span-2 space-y-4">
          <VideoPanel />
          <WinProbBar />
          <PlayerStatCards />
        </div>
        <div className="space-y-4">
          <ScorePanel />
          <CourtHeatmap />
          <RallyFeed />
        </div>
      </div>

      <StreamSetupModal open={modalOpen} onClose={() => setModalOpen(false)} />
    </div>
  );
}