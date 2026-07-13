import { create } from "zustand";
import type {
  AnalyticsMessage,
  PredictionMessage,
  RallyMessage,
  VideoFrameMessage,
} from "../types/protocol";

interface LiveStore {
  connected: boolean;
  videoConnected: boolean;
  analytics: AnalyticsMessage | null;
  prediction: PredictionMessage | null;
  rallies: RallyMessage[];
  probHistory: { ts: number; a: number }[];
  videoFrame: string | null;
  setConnected: (v: boolean) => void;
  setVideoConnected: (v: boolean) => void;
  setAnalytics: (m: AnalyticsMessage) => void;
  setPrediction: (m: PredictionMessage) => void;
  addRally: (m: RallyMessage) => void;
  setVideoFrame: (m: VideoFrameMessage) => void;
}

export const useLiveStore = create<LiveStore>((set) => ({
  connected: false,
  videoConnected: false,
  analytics: null,
  prediction: null,
  rallies: [],
  probHistory: [],
  videoFrame: null,
  setConnected: (connected) => set({ connected }),
  setVideoConnected: (videoConnected) => set({ videoConnected }),
  setAnalytics: (analytics) => set({ analytics }),
  setPrediction: (prediction) =>
    set((s) => ({
      prediction,
      probHistory: [...s.probHistory.slice(-120), { ts: prediction.ts, a: prediction.player_a_win_prob }],
    })),
  addRally: (rally) => set((s) => ({ rallies: [rally, ...s.rallies].slice(0, 50) })),
  setVideoFrame: (frame) => set({ videoFrame: `data:image/jpeg;base64,${frame.jpeg_base64}` }),
}));