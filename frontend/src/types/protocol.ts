export interface ScoreState {
  p1_points: number;
  p2_points: number;
  p1_games: number;
  p2_games: number;
  p1_sets: number;
  p2_sets: number;
  server: number;
  is_tiebreak: boolean;
}

export interface PlayerStats {
  avg_shot_speed_mps?: number | null;
  top_shot_speed_mps?: number | null;
  distance_m: number;
  movement_speed_mps: number;
  serve_count: number;
  rally_win_pct?: number | null;
  confidence: number;
  court_x?: number | null;
  court_y?: number | null;
}

export interface PlayerHeatmap {
  bins_x: number;
  bins_y: number;
  grid: number[][];
}

export interface AnalyticsMessage {
  type: "analytics";
  ts: number;
  frame_index: number;
  fps: number;
  queue_depth: number;
  players: Record<string, PlayerStats>;
  ball_confidence: number;
  rally_active: boolean;
  court_confidence: "ok" | "stale" | "manual";
  heatmaps?: Record<string, PlayerHeatmap>;
  score?: ScoreState | null;
}

export interface PredictionMessage {
  type: "prediction";
  ts: number;
  player_a_win_prob: number;
  player_b_win_prob: number;
  markov_a: number;
  momentum_a: number;
  score: ScoreState;
}

export interface RallyMessage {
  type: "rally";
  ts: number;
  rally_id: number;
  length_shots: number;
  duration_s: number;
  winner?: "A" | "B" | null;
}

export interface VideoFrameMessage {
  type: "video_frame";
  ts: number;
  frame_index: number;
  jpeg_base64: string;
}

export type LiveMessage = AnalyticsMessage | PredictionMessage | RallyMessage;