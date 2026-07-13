import { useEffect, useRef } from "react";
import { useLiveStore } from "../store/useLiveStore";
import type { LiveMessage } from "../types/protocol";

function wsUrl(path: string): string {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  const host = window.location.host;
  return `${proto}://${host}${path}`;
}

export function useLiveSocket() {
  const wsRef = useRef<WebSocket | null>(null);
  const setConnected = useLiveStore((s) => s.setConnected);
  const setAnalytics = useLiveStore((s) => s.setAnalytics);
  const setPrediction = useLiveStore((s) => s.setPrediction);
  const addRally = useLiveStore((s) => s.addRally);

  useEffect(() => {
    let retry: ReturnType<typeof setTimeout>;
    const connect = () => {
      const ws = new WebSocket(wsUrl("/ws/live"));
      wsRef.current = ws;
      ws.onopen = () => {
        setConnected(true);
        ws.send(JSON.stringify({ type: "ping" }));
      };
      ws.onclose = () => {
        setConnected(false);
        retry = setTimeout(connect, 2000);
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data) as LiveMessage;
        if (msg.type === "analytics") setAnalytics(msg);
        if (msg.type === "prediction") setPrediction(msg);
        if (msg.type === "rally") addRally(msg);
      };
    };
    connect();
    return () => {
      clearTimeout(retry);
      wsRef.current?.close();
    };
  }, [setConnected, setAnalytics, setPrediction, addRally]);
}

export function useVideoSocket() {
  const setVideoConnected = useLiveStore((s) => s.setVideoConnected);
  const setVideoFrame = useLiveStore((s) => s.setVideoFrame);

  useEffect(() => {
    let retry: ReturnType<typeof setTimeout>;
    let ws: WebSocket | null = null;
    const connect = () => {
      ws = new WebSocket(wsUrl("/ws/video"));
      ws.onopen = () => setVideoConnected(true);
      ws.onclose = () => {
        setVideoConnected(false);
        retry = setTimeout(connect, 2000);
      };
      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "video_frame") setVideoFrame(msg);
      };
    };
    connect();
    return () => {
      clearTimeout(retry);
      ws?.close();
    };
  }, [setVideoConnected, setVideoFrame]);
}