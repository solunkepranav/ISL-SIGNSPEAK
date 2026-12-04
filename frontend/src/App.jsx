import React, { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import {
  drawTwoHandSkeletons,
  extractTwoHandFeatures,
  orderTwoHands,
  SequenceBuffer,
} from "./services/landmarks.js";
import { SentenceAccumulator } from "./services/sentence.js";

const WS_URL = "ws://127.0.0.1:8000/ws/recognize";
const WASM_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const HAND_TASK_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const landmarkerRef = useRef(null);
  const wsRef = useRef(null);
  const rafRef = useRef(null);
  const lastSentRef = useRef(0);
  const seqBufRef = useRef(new SequenceBuffer(24));
  const sentenceRef = useRef(new SentenceAccumulator());

  const [cameraActive, setCameraActive] = useState(false);
  const [wsStatus, setWsStatus] = useState("disconnected");
  const [overrideCategory, setOverrideCategory] = useState("AUTO");
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [sentence, setSentence] = useState("");

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  function speakText(text) {
    if (!text || typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    window.speechSynthesis.speak(utterance);
  }

  async function initHandLandmarker() {
    if (landmarkerRef.current) return landmarkerRef.current;
    const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
    const landmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_TASK_URL, delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2,
    });
    landmarkerRef.current = landmarker;
    return landmarker;
  }

  function connectWebSocket() {
    const ws = new WebSocket(WS_URL);
    ws.onopen = () => setWsStatus("connected");
    ws.onclose = () => setWsStatus("disconnected");
    ws.onerror = () => setErrorMsg("Backend WebSocket unavailable at ws://127.0.0.1:8000.");
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setPrediction(data);
      if (data.accepted && data.category && data.label) {
        const prev = sentenceRef.current.text;
        const next = sentenceRef.current.addPrediction(data.category, data.label);
        setSentence(next);
        if (autoSpeak && next !== prev) {
          speakText(data.label);
        }
      }
    };
    wsRef.current = ws;
  }

  async function startCamera() {
    setErrorMsg("");
    try {
      await initHandLandmarker();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      connectWebSocket();
      setCameraActive(true);
      rafRef.current = requestAnimationFrame(processFrame);
    } catch (err) {
      setErrorMsg(err?.message || "Failed to start webcam or MediaPipe HandLandmarker.");
    }
  }

  function stopCamera() {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    if (wsRef.current) wsRef.current.close();
    if (videoRef.current?.srcObject) {
      for (const track of videoRef.current.srcObject.getTracks()) {
        track.stop();
      }
      videoRef.current.srcObject = null;
    }
    seqBufRef.current.clear();
    setCameraActive(false);
    setWsStatus("disconnected");
  }

  function processFrame(now) {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker || video.readyState < 2) {
      rafRef.current = requestAnimationFrame(processFrame);
      return;
    }

    const result = landmarker.detectForVideo(video, now);
    const detectedHands = result?.landmarks || [];
    const handedness = (result?.handednesses || []).map((h) => h?.[0]?.categoryName ?? "");
    const confidences = (result?.handednesses || []).map((h) => h?.[0]?.score ?? 1.0);
    const ordered = orderTwoHands(detectedHands, handedness, confidences);
    const ctx = canvas.getContext("2d");
    drawTwoHandSkeletons(ctx, ordered.left, ordered.right, canvas.width, canvas.height);

    if (
      (ordered.leftPresent || ordered.rightPresent) &&
      wsRef.current?.readyState === WebSocket.OPEN &&
      now - lastSentRef.current >= 150
    ) {
      lastSentRef.current = now;
      const staticFeatures = extractTwoHandFeatures(detectedHands, handedness, confidences);
      const sequence = seqBufRef.current.push(staticFeatures);
      const payload = {
        static_features: staticFeatures,
        sequence_features: sequence,
      };
      if (overrideCategory !== "AUTO") {
        payload.override_category = overrideCategory;
      }
      wsRef.current.send(JSON.stringify(payload));
    }

    rafRef.current = requestAnimationFrame(processFrame);
  }

  return (
    <main className="container">
      <header className="header">
        <div>
          <h1>ISL SignSpeak</h1>
          <p className="subtitle">Browser MediaPipe Landmarks + CUDA MoE Recognition</p>
        </div>
        <span className={`badge ${wsStatus}`}>{wsStatus}</span>
      </header>

      {errorMsg && <div className="alert">{errorMsg}</div>}

      <section className="grid">
        <div className="card video-card">
          <div className="video-stage">
            <video ref={videoRef} width={640} height={480} muted playsInline />
            <canvas ref={canvasRef} width={640} height={480} />
          </div>
          <div className="controls">
            {!cameraActive ? (
              <button onClick={startCamera} className="primary">Start Camera</button>
            ) : (
              <button onClick={stopCamera} className="danger">Stop Camera</button>
            )}
            <label className="select-wrap">
              Mode:
              <select
                value={overrideCategory}
                onChange={(e) => setOverrideCategory(e.target.value)}
              >
                <option value="AUTO">Auto (MoE Router)</option>
                <option value="ALPHABET">Alphabet (A–Z)</option>
                <option value="NUMBER">Number (0–9)</option>
                <option value="WORD">Word</option>
                <option value="PHRASE">Phrase</option>
              </select>
            </label>
          </div>
        </div>

        <div className="card status-card">
          <h2>Recognition Output</h2>
          <div className="prediction-box">
            <div className="sign-label">
              {prediction?.accepted ? prediction.label : "Waiting / Uncertain"}
            </div>
            <div className="meta">
              <span>Category: {prediction?.category ?? "—"}</span>
              <span>
                Router conf:{" "}
                {prediction ? `${(prediction.router_confidence * 100).toFixed(1)}%` : "—"}
              </span>
              <span>
                Expert conf:{" "}
                {prediction?.expert_confidence != null
                  ? `${(prediction.expert_confidence * 100).toFixed(1)}%`
                  : "—"}
              </span>
            </div>
            {prediction && !prediction.accepted && (
              <div className="reason">Rejected: {prediction.reason}</div>
            )}
          </div>

          <h2>Sentence Output</h2>
          <div className="sentence-box">{sentence || "Recognized signs appear here..."}</div>
          <div className="controls">
            <button onClick={() => setSentence(sentenceRef.current.space())}>Space</button>
            <button
              onClick={() => {
                sentenceRef.current.reset();
                setSentence("");
              }}
            >
              Clear
            </button>
            <button onClick={() => speakText(sentence)} disabled={!sentence}>
              Speak
            </button>
            <label className="checkbox-wrap">
              <input
                type="checkbox"
                checked={autoSpeak}
                onChange={(e) => setAutoSpeak(e.target.checked)}
              />
              Auto-speak
            </label>
          </div>
        </div>
      </section>
    </main>
  );
}
