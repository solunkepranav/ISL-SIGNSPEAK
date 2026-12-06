import React, { useEffect, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import {
  drawTwoHandSkeletons,
  extractTwoHandFeatures,
  mirrorHandsAndHandedness,
  orderTwoHands,
  SequenceBuffer,
} from "./services/landmarks.js";
import { PredictionStabilizer, SentenceAccumulator } from "./services/sentence.js";

const API_BASE = "http://127.0.0.1:8000";
const WS_URL = "ws://127.0.0.1:8000/ws/recognize";
const WASM_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const HAND_TASK_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const DEFAULT_CLASSES = {
  ALPHABET: "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split(""),
  NUMBER: "0123456789".split(""),
  WORD: ["Hello", "Thank you", "Sorry", "Please", "Help", "Yes", "No", "Water", "Food", "Good", "Bad", "Name", "Friend", "Home", "Stop"],
  PHRASE: [
    "How are you?",
    "What is your name?",
    "My name is...",
    "I need help.",
    "Thank you very much.",
    "Where are you going?",
    "I am fine.",
    "Please help me.",
    "Good morning.",
    "See you later.",
  ],
};

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const landmarkerRef = useRef(null);
  const wsRef = useRef(null);
  const rafRef = useRef(null);
  const lastSentRef = useRef(0);
  const lastSeqPushRef = useRef(0);
  const noHandsSinceRef = useRef(0);
  const seqBufRef = useRef(new SequenceBuffer(24));
  const sentenceRef = useRef(new SentenceAccumulator());
  const stabilizerRef = useRef(
    new PredictionStabilizer({ windowSize: 6, minVotes: 4, minConfidence: 0.7, cooldownMs: 1400 })
  );

  const [cameraActive, setCameraActive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [mirrorCamera, setMirrorCamera] = useState(true);
  const [flipStreamLR, setFlipStreamLR] = useState(false);
  const [wsStatus, setWsStatus] = useState("disconnected");
  const [overrideCategory, setOverrideCategory] = useState("AUTO");
  const [minConfidence, setMinConfidence] = useState(0.7);
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [stability, setStability] = useState({ voteCount: 0, requiredVotes: 4, label: null });
  const [handState, setHandState] = useState({ left: false, right: false });
  const [sentence, setSentence] = useState("");

  // Calibration state
  const [classMap, setClassMap] = useState(DEFAULT_CLASSES);
  const [calCategory, setCalCategory] = useState("ALPHABET");
  const [calLabel, setCalLabel] = useState("A");
  const [calStatus, setCalStatus] = useState("");
  const [adapting, setAdapting] = useState(false);
  const captureQueueRef = useRef(0);
  const lastCaptureAtRef = useRef(0);

  // Refs prevent stale closures inside requestAnimationFrame & WebSocket handlers
  const overrideCategoryRef = useRef(overrideCategory);
  const autoSpeakRef = useRef(autoSpeak);
  const mirrorCameraRef = useRef(mirrorCamera);
  const flipStreamLRRef = useRef(flipStreamLR);
  const minConfidenceRef = useRef(minConfidence);
  const pausedRef = useRef(paused);
  const calTargetRef = useRef({ category: calCategory, label: calLabel });

  useEffect(() => {
    overrideCategoryRef.current = overrideCategory;
  }, [overrideCategory]);

  useEffect(() => {
    autoSpeakRef.current = autoSpeak;
  }, [autoSpeak]);

  useEffect(() => {
    mirrorCameraRef.current = mirrorCamera;
  }, [mirrorCamera]);

  useEffect(() => {
    flipStreamLRRef.current = flipStreamLR;
  }, [flipStreamLR]);

  useEffect(() => {
    minConfidenceRef.current = minConfidence;
    stabilizerRef.current.minConfidence = minConfidence;
  }, [minConfidence]);

  useEffect(() => {
    pausedRef.current = paused;
  }, [paused]);

  useEffect(() => {
    calTargetRef.current = { category: calCategory, label: calLabel };
  }, [calCategory, calLabel]);

  useEffect(() => {
    fetch(`${API_BASE}/classes`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && data.ALPHABET) setClassMap(data);
      })
      .catch(() => {});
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
      minHandDetectionConfidence: 0.35,
      minHandPresenceConfidence: 0.35,
      minTrackingConfidence: 0.35,
    });
    landmarkerRef.current = landmarker;
    return landmarker;
  }

  function connectWebSocket() {
    const ws = new WebSocket(WS_URL);
    ws.onopen = () => setWsStatus("connected");
    ws.onclose = () => setWsStatus("disconnected");
    ws.onerror = () => setErrorMsg(`Backend WebSocket unavailable at ${WS_URL}.`);
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setPrediction(data);
      if (pausedRef.current) return;

      const stab = stabilizerRef.current.push(data, Date.now());
      setStability({
        voteCount: stab.voteCount,
        requiredVotes: stab.requiredVotes,
        label: stab.label,
      });

      if (stab.committed && stab.category && stab.label) {
        const prev = sentenceRef.current.text;
        const next = sentenceRef.current.addPrediction(stab.category, stab.label);
        setSentence(next);
        if (autoSpeakRef.current && next !== prev) {
          speakText(stab.label);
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
    stabilizerRef.current.reset();
    setCameraActive(false);
    setWsStatus("disconnected");
  }

  async function sendCalibrationSample(staticFeatures, sequenceFeatures) {
    const { category, label } = calTargetRef.current;
    try {
      const resp = await fetch(`${API_BASE}/demo/capture`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category,
          label,
          static_features: staticFeatures,
          sequence_features: sequenceFeatures,
        }),
      });
      if (resp.ok) {
        const info = await resp.json();
        setCalStatus(
          `Captured ${category}: ${label} (remaining: ${captureQueueRef.current}, total saved: ${info.saved_total})`
        );
      }
    } catch {
      setCalStatus("Capture failed — ensure backend is running.");
    }
  }

  async function runAdaptation() {
    setAdapting(true);
    setCalStatus("Adapting Router & Experts on CUDA (~15s)...");
    try {
      const resp = await fetch(`${API_BASE}/demo/adapt`, { method: "POST" });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        setCalStatus(`Adaptation failed: ${err.detail || resp.statusText}`);
      } else {
        stabilizerRef.current.reset();
        setCalStatus("Adaptation complete! Models hot-reloaded on backend.");
      }
    } catch {
      setCalStatus("Adaptation request failed — ensure backend is running.");
    } finally {
      setAdapting(false);
    }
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
    const rawHands = result?.landmarks || [];
    const rawHandedness = (result?.handednesses || []).map((h) => h?.[0]?.categoryName ?? "");
    // CSS `.mirrored` flips preview only; only apply geometric L/R mirror when raw stream needs flipping
    const { hands: detectedHands, handedness } = flipStreamLRRef.current
      ? mirrorHandsAndHandedness(rawHands, rawHandedness)
      : { hands: rawHands, handedness: rawHandedness };
    const confidences = (result?.handednesses || []).map((h) => h?.[0]?.score ?? 1.0);
    const ordered = orderTwoHands(detectedHands, handedness, confidences);

    setHandState({ left: ordered.leftPresent, right: ordered.rightPresent });
    const ctx = canvas.getContext("2d");
    const drawOrdered = flipStreamLRRef.current
      ? orderTwoHands(rawHands, rawHandedness, confidences)
      : ordered;
    drawTwoHandSkeletons(ctx, drawOrdered.left, drawOrdered.right, canvas.width, canvas.height);

    const hasHands = ordered.leftPresent || ordered.rightPresent;
    if (hasHands) {
      noHandsSinceRef.current = 0;
      const aspectRatio =
        video.videoWidth > 0 && video.videoHeight > 0
          ? video.videoWidth / video.videoHeight
          : 1.0;
      const staticFeatures = extractTwoHandFeatures(detectedHands, handedness, confidences, {
        aspectRatio,
      });
      if (now - lastSeqPushRef.current >= 65 || seqBufRef.current.frames.length === 0) {
        lastSeqPushRef.current = now;
        seqBufRef.current.push(staticFeatures);
      }
      const sequence = seqBufRef.current.frames;

      if (captureQueueRef.current > 0 && now - lastCaptureAtRef.current >= 140) {
        lastCaptureAtRef.current = now;
        captureQueueRef.current -= 1;
        void sendCalibrationSample(staticFeatures, sequence);
      }

      if (
        !pausedRef.current &&
        wsRef.current?.readyState === WebSocket.OPEN &&
        now - lastSentRef.current >= 150
      ) {
        lastSentRef.current = now;
        const payload = {
          static_features: staticFeatures,
          sequence_features: sequence,
          min_confidence: minConfidenceRef.current,
        };
        if (overrideCategoryRef.current !== "AUTO") {
          payload.override_category = overrideCategoryRef.current;
        }
        wsRef.current.send(JSON.stringify(payload));
      }
    } else {
      if (noHandsSinceRef.current === 0) {
        noHandsSinceRef.current = now;
      } else if (now - noHandsSinceRef.current >= 350 && seqBufRef.current.frames.length > 0) {
        seqBufRef.current.clear();
        stabilizerRef.current.reset();
        setStability({ voteCount: 0, requiredVotes: 4, label: null });
      }
    }

    rafRef.current = requestAnimationFrame(processFrame);
  }

  return (
    <main className="container">
      <header className="header">
        <div>
          <h1>ISL SignSpeak</h1>
          <p className="subtitle">Two-Hand MediaPipe Landmarks (128-dim) + CUDA MoE Recognition</p>
        </div>
        <span className={`badge ${wsStatus}`}>{wsStatus}</span>
      </header>

      {errorMsg && <div className="alert">{errorMsg}</div>}

      <section className="grid">
        <div className="card video-card">
          <div className={`video-stage ${mirrorCamera ? "mirrored" : ""}`}>
            <video ref={videoRef} width={640} height={480} muted playsInline />
            <canvas ref={canvasRef} width={640} height={480} />
          </div>
          <div className="hand-pills">
            <span className={`pill ${handState.left ? "on" : ""}`}>
              Left Hand: {handState.left ? "Detected" : "—"}
            </span>
            <span className={`pill ${handState.right ? "on" : ""}`}>
              Right Hand: {handState.right ? "Detected" : "—"}
            </span>
          </div>
          <div className="controls">
            {!cameraActive ? (
              <button onClick={startCamera} className="primary">Start Camera</button>
            ) : (
              <button onClick={stopCamera} className="danger">Stop Camera</button>
            )}
            <button
              onClick={() => {
                stabilizerRef.current.reset();
                setPaused((p) => !p);
              }}
              disabled={!cameraActive}
            >
              {paused ? "Resume" : "Pause"}
            </button>
            <label className="select-wrap">
              Mode:
              <select
                value={overrideCategory}
                onChange={(e) => {
                  stabilizerRef.current.reset();
                  setOverrideCategory(e.target.value);
                }}
              >
                <option value="AUTO">Auto (MoE Router)</option>
                <option value="ALPHABET">Alphabet (A–Z)</option>
                <option value="NUMBER">Number (0–9)</option>
                <option value="WORD">Word</option>
                <option value="PHRASE">Phrase</option>
              </select>
            </label>
            <label className="checkbox-wrap">
              <input
                type="checkbox"
                checked={mirrorCamera}
                onChange={(e) => setMirrorCamera(e.target.checked)}
              />
              Mirror Display
            </label>
            <label className="checkbox-wrap" title="Only enable if raw camera driver sends mirrored pixels">
              <input
                type="checkbox"
                checked={flipStreamLR}
                onChange={(e) => setFlipStreamLR(e.target.checked)}
              />
              Flip L/R Stream
            </label>
          </div>
          <div className="controls">
            <label className="range-wrap">
              Confidence Gate: <strong>{Math.round(minConfidence * 100)}%</strong>
              <input
                type="range"
                min="0.45"
                max="0.90"
                step="0.05"
                value={minConfidence}
                onChange={(e) => setMinConfidence(Number(e.target.value))}
              />
            </label>
          </div>
        </div>

        <div className="card status-card">
          <h2>Recognition Output</h2>
          <div className="prediction-box">
            <div className="sign-label">
              {paused
                ? "Paused"
                : prediction?.accepted
                  ? prediction.label
                  : "Waiting / Uncertain"}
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
            <div className="stability-row">
              <span>
                Hold steady to commit ({stability.voteCount}/{stability.requiredVotes} votes)
                {stability.label ? `: ${stability.label}` : ""}
              </span>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(100, (stability.voteCount / stability.requiredVotes) * 100)}%`,
                  }}
                />
              </div>
            </div>
            {prediction && !prediction.accepted && (
              <div className="reason">Rejected: {prediction.reason}</div>
            )}
          </div>

          <h2>Sentence Output</h2>
          <div className="sentence-box">{sentence || "Hold a steady sign to add here..."}</div>
          <div className="controls">
            <button onClick={() => setSentence(sentenceRef.current.space())}>Space</button>
            <button
              onClick={() => {
                sentenceRef.current.reset();
                stabilizerRef.current.reset();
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

          <details className="calibration-panel">
            <summary>Quick Webcam Calibration (Adapt Demo Signs to Your Camera)</summary>
            <div className="controls">
              <label className="select-wrap">
                Category:
                <select
                  value={calCategory}
                  onChange={(e) => {
                    const nextCat = e.target.value;
                    setCalCategory(nextCat);
                    setCalLabel(classMap[nextCat]?.[0] || "");
                  }}
                >
                  {Object.keys(classMap).map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </select>
              </label>
              <label className="select-wrap">
                Sign:
                <select value={calLabel} onChange={(e) => setCalLabel(e.target.value)}>
                  {(classMap[calCategory] || []).map((lbl) => (
                    <option key={lbl} value={lbl}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="controls">
              <button
                onClick={() => {
                  captureQueueRef.current = 15;
                  setCalStatus(`Hold "${calLabel}" steady... capturing 15 samples.`);
                }}
                disabled={!cameraActive || adapting}
              >
                Capture 15 Samples
              </button>
              <button
                className="primary"
                onClick={runAdaptation}
                disabled={adapting}
              >
                {adapting ? "Adapting..." : "Adapt Models (CUDA)"}
              </button>
            </div>
            {calStatus && <div className="cal-status">{calStatus}</div>}
          </details>
        </div>
      </section>
    </main>
  );
}
