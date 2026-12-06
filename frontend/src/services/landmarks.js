export const FEATURE_SCHEMA_VERSION = "2.0";
export const LANDMARK_COUNT = 21;
export const LANDMARK_DIMS = 3;
export const SINGLE_HAND_DIM = LANDMARK_COUNT * LANDMARK_DIMS; // 63
export const TWO_HAND_COORD_DIM = 2 * SINGLE_HAND_DIM; // 126
export const PRESENCE_DIM = 2;
export const TOTAL_FEATURE_DIM = TWO_HAND_COORD_DIM + PRESENCE_DIM; // 128

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

/**
 * Convert 21 MediaPipe landmarks ({x, y, z} or [x, y, z]) into a 21x3 numeric matrix.
 */
export function landmarksToMatrix(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length !== LANDMARK_COUNT) {
    throw new Error("Expected exactly 21 MediaPipe hand landmarks.");
  }
  return landmarks.map((pt) => {
    const x = Array.isArray(pt) ? Number(pt[0]) : Number(pt?.x);
    const y = Array.isArray(pt) ? Number(pt[1]) : Number(pt?.y);
    const z = Array.isArray(pt) ? Number(pt[2] ?? 0) : Number(pt?.z ?? 0);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new Error("Landmark coordinates must be finite numbers.");
    }
    return [x, y, z];
  });
}

/**
 * Wrist-center and scale-normalize a 21x3 hand matrix into 63 values in [-1, 1].
 * Matches Python `ml.features.landmarks.normalize_hand_landmarks`.
 */
export function normalizeSingleHand(matrix21x3, aspectRatio = 1.0) {
  if (typeof aspectRatio !== "number" || !Number.isFinite(aspectRatio) || aspectRatio <= 0) {
    throw new Error(`aspectRatio must be a positive finite number, got ${aspectRatio}`);
  }
  const pts = landmarksToMatrix(matrix21x3);
  const [wx0, wy, wz0] = pts[0];
  const wx = wx0 * aspectRatio;
  const wz = wz0 * aspectRatio;
  const centered = pts.map(([x, y, z]) => [x * aspectRatio - wx, y - wy, z * aspectRatio - wz]);

  let maxAbs = 0;
  for (const [cx, cy, cz] of centered) {
    maxAbs = Math.max(maxAbs, Math.abs(cx), Math.abs(cy), Math.abs(cz));
  }

  const out = new Array(SINGLE_HAND_DIM).fill(0);
  if (maxAbs <= 1e-6) {
    return out;
  }
  for (let i = 0; i < LANDMARK_COUNT; i += 1) {
    out[i * 3] = Math.max(-1, Math.min(1, centered[i][0] / maxAbs));
    out[i * 3 + 1] = Math.max(-1, Math.min(1, centered[i][1] / maxAbs));
    out[i * 3 + 2] = Math.max(-1, Math.min(1, centered[i][2] / maxAbs));
  }
  return out;
}

/**
 * Deterministically assign up to 2 detected hands into { left, right, leftPresent, rightPresent }.
 * Matches Python `ml.features.landmarks.order_two_hands`.
 */
export function orderTwoHands(hands, handedness = null, confidences = null) {
  if (!Array.isArray(hands) || hands.length === 0) {
    return { left: null, right: null, leftPresent: false, rightPresent: false };
  }

  const matrices = hands.slice(0, 2).map((h) => landmarksToMatrix(h));
  if (Array.isArray(handedness) && handedness.length === matrices.length) {
    const labels = handedness.map((lbl) => String(lbl ?? "").trim().toLowerCase());
    if (labels.every((lbl) => lbl === "left" || lbl === "right")) {
      if (matrices.length === 1) {
        return labels[0] === "left"
          ? { left: matrices[0], right: null, leftPresent: true, rightPresent: false }
          : { left: null, right: matrices[0], leftPresent: false, rightPresent: true };
      }
      if (labels[0] !== labels[1]) {
        return labels[0] === "left"
          ? { left: matrices[0], right: matrices[1], leftPresent: true, rightPresent: true }
          : { left: matrices[1], right: matrices[0], leftPresent: true, rightPresent: true };
      }
      const confs =
        Array.isArray(confidences) && confidences.length === 2
          ? [Number(confidences[0]), Number(confidences[1])]
          : [1.0, 0.5];
      const primary = confs[0] >= confs[1] ? 0 : 1;
      const secondary = 1 - primary;
      return labels[primary] === "left"
        ? { left: matrices[primary], right: matrices[secondary], leftPresent: true, rightPresent: true }
        : { left: matrices[secondary], right: matrices[primary], leftPresent: true, rightPresent: true };
    }
  }

  // Fallback without handedness: 1 hand -> right slot; 2 hands -> sort by wrist x, then wrist y
  if (matrices.length === 1) {
    return { left: null, right: matrices[0], leftPresent: false, rightPresent: true };
  }
  const sorted = [...matrices].sort((a, b) => {
    if (a[0][0] !== b[0][0]) return a[0][0] - b[0][0];
    return a[0][1] - b[0][1];
  });
  return { left: sorted[0], right: sorted[1], leftPresent: true, rightPresent: true };
}

/**
 * Extract 128-dim two-hand feature vector: [left_63, right_63, left_present, right_present].
 * Matches Python `ml.features.landmarks.extract_two_hand_features`.
 */
export function extractTwoHandFeatures(hands, handedness = null, confidences = null, options = false) {
  let resolvedConfidences = confidences;
  let allowEmpty = false;
  let aspectRatio = 1.0;

  if (confidences && !Array.isArray(confidences) && typeof confidences === "object") {
    resolvedConfidences = null;
    allowEmpty = Boolean(confidences.allowEmpty ?? false);
    aspectRatio = confidences.aspectRatio ?? 1.0;
  } else if (options && typeof options === "object") {
    allowEmpty = Boolean(options.allowEmpty ?? false);
    aspectRatio = options.aspectRatio ?? 1.0;
  } else {
    allowEmpty = Boolean(options);
  }

  if (typeof aspectRatio !== "number" || !Number.isFinite(aspectRatio) || aspectRatio <= 0) {
    throw new Error(`aspectRatio must be a positive finite number, got ${aspectRatio}`);
  }

  const ordered = orderTwoHands(hands, handedness, resolvedConfidences);
  if (!ordered.leftPresent && !ordered.rightPresent) {
    if (allowEmpty) {
      return new Array(TOTAL_FEATURE_DIM).fill(0);
    }
    throw new Error("At least one hand must be detected.");
  }

  const out = new Array(TOTAL_FEATURE_DIM).fill(0);
  if (ordered.leftPresent && ordered.left) {
    const normLeft = normalizeSingleHand(ordered.left, aspectRatio);
    for (let i = 0; i < SINGLE_HAND_DIM; i += 1) {
      out[i] = normLeft[i];
    }
    out[TWO_HAND_COORD_DIM] = 1;
  }
  if (ordered.rightPresent && ordered.right) {
    const normRight = normalizeSingleHand(ordered.right, aspectRatio);
    for (let i = 0; i < SINGLE_HAND_DIM; i += 1) {
      out[SINGLE_HAND_DIM + i] = normRight[i];
    }
    out[TWO_HAND_COORD_DIM + 1] = 1;
  }
  return out;
}

/**
 * Rolling fixed-capacity sequence buffer storing normalized 128-dim frames or raw hand objects.
 */
export class SequenceBuffer {
  constructor(maxLength = 24) {
    this.maxLength = maxLength;
    this.frames = [];
  }

  push(frameFeatures) {
    this.frames.push(frameFeatures);
    if (this.frames.length > this.maxLength) {
      this.frames.shift();
    }
    return this.frames;
  }

  clear() {
    this.frames = [];
  }
}

export function drawHandSkeleton(ctx, landmarks, width, height, strokeColor = "#38bdf8") {
  if (!landmarks || landmarks.length !== LANDMARK_COUNT) return;

  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2.5;
  for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
    const a = landmarks[startIdx];
    const b = landmarks[endIdx];
    const ax = Array.isArray(a) ? a[0] : a.x;
    const ay = Array.isArray(a) ? a[1] : a.y;
    const bx = Array.isArray(b) ? b[0] : b.x;
    const by = Array.isArray(b) ? b[1] : b.y;
    ctx.beginPath();
    ctx.moveTo(ax * width, ay * height);
    ctx.lineTo(bx * width, by * height);
    ctx.stroke();
  }

  ctx.fillStyle = "#f8fafc";
  for (const pt of landmarks) {
    const px = Array.isArray(pt) ? pt[0] : pt.x;
    const py = Array.isArray(pt) ? pt[1] : pt.y;
    ctx.beginPath();
    ctx.arc(px * width, py * height, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function mirrorHandsAndHandedness(hands, handedness = null) {
  const mirroredHands = (hands || []).map((hand) =>
    (hand || []).map((pt) => (Array.isArray(pt) ? [1 - pt[0], pt[1], pt[2]] : { x: 1 - pt.x, y: pt.y, z: pt.z }))
  );
  const mirroredHandedness = Array.isArray(handedness)
    ? handedness.map((lbl) => (lbl === "Left" ? "Right" : lbl === "Right" ? "Left" : lbl))
    : handedness;
  return { hands: mirroredHands, handedness: mirroredHandedness };
}

export function drawTwoHandSkeletons(ctx, leftMatrix, rightMatrix, width, height) {
  ctx.clearRect(0, 0, width, height);
  if (leftMatrix) {
    drawHandSkeleton(ctx, leftMatrix, width, height, "#38bdf8");
  }
  if (rightMatrix) {
    drawHandSkeleton(ctx, rightMatrix, width, height, "#34d399");
  }
}
