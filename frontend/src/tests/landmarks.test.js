import { describe, expect, it } from "vitest";
import {
  FEATURE_SCHEMA_VERSION,
  SequenceBuffer,
  TOTAL_FEATURE_DIM,
  TWO_HAND_COORD_DIM,
  extractTwoHandFeatures,
  landmarksToMatrix,
  mirrorHandsAndHandedness,
  orderTwoHands,
} from "../services/landmarks.js";
import { SentenceAccumulator } from "../services/sentence.js";

function makeHand(wristX = 0.25, offset = 0.05) {
  return Array.from({ length: 21 }, (_, i) => ({
    x: i === 0 ? wristX : wristX + offset * (i % 5),
    y: i === 0 ? 0.5 : 0.5 - 0.02 * i,
    z: i === 0 ? 0 : -0.01 * i,
  }));
}

describe("landmarksToMatrix", () => {
  it("converts 21 landmarks into a 21x3 numeric matrix", () => {
    const raw = makeHand(0, 0.01);
    const matrix = landmarksToMatrix(raw);
    expect(matrix).toHaveLength(21);
    expect(matrix[0]).toEqual([0, 0.5, 0]);
  });

  it("rejects wrong landmark count or non-finite values", () => {
    expect(() => landmarksToMatrix([])).toThrow();
    const bad = Array.from({ length: 21 }, () => ({ x: NaN, y: 0, z: 0 }));
    expect(() => landmarksToMatrix(bad)).toThrow();
  });
});

describe("Two-hand feature extraction (128 features)", () => {
  it("exposes v2.0 128-dim schema constants", () => {
    expect(FEATURE_SCHEMA_VERSION).toBe("2.0");
    expect(TWO_HAND_COORD_DIM).toBe(126);
    expect(TOTAL_FEATURE_DIM).toBe(128);
  });

  it("orders left and right hands deterministically by handedness", () => {
    const left = makeHand(0.7, 0.04);
    const right = makeHand(0.2, 0.08);
    const a = extractTwoHandFeatures([right, left], ["Right", "Left"]);
    const b = extractTwoHandFeatures([left, right], ["Left", "Right"]);
    expect(a).toHaveLength(128);
    expect(a[126]).toBe(1);
    expect(a[127]).toBe(1);
    expect(a).toEqual(b);
  });

  it("uses deterministic wrist-x fallback when handedness is unavailable", () => {
    const leftmost = makeHand(0.15, 0.03);
    const rightmost = makeHand(0.75, 0.09);
    const orderedA = orderTwoHands([rightmost, leftmost], null);
    const orderedB = orderTwoHands([leftmost, rightmost], null);
    expect(orderedA.leftPresent).toBe(true);
    expect(orderedA.rightPresent).toBe(true);
    expect(orderedA.left).toEqual(orderedB.left);
    expect(orderedA.right).toEqual(orderedB.right);
  });

  it("pads missing hand with zeros and sets presence indicators cleanly", () => {
    const onlyLeft = makeHand(0.3, 0.05);
    const vec = extractTwoHandFeatures([onlyLeft], ["Left"]);
    expect(vec).toHaveLength(128);
    expect(vec[126]).toBe(1);
    expect(vec[127]).toBe(0);
    expect(vec.slice(63, 126).every((v) => v === 0)).toBe(true);
  });

  it("rejects empty or non-finite hands for static serialization", () => {
    expect(() => extractTwoHandFeatures([], [])).toThrow();
    const bad = makeHand(0.3, 0.05);
    bad[5].x = Infinity;
    expect(() => extractTwoHandFeatures([bad], ["Right"])).toThrow();
  });

  it("normalizes isotropically across 1:1 and 4:3 aspect ratios", () => {
    const aspect = 640 / 480;
    const square = makeHand(0.3, 0.05);
    const wide = square.map((pt) => ({
      x: pt.x / aspect,
      y: pt.y,
      z: pt.z / aspect,
    }));
    const vSquare = extractTwoHandFeatures([square], ["Right"], { aspectRatio: 1.0 });
    const vWide = extractTwoHandFeatures([wide], ["Right"], { aspectRatio: aspect });
    expect(vWide).toHaveLength(128);
    vSquare.forEach((val, idx) => {
      expect(vWide[idx]).toBeCloseTo(val, 5);
    });
    expect(() =>
      extractTwoHandFeatures([square], ["Right"], { aspectRatio: 0 })
    ).toThrow();
  });

  it("mirrors both x coordinates (1 - x) and Left/Right handedness symmetrically", () => {
    const hand = makeHand(0.3, 0.05);
    const { hands: mHands, handedness: mHandedness } = mirrorHandsAndHandedness([hand], ["Left"]);
    expect(mHandedness).toEqual(["Right"]);

    const vOrig = extractTwoHandFeatures([hand], ["Left"]);
    const vMirrored = extractTwoHandFeatures(mHands, mHandedness);
    // Swapped from left [0:63] to right [63:126] with x negated and y,z preserved
    expect(vMirrored[126]).toBe(0);
    expect(vMirrored[127]).toBe(1);
    for (let i = 0; i < 21; i += 1) {
      expect(vMirrored[63 + i * 3]).toBeCloseTo(-vOrig[i * 3], 5);
      expect(vMirrored[63 + i * 3 + 1]).toBeCloseTo(vOrig[i * 3 + 1], 5);
      expect(vMirrored[63 + i * 3 + 2]).toBeCloseTo(vOrig[i * 3 + 2], 5);
    }
  });
});

describe("SequenceBuffer", () => {
  it("caps rolling history at maxLength", () => {
    const buf = new SequenceBuffer(3);
    for (let i = 0; i < 5; i += 1) {
      buf.push({ left: [[i, 0, 0]], right: null });
    }
    expect(buf.frames).toHaveLength(3);
    expect(buf.frames[0].left[0][0]).toBe(2);
  });
});

describe("SentenceAccumulator", () => {
  it("coalesces letters, ignores consecutive duplicates, and resets", () => {
    const acc = new SentenceAccumulator();
    acc.addPrediction("ALPHABET", "H");
    acc.addPrediction("ALPHABET", "H");
    acc.addPrediction("ALPHABET", "I");
    acc.addPrediction("WORD", "Hello");
    expect(acc.text).toBe("HI Hello");
    acc.reset();
    expect(acc.text).toBe("");
  });
});
