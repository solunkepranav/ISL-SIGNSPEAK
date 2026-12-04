import { describe, expect, it } from "vitest";
import { PredictionStabilizer, SentenceAccumulator } from "../services/sentence.js";

describe("SentenceAccumulator", () => {
  it("coalesces fingerspelled letters and separates words cleanly", () => {
    const acc = new SentenceAccumulator();
    acc.addPrediction("ALPHABET", "H");
    acc.addPrediction("ALPHABET", "H"); // consecutive duplicate suppressed
    acc.addPrediction("ALPHABET", "I");
    acc.addPrediction("WORD", "Hello");
    acc.addPrediction("PHRASE", "How are you?");
    expect(acc.text).toBe("HI Hello How are you?");
  });

  it("commits letter buffer on space() and clears on reset()", () => {
    const acc = new SentenceAccumulator();
    acc.addPrediction("NUMBER", "1");
    acc.addPrediction("NUMBER", "2");
    acc.space();
    acc.addPrediction("NUMBER", "2"); // allowed after explicit space boundary
    expect(acc.text).toBe("12 2");

    acc.reset();
    expect(acc.text).toBe("");
  });
});

describe("PredictionStabilizer", () => {
  it("does not commit noisy single-frame flickers and commits only after stable votes", () => {
    const stab = new PredictionStabilizer({ windowSize: 5, minVotes: 3, minConfidence: 0.7, cooldownMs: 1000 });
    const makePred = (cat, lbl, rc = 0.9, ec = 0.9) => ({
      accepted: true,
      category: cat,
      label: lbl,
      router_confidence: rc,
      expert_confidence: ec,
    });

    expect(stab.push(makePred("ALPHABET", "A"), 100).committed).toBe(false);
    expect(stab.push(makePred("WORD", "Food"), 250).committed).toBe(false);
    expect(stab.push(makePred("ALPHABET", "A"), 400).committed).toBe(false);
    const third = stab.push(makePred("ALPHABET", "A"), 550);
    expect(third.committed).toBe(true);
    expect(third.category).toBe("ALPHABET");
    expect(third.label).toBe("A");
  });

  it("rejects frames below live minConfidence threshold", () => {
    const stab = new PredictionStabilizer({ windowSize: 4, minVotes: 3, minConfidence: 0.75 });
    const low = {
      accepted: true,
      category: "NUMBER",
      label: "3",
      router_confidence: 0.9,
      expert_confidence: 0.52,
    };
    expect(stab.push(low, 100).committed).toBe(false);
    expect(stab.push(low, 250).committed).toBe(false);
    const res = stab.push(low, 400);
    expect(res.committed).toBe(false);
    expect(res.reason).toBe("below_live_confidence");
  });
});
