import { describe, expect, it } from "vitest";
import { SentenceAccumulator } from "../services/sentence.js";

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
