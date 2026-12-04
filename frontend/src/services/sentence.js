export class SentenceAccumulator {
  constructor() {
    this.tokens = [];
    this.letterBuffer = [];
    this.lastEmitted = null;
  }

  addPrediction(category, label, dedupeConsecutive = true) {
    const key = `${category}:${label}`;
    if (dedupeConsecutive && this.lastEmitted === key) {
      return this.text;
    }
    this.lastEmitted = key;

    if (category === "ALPHABET" || category === "NUMBER") {
      this.letterBuffer.push(label);
    } else {
      this._flushLetters();
      this.tokens.push(label);
    }
    return this.text;
  }

  _flushLetters() {
    if (this.letterBuffer.length > 0) {
      this.tokens.push(this.letterBuffer.join(""));
      this.letterBuffer = [];
    }
  }

  space() {
    this._flushLetters();
    this.lastEmitted = null;
    return this.text;
  }

  reset() {
    this.tokens = [];
    this.letterBuffer = [];
    this.lastEmitted = null;
  }

  get text() {
    const parts = [...this.tokens];
    if (this.letterBuffer.length > 0) {
      parts.push(this.letterBuffer.join(""));
    }
    return parts.join(" ");
  }
}

/**
 * Temporal majority-vote stabilizer preventing frame-by-frame flicker from entering
 * the sentence output until the same sign holds steady across `minVotes` of `windowSize`.
 */
export class PredictionStabilizer {
  constructor({
    windowSize = 6,
    minVotes = 4,
    minConfidence = 0.7,
    cooldownMs = 1400,
  } = {}) {
    this.windowSize = windowSize;
    this.minVotes = minVotes;
    this.minConfidence = minConfidence;
    this.cooldownMs = cooldownMs;
    this.history = [];
    this.lastCommittedKey = null;
    this.lastCommittedAt = 0;
  }

  push(prediction, nowMs = Date.now()) {
    if (!prediction || !prediction.accepted || !prediction.category || !prediction.label) {
      this.history.push(null);
      if (this.history.length > this.windowSize) this.history.shift();
      return {
        committed: false,
        category: null,
        label: null,
        voteCount: 0,
        requiredVotes: this.minVotes,
        reason: prediction?.reason || "uncertain",
      };
    }

    const rConf = Number(prediction.router_confidence ?? 0);
    const eConf = Number(prediction.expert_confidence ?? 1);
    if (rConf < this.minConfidence || eConf < this.minConfidence) {
      this.history.push(null);
      if (this.history.length > this.windowSize) this.history.shift();
      return {
        committed: false,
        category: prediction.category,
        label: prediction.label,
        voteCount: 0,
        requiredVotes: this.minVotes,
        reason: "below_live_confidence",
      };
    }

    const key = `${prediction.category}::${prediction.label}`;
    this.history.push(key);
    if (this.history.length > this.windowSize) {
      this.history.shift();
    }

    const counts = new Map();
    for (const item of this.history) {
      if (!item) continue;
      counts.set(item, (counts.get(item) ?? 0) + 1);
    }

    let bestKey = null;
    let bestVotes = 0;
    for (const [k, v] of counts.entries()) {
      if (v > bestVotes) {
        bestKey = k;
        bestVotes = v;
      }
    }

    if (!bestKey || bestVotes < this.minVotes) {
      return {
        committed: false,
        category: prediction.category,
        label: prediction.label,
        voteCount: bestVotes,
        requiredVotes: this.minVotes,
        reason: "stabilizing",
      };
    }

    if (
      this.lastCommittedKey === bestKey &&
      nowMs - this.lastCommittedAt < this.cooldownMs
    ) {
      return {
        committed: false,
        category: prediction.category,
        label: prediction.label,
        voteCount: bestVotes,
        requiredVotes: this.minVotes,
        reason: "cooldown",
      };
    }

    const [cat, lbl] = bestKey.split("::");
    this.lastCommittedKey = bestKey;
    this.lastCommittedAt = nowMs;
    this.history = [];
    return {
      committed: true,
      category: cat,
      label: lbl,
      voteCount: bestVotes,
      requiredVotes: this.minVotes,
      reason: null,
    };
  }

  reset() {
    this.history = [];
    this.lastCommittedKey = null;
    this.lastCommittedAt = 0;
  }
}
