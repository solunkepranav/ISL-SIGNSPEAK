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
