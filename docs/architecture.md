# ISL SignSpeak — System Architecture

ISL SignSpeak uses a **Mixture of Experts (MoE) with learned hard gating** to recognize 61 Indian Sign Language (ISL) classes across four categories without running all experts on every frame.

## Inference Pipeline

```mermaid
flowchart LR
    A["Webcam Frame (React + MediaPipe numHands=2)"] --> B["Left & Right 21x3 Landmarks"]
    B --> C["Deterministic Ordering + Normalization (128-dim v2.0)"]
    C --> D["Router (ml/router/router.py)"]
    D -->|"confidence < tau_g"| E["Reject (Low Confidence)"]
    D -->|"confidence >= tau_g"| F["ExpertSelector (ml/experts/selector.py)"]
    F -->|ALPHABET| G["Alphabet Expert (MLP, 26)"]
    F -->|NUMBER| H["Number Expert (MLP, 10)"]
    F -->|WORD| I["Word Expert (Bi-LSTM, 15)"]
    F -->|PHRASE| J["Phrase Expert (Bi-LSTM, 10)"]
    G & H & I & J --> K["SentenceBuilder & Web Speech TTS"]
```

## Feature Representation Upgrade (`v1.0` → `v2.0`)

### Original 63-Feature Pipeline (`v1.0`, deprecated)
- Single-hand (`numHands: 1`), `21 × 3 = 63` wrist-centered max-abs normalized coordinates.
- Insufficient for two-handed ISL alphabet and word signs (`ALPHABET` test accuracy `49.61%`).

### Two-Hand 128-Feature Pipeline (`v2.0`, current)
- **Coordinate Dimension:** `126` (`2 × 21 × 3` — `[0:63]` Left hand, `[63:126]` Right hand).
- **Hand-Presence Indicators:** `2` (`[126]` `left_present`, `[127]` `right_present` ∈ `{0.0, 1.0}`).
- **Total Model Input Dimension:** **`128`**.
- **Deterministic Hand Ordering:**
  1. Uses MediaPipe `handedness` labels (`"Left"` → `[0:63]`, `"Right"` → `[63:126]`); same-label collisions resolve by highest confidence into the labeled slot and the second hand into the remaining open slot.
  2. Deterministic fallback when `handedness` is unavailable: 2 hands are sorted by wrist `x` ascending (tie-break wrist `y` ascending); 1 hand is placed in the Right slot `[63:126]`.
- **Missing-Hand Handling:** Unobserved hand coordinate slots are zero-padded (`0.0`) with presence flag `0.0`, distinguishing missing hands from detected hands whose normalized coordinates happen to be near zero (`presence = 1.0`).
- **Normalization Rationale:** Each detected hand is independently wrist-centered (`pts - pts[0]`) and divided by its own `max(abs(centered))` into `[-1.0, 1.0]`. Per-hand scale normalization preserves fine finger geometry for both hands even when one hand is closer to the camera or differently sized, while keeping single-hand and two-hand inputs in the exact same space.

## Model & Schema Compatibility
- All `v2.0` artifacts (`artifacts/{router,alphabet,numbers,words,phrases}/config.json`) store `model_version: "2.0.0"`, `feature_schema_version: "2.0"`, `coord_dim: 126`, `presence_dim: 2`, and `feature_dim`/`input_dim: 128`.
- `Router.load()` and `LoadedExpert.from_artifacts()` strictly reject legacy `63`-feature configs or mismatched model dimensions (`RouterConfigError`, `RouterArtifactError`, `ExpertError`).
