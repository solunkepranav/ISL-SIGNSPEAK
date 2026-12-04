# ISL SignSpeak — Testing & Evaluation Results

## Test Suites (TDD Red-Green-Refactor)

- **Python (`pytest`):**
  - [ml/tests/test_router.py](../ml/tests/test_router.py) — positive, negative, and destructive resilience tests (`Router` `128`-dim schema).
  - [ml/tests/test_two_hand_upgrade.py](../ml/tests/test_two_hand_upgrade.py) — two-hand extraction, handedness & wrist-x fallback ordering, missing-hand zero-padding, presence indicators, NaN/Inf rejection, old `63`-dim artifact rejection, and macro metrics.
  - [ml/tests/test_experts_and_pipeline.py](../ml/tests/test_experts_and_pipeline.py) — landmark sequences, `.npz` round-trip, directory extraction, zero-leakage splitting, `ExpertSelector`, CUDA forward passes, and `SentenceBuilder`.
  - [backend/tests/unit/test_api.py](../backend/tests/unit/test_api.py) — FastAPI endpoints, `128`-dim / `raw_hands` requests, `override_category`, and `/ws/recognize` WebSocket flow.
- **Frontend (`vitest`):**
  - [frontend/src/tests/landmarks.test.js](../frontend/src/tests/landmarks.test.js) — two-hand `128`-dim serialization, handedness ordering, wrist-x fallback, missing-hand flags, and invalid input handling.
  - [frontend/src/tests/sentence.test.js](../frontend/src/tests/sentence.test.js) — `SentenceAccumulator` coalescing, spacing, and reset.

## Versioned Evaluation Comparison

| Stage & Report File | Feature Dim | Alphabet Test Acc | Alphabet Macro-F1 | Exp B Routing Acc | Exp B Overall Acc | Exp B Accepted Acc | Exp B Rejection Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1 Baseline** (`evaluation_report_v1_63d_baseline.json`) | 63 (1-hand) | 49.61% | 0.4629 | 94.74% | 40.26% | 77.83% | 48.27% |
| **v2 Existing Data** (`evaluation_report_v2_existing_data.json`) | 128 (2-hand) | 70.33% | 0.6576 | 92.47% | 65.11% | 79.22% | 17.80% |
| **v2 Isolated Alphabet** (`evaluation_report_v2_isolated_alphabet.json`) | 128 (2-hand) | **80.46%** | **0.7535** | **97.22%** | **79.47%** | **83.43%** | **4.74%** |

### Current `v2.0.0` Per-Model Test Results (`evaluation_report.json`)

| Model | Device | Test Acc | Macro Prec | Macro Recall | Macro F1 | Calibrated Threshold | Latency / Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `router_cuda_mlp` | `cuda` | 97.22% | 90.05% | 95.07% | 92.22% | 0.50 | 0.2693 MB |
| `expert_alphabet` | `cuda` | 80.46% | 72.80% | 80.46% | 75.35% | 0.75 | 0.1482 MB |
| `expert_numbers` | `cuda` | 91.07% | 92.14% | 90.50% | 90.82% | 0.45 | 0.1402 MB |
| `expert_words` | `cuda` | 94.03% | 87.42% | 86.67% | 86.75% | 0.45 | 1.5942 MB |
| `expert_phrases` | `cuda` | 98.11% | 98.44% | 98.21% | 98.21% | 0.45 | 1.5924 MB |

- **Comparative Latency & Quality (Section 12.3):**
  - Experiment A (`unified_61_baseline`): `80.62%` acc, `0.7850` macro-F1, `0.0014 ms/sample` (batched), `0.0%` rejection.
  - Experiment B (`learned_hard_gated_moe`): `79.47%` overall acc (`83.43%` accepted acc), `0.7920` macro-F1, `1.0291 ms/sample`, `4.74%` rejection.
  - Experiment C (`context_assisted_moe`): `81.91%` overall acc (`85.62%` accepted acc), `0.8285` macro-F1, `0.9173 ms/sample`, `4.34%` rejection.

### Known Limitations Observed
- In `expert_alphabet`, 17 of 26 letters achieve `>= 0.90` F1, while visually/chirally similar classes (`I`, `K`, `Q`, `S`, `Z`) show confusion against (`B`, `F`, `X`, `Y`) on the `RealSign62` unseen split.
- `RealSign62`, `y8vg69brn2`, `w7fgy7jvs8`, and `ISLRTC` do not publish per-sample `signer_id` labels (`signer_id` marked `unavailable` or recording-bucketed); true signer-independent IDs are available only for `ISL-Fingerspelling`.

## Manual Live Webcam Verification Checklist

Start backend (`.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`) and frontend (`cd frontend; npm.cmd run dev`), open `http://localhost:5173`, and verify:
1. Webcam permission prompt succeeds (and shows clear alert when denied).
2. Single-hand signs draw 1 skeleton (cyan `#38bdf8` left or emerald `#34d399` right) and send 128-dim features.
3. Two-hand signs (e.g. ISL `A`, `B`, `D`, `H`) draw both skeletons simultaneously.
4. Category routing switches cleanly across `ALPHABET`, `NUMBER`, `WORD`, and `PHRASE`.
5. Low-confidence or ambiguous poses display `Rejected: low_confidence` / `expert_low_confidence` without corrupting sentence output.
6. Manual Mode selector (`Alphabet`, `Number`, `Word`, `Phrase`) enforces `override_category`.
7. Recognized signs accumulate in Sentence Output (`Space`, `Clear`, `Speak`, and `Auto-speak` TTS).
8. Stopping backend shows `disconnected` badge and error banner cleanly without crashing the UI.
