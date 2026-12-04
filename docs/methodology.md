# ISL SignSpeak — Methodology

## Mixture of Experts (MoE) Design
- **Hard Gating:** For a `128`-dim input vector `x`, the `Router` predicts `g(x) ∈ {ALPHABET, NUMBER, WORD, PHRASE}` and outputs confidence `p_g`.
- **Two-Stage Confidence Thresholding:**
  1. If `p_g < τ_g`, the prediction is rejected immediately and **no expert runs**.
  2. Otherwise, `ExpertSelector` dispatches only to `E_{g(x)}` (or `override_category` in Experiment C) and enforces the selected expert's calibrated threshold.
- **Temporal vs. Static Experts:**
  - `ALPHABET` and `NUMBER` use `StaticMLPNet` (`input_dim = 128`).
  - `WORD` and `PHRASE` use bidirectional `TemporalLSTMNet` (`(T=24, 128)`), while the `Router` receives a presence-masked temporal summary `(128,)` so all components share one unified schema.

## Training Procedure
1. Validate raw datasets (extension check, minimum image resolution, SHA-256 deduplication, MediaPipe two-hand detection).
2. Split without leakage:
   - True signer-independent splits (`split_by_signer`) where genuine `signer_id`s exist (`ISL-Fingerspelling`).
   - Upstream pre-defined `Training`/`Validation`/`Testing` splits (`RealSign62`) or recording-level grouping (`y8vg`, `w7fg`, `ISLRTC`) where genuine `signer_id`s are not provided — never fabricating signer IDs.
3. Apply Gaussian jitter (`σ = 0.015`) and scale jitter (`[0.92, 1.08]`) **to the training split only**.
4. Train on CUDA (`NVIDIA GeForce RTX 3050 A Laptop GPU`, with automatic CPU fallback) using AdamW + CosineAnnealingLR and best-validation checkpointing.
5. Calibrate confidence thresholds on the validation split (`calibrate_confidence_threshold`), targeting `accepted_precision >= 0.85`.
6. Export the CUDA-trained MLP Router to `NumpyMLPAdapter` (`joblib`) for thread-safe, low-latency timeout inference inside `Router`.

## Python 3.15 + PyTorch CUDA Teardown Note
- In this local Windows environment (`Python 3.15.2` + `torch 2.14.1+cu130`), `python -m ml.training.train_cuda` completes all training, saves all model checkpoints, and writes `evaluation_report.json` cleanly, then occasionally exits with code `1` during C++ DLL teardown (`Py_FinalizeEx`) after both CUDA and `ThreadPoolExecutor` ran in the same process.
- Inference (`uvicorn backend.app.main:app` on the main thread) and `pytest` (`99` tests) run cleanly with exit code `0`. CI runs on `Python 3.12` (`.github/workflows/ci.yml`).
