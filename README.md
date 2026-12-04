# ISL SignSpeak

AI-Based Indian Sign Language Recognition and Communication Assistance System using a Mixture of Experts (MoE) architecture with learned hard gating (`Router` + specialized `ALPHABET`, `NUMBER`, `WORD`, and `PHRASE` experts across 61 classes).

## Feature Schema (`v2.0` — Two-Hand Support)

- **126 coordinate features:** `[0:63]` Left hand + `[63:126]` Right hand (each 21 MediaPipe landmarks × `(x, y, z)`, independently wrist-centered and max-abs normalized into `[-1.0, 1.0]`).
- **2 presence indicators:** `[126]` `left_present`, `[127]` `right_present` ∈ `{0.0, 1.0}`.
- **Total input dimension:** **`128`** (shared identically across React frontend, FastAPI WebSocket backend, Router, and all 4 Experts).

## Project Structure

- `ml/` — two-hand landmark normalization (`ml/features/landmarks.py`), dataset validation & ingestion (`ml/data/`, `ml/preprocessing/`), `Router` (`ml/router/router.py`), 4 Experts & selector (`ml/experts/`), CUDA training (`ml/training/train_cuda.py`), calibration/metrics (`ml/evaluation/metrics.py`), and Pytest suite (`ml/tests/`).
- `backend/` — FastAPI inference & WebSocket service (`backend/app/main.py`) and unit tests (`backend/tests/`).
- `frontend/` — React + Vite + MediaPipe `HandLandmarker` (`numHands: 2`) UI (`frontend/src/`) and Vitest suite.
- `datasets/` — raw (`datasets/raw/ALPHABET/A..Z`), processed `.npz` datasets, and splits.
- `artifacts/` — versioned `v2.0.0` Router & Expert weights, JSON configs, and versioned evaluation reports.
- `docs/` — [architecture.md](docs/architecture.md), [dataset.md](docs/dataset.md), [methodology.md](docs/methodology.md), and [testing.md](docs/testing.md).

## Quick Commands

```powershell
# Run Python linting & unit tests
.\.venv\Scripts\python.exe -m ruff check ml backend
.\.venv\Scripts\python.exe -m pytest -v

# Run frontend tests & build
cd frontend
npm.cmd test
npm.cmd run build

# Train all models on CUDA
.\.venv\Scripts\python.exe -m ml.training.train_cuda --dataset datasets/processed/real_isl_landmarks_v2.npz

# Start backend + frontend for live webcam testing
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
cd frontend; npm.cmd run dev
```
