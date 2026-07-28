# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Seismic data quality evaluation using machine learning — a PyQt5 desktop GUI application that grades seismic shot gathers into three quality tiers (good / medium / bad) using a Random Forest classifier trained on 17 engineered features (RMS energy, spectral content, trace continuity, SNR, envelope stability, etc.).

## Architecture

### Application Structure (`app/`)

```
01-code/
├── main.py                      # Entry point
├── requirements.txt             # Dependencies
├── generate_demo_data.py        # Demo synthetic data generator
├── RF.py                        # Original research prototype (legacy)
├── Segd_read.py                 # Original SEG-D reader (legacy)
├── app/
│   ├── config.py                # All tunable parameters (RF, Data, ClassNames)
│   ├── main_window.py           # MainWindow + sidebar navigation
│   ├── models/
│   │   ├── classifier.py        # RandomForest wrapper (train/incremental/predict/save/load)
│   │   ├── feature_extractor.py # 17-dim feature extraction (adaptive to shot length)
│   │   └── project_manager.py   # Project lifecycle (create/open/save data/raw shots)
│   ├── pages/
│   │   ├── welcome_page.py      # Home — recent projects, quick actions
│   │   ├── project_page.py      # New project + parameter config
│   │   ├── data_page.py         # Data loading (.npy / SEG-D / feature matrix)
│   │   ├── browse_page.py       # Per-shot visualization with matplotlib
│   │   ├── classify_page.py     # Train / batch predict / results table / export CSV
│   │   └── correct_page.py      # Manual label correction + incremental retraining
│   └── utils/
│       ├── __init__.py          # I/O helpers (load_npy_data, ensure_3d)
│       └── segd_reader.py       # SEG-D format parser + batch reader
```

### Data Flow

1. **Project** → create or open an existing project (stores data + config + model)
2. **Data Loading** → 3 modes:
   - `.npy` raw shots → auto feature extraction
   - SEG-D files (single or folder) → auto feature extraction
   - Pre-extracted feature matrix + labels
3. **Data Browse** → per-shot visualization with forward/backward/step-jump navigation, colormap controls, close/open plot
4. **Classify** → train RF model → batch predict → view results (probabilities, confidence) → export CSV
5. **Correct** → inspect predictions, manually relabel → incremental retrain (adds new trees) or full retrain

### Key Design Decisions

- **Adaptive window ratios**: SNR noise/signal windows are specified as proportions of total trace length (e.g. noise = first 10%), not absolute sample counts — so 1000-sample and 3001-sample shots work identically.
- **Incremental training**: `incremental_train()` merges old estimators with new trees instead of retraining from scratch.
- **Project persistence**: each project is a directory with `project_config.json`, `features.npy`, `labels.npy`, `model.pkl`, and optionally `raw_shots.npy`.

## Dependencies

- PyQt5 (GUI)
- numpy (data arrays)
- scipy (Hilbert transform, stats)
- scikit-learn (RandomForestClassifier)
- matplotlib (visualization)

## Commands

```bash
# Create virtual environment & install
uv venv uv_env/.venv
uv pip install --python uv_env/.venv/bin/python -r requirements.txt

# Run the GUI
uv_env/.venv/bin/python main.py

# Generate demo data (300 shots, 3 classes)
uv_env/.venv/bin/python generate_demo_data.py
```

## Key Defaults

- Random Forest: 300 trees, max_depth=15, test_size=0.2
- Features: 17 dimensions per shot
- 3 classes: Good (0) / Medium (1) / Bad (2)
- SNR noise window: first 10% of trace
- SNR signal window: 20%–70% of trace
- SEG-D constants: VOL_HDR=4448B, TR_HDR=436B, TR_TOTAL=12440B, TR_DATA=12004B (=3001 float32 samples)

## UI Pages & Navigation

| Page Key | Sidebar Label | Purpose |
|---|---|---|
| welcome | 🏠 Home | Recent projects, new/open project |
| project | ⚙️ Project Config | Create project, tune RF/data params |
| data | 📂 Data Management | Load .npy / SEG-D / feature matrix |
| browse | 👁 Data Browse | Per-shot visualization, navigation |
| classify | 🔮 Classification | Train, predict, export |
| correct | ✏️ Correct Labels | Manual correction, retrain |
