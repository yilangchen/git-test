#!/usr/bin/env python3
"""
Generate synthetic seismic shot gather data for testing the GUI application.

Generates two classes of shot gathers (Good/Bad), saved in two formats:
  1. Raw shots raw_shots_demo.npy (loadable via Data → Raw shots)
  2. Feature matrix + labels (loadable via Data → Feature matrix + labels separately)
"""

import numpy as np
import os

# ============================================================
# Parameters
# ============================================================
N_SHOTS = 300          # Total shots
N_TIME = 3001          # Time samples
N_TRACES = 600         # Traces
SAMPLING_INTERVAL = 0.001  # Sampling interval (seconds)
SEED = 42

# Output directory
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

np.random.seed(SEED)

print("=" * 50)
print("Generating synthetic seismic shot data")
print("=" * 50)

# ============================================================
# 1. Generate basic wavelet (Ricker wavelet, dominant freq 25Hz)
# ============================================================
def ricker_wavelet(f, t, dt):
    """Ricker wavelet"""
    t = t - 1.0 / f  # Delay to center the wavelet
    p = (np.pi * f * t) ** 2
    return (1 - 2 * p) * np.exp(-p)

t = np.arange(0, N_TIME * SAMPLING_INTERVAL, SAMPLING_INTERVAL)
wavelet = ricker_wavelet(25, t, SAMPLING_INTERVAL)
wavelet = wavelet / np.max(np.abs(wavelet))  # Normalize

# ============================================================
# 2. Simulate reflectivity series (independent per trace)
# ============================================================
def generate_reflectivity(n_time, n_traces, sparsity=0.05):
    """Generate sparse reflectivity series"""
    ref = np.zeros((n_time, n_traces))
    n_events = int(n_time * sparsity)
    for i in range(n_traces):
        positions = np.random.choice(n_time, n_events, replace=False)
        ref[positions, i] = np.random.randn(n_events) * 0.5
    return ref

reflectivity = generate_reflectivity(N_TIME, N_TRACES)

# ============================================================
# 3. Synthesize seismic traces (wavelet convolution)
# ============================================================
def convolve_wavelet(reflectivity, wavelet):
    """Convolve each trace with wavelet"""
    n_time, n_traces = reflectivity.shape
    synthetic = np.zeros_like(reflectivity)
    half = len(wavelet) // 2
    for i in range(n_traces):
        conv = np.convolve(reflectivity[:, i], wavelet, mode='same')
        synthetic[:, i] = conv
    return synthetic

clean_data = convolve_wavelet(reflectivity, wavelet)

# Normalize each trace amplitude
for i in range(N_TRACES):
    clean_data[:, i] = clean_data[:, i] / np.max(np.abs(clean_data[:, i]) + 1e-8)

print(f"Base data shape: {clean_data.shape}")
print(f"Amplitude range: [{clean_data.min():.4f}, {clean_data.max():.4f}]")

# ============================================================
# 4. Generate two classes of shots (Good / Bad)
# ============================================================
n_per_class = N_SHOTS // 2
shots = np.zeros((N_SHOTS, N_TIME, N_TRACES))
labels = np.zeros(N_SHOTS, dtype=np.int32)

for cls in range(2):
    start = cls * n_per_class
    end = (cls + 1) * n_per_class if cls < 1 else N_SHOTS
    n = end - start

    for i in range(n):
        # Add random time shift and small random variation per shot
        delay = np.random.randint(-5, 6)
        shot = np.zeros_like(clean_data)
        if delay > 0:
            shot[delay:, :] = clean_data[:-delay, :]
        elif delay < 0:
            shot[:delay, :] = clean_data[-delay:, :]
        else:
            shot = clean_data.copy()

        # Random gain variation (per trace)
        for tr in range(N_TRACES):
            gain = 0.8 + np.random.rand() * 0.4
            shot[:, tr] *= gain

        if cls == 0:
            # ---- Good: light noise ----
            noise_std = 0.03 * np.std(shot)
            shot += np.random.randn(*shot.shape) * noise_std

        else:
            # ---- Bad: strong noise + many dead traces + abnormal amplitude traces ----
            noise_std = 0.18 * np.std(shot)
            shot += np.random.randn(*shot.shape) * noise_std

            # 10~25 missing traces
            n_missing = np.random.randint(10, 25)
            missing = np.random.choice(N_TRACES, n_missing, replace=False)
            shot[:, missing] = 0

            # 2~6 abnormal amplitude traces
            n_bad = np.random.randint(2, 6)
            bad = np.random.choice(N_TRACES, n_bad, replace=False)
            for bt in bad:
                shot[:, bt] += np.random.randn(N_TIME) * 5 * np.std(shot)

        shots[start + i] = shot
        labels[start + i] = cls

# Shuffle randomly
perm = np.random.permutation(N_SHOTS)
shots = shots[perm]
labels = labels[perm]

print(f"\nTotal shots: {N_SHOTS}")
print(f"Shot shape: {shots.shape}")
print(f"Time samples: {N_TIME}  Traces: {N_TRACES}")
print(f"Label distribution: Good={np.sum(labels==0)}, Bad={np.sum(labels==1)}")

# ============================================================
# 5. Save raw shots (for Data → Raw shots → auto feature extraction)
# ============================================================
raw_path = os.path.join(OUT_DIR, "raw_shots_demo.npy")
np.save(raw_path, shots)
print(f"\nSaved raw shots: {raw_path}")

# ============================================================
# 6. Extract features + save feature matrix (for Data → Feature + label load)
# ============================================================
print("\nExtracting features...")
from app.models.feature_extractor import FEATURE_NAMES, extract_features_from_shot
from app.config import DataConfig

cfg = DataConfig()
X_list = []
for i in range(N_SHOTS):
    if i % 100 == 0:
        print(f"  Progress: {i}/{N_SHOTS}")
    X_list.append(extract_features_from_shot(shots[i], cfg))
X = np.array(X_list)

feat_path = os.path.join(OUT_DIR, "features_demo.npy")
lbl_path = os.path.join(OUT_DIR, "labels_demo.npy")
np.save(feat_path, X)
np.save(lbl_path, labels)

print(f"Saved feature matrix: {feat_path}  shape={X.shape}")
print(f"Saved labels:         {lbl_path}  shape={labels.shape}")

# ============================================================
# 7. Classification statistics
# ============================================================
print(f"\n{'='*50}")
print(f"Feature dimensions: {X.shape[1]}")
print(f"Feature names: {FEATURE_NAMES}")
print(f"\nPer-class summary:")
for cls, name in enumerate(["Good (0)", "Bad (1)"]):
    mask = labels == cls
    print(f"  {name}: {mask.sum()} shots")
    if mask.sum() > 0:
        print(f"    Mean features: {np.mean(X[mask], axis=0).round(3)}")

print(f"\n{'='*50}")
print("Usage:")
print("  1. Raw shots mode: Data Management → Raw shots → choose raw_shots_demo.npy")
print("  2. Feature matrix mode: Data Mgmt → Feature+Label → select features_demo.npy + labels_demo.npy")
print(f"{'='*50}")
