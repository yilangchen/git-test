import numpy as np
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path

# =========================================================
# Data loading
# =========================================================
npy_file_path = Path("./data1_local.npy")
if npy_file_path.exists():
    try:
        loaded_seismic_data = np.load(npy_file_path)
        print(f"Raw data shape: {loaded_seismic_data.shape}")
    except Exception as e:
        print(f"Processing failed: {e}")

# =========================================================
seismic_data = loaded_seismic_data.reshape(-1, 1000, 70)
n_shots = seismic_data.shape[0]
print(f"Number of shots: {n_shots}")
print(f"Shot data shape: {seismic_data.shape}")
# =========================================================
# Three-class split
# Class 0: Original data (good) + light noise
# Class 1: Light noise + few missing traces (medium)
# Class 2: Strong noise + many missing traces (bad)
# =========================================================
# Shuffle order
indices = np.random.permutation(n_shots)
# Split into thirds
split1 = n_shots // 3
split2 = 2 * n_shots // 3
idx_good = indices[:split1]
idx_medium = indices[split1:split2]
idx_bad = indices[split2:]
# Copy data
data_aug = seismic_data.copy()
# Labels
labels = np.zeros(n_shots, dtype=np.int32)
# =========================================================
# Class 0: No processing + light noise
# =========================================================
# Randomly select half of the good shots to add light noise
half_good_idx = np.random.choice(
    idx_good,
    size=len(idx_good)//2,
    replace=False
)
for idx in idx_good:
    shot = data_aug[idx]
    # Add light Gaussian noise
    noise_level = 0.05 * np.std(shot)
    noise = np.random.normal(0, noise_level, shot.shape)
    shot = shot + noise
    data_aug[idx] = shot
labels[idx_good] = 0
# =========================================================
# Class 1: Light noise + few missing traces
# =========================================================
for idx in idx_medium:
    shot = data_aug[idx]
    # Add light Gaussian noise
    noise_level = 0.1 * np.std(shot)
    noise = np.random.normal(0, noise_level, shot.shape)
    shot = shot + noise
    # Randomly remove a few traces
    n_missing = np.random.randint(3, 8)
    missing_traces = np.random.choice(
        shot.shape[1], n_missing, replace=False
    )
    shot[:, missing_traces] = 0
    data_aug[idx] = shot
labels[idx_medium] = 1
# =========================================================
# Class 2: Strong noise + more missing traces + random bad traces
# =========================================================
for idx in idx_bad:
    shot = data_aug[idx]
    # Add strong noise
    noise_level = 0.15 * np.std(shot)
    noise = np.random.normal(0, noise_level, shot.shape)
    shot = shot + noise
    # Remove more traces
    n_missing = np.random.randint(10, 25)
    missing_traces = np.random.choice(
        shot.shape[1], n_missing, replace=False
    )
    shot[:, missing_traces] = 0
    # Add random bad traces
    n_bad = np.random.randint(2, 6)
    bad_traces = np.random.choice(
        shot.shape[1], n_bad, replace=False
    )
    for bt in bad_traces:
        # Random abnormal amplitude
        shot[:, bt] += (
            np.random.randn(shot.shape[0]) * 5 * np.std(shot)
        )
    data_aug[idx] = shot
labels[idx_bad] = 2

# =========================================================
# Output check
# =========================================================
print("\nClass statistics:")
print("Class 0 (Good) :", np.sum(labels == 0))
print("Class 1 (Medium) :", np.sum(labels == 1))
print("Class 2 (Bad) :", np.sum(labels == 2))
print("\nAugmented data shape:", data_aug.shape)
print("Labels shape:", labels.shape)

# =========================================================
# Save
# =========================================================

np.save("seismic_data_3class.npy", data_aug)
np.save("seismic_labels_3class.npy", labels)

print("\nData and labels saved")

import numpy as np
import matplotlib.pyplot as plt
plt.rcdefaults()
# =========================================================
# Load data
# =========================================================
data = np.load("seismic_data_3class.npy")
labels = np.load("seismic_labels_3class.npy")

print("Data shape:", data.shape)
print("Labels shape:", labels.shape)

# =========================================================
# Randomly pick one shot per class
# =========================================================
idx_good = np.where(labels == 0)[0][0]
idx_medium = np.where(labels == 1)[0][0]
idx_bad = np.where(labels == 2)[0][0]

shot_good = data[idx_good]
shot_medium = data[idx_medium]
shot_bad = data[idx_bad]

# =========================================================
# Plotting
# shot shape = [1000, 70]
# X-axis = trace number
# Y-axis = time samples
# =========================================================

fig, axes = plt.subplots(1, 3, figsize=(8, 4))

titles = [
    "Class 0 : Good Shot",
    "Class 1 : Medium Shot",
    "Class 2 : Bad Shot"
]

shots = [shot_good, shot_medium, shot_bad]

for ax, shot, title in zip(axes, shots, titles):

    vmax = np.percentile(np.abs(shot), 99)

    im = ax.imshow(
        shot,
        aspect='auto',
        cmap='seismic',
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Trace Number")
    ax.set_ylabel("Time Sample")

plt.tight_layout()
plt.show()


# =========================================================
# Feature extraction function (modified for single shot processing)
# Input: shot_data -> [1000, 70] (time samples, traces)
# Output: feature_vector -> 1D feature vector
# =========================================================

def extract_features_from_shot(shot_data):
    """
    Extract features from a single shot gather
    shot_data: (1000, 70) - time samples x traces
    """
    features = []
    # Transpose to (70, 1000) for per-trace processing
    data = shot_data.T  # (70, 1000)
    # -------------------------------------------------
    # 1. RMS energy features
    # -------------------------------------------------
    rms_trace = np.sqrt(np.mean(data ** 2, axis=1))
    features.extend([
        np.mean(rms_trace),  # Mean RMS
        np.std(rms_trace),   # RMS std dev
        np.max(rms_trace),   # Max RMS
        np.min(rms_trace)    # Min RMS
    ])
    # -------------------------------------------------
    # 2. Dead trace ratio (low energy)
    # -------------------------------------------------
    dead_ratio = np.mean(rms_trace < np.mean(rms_trace) * 0.1)
    features.append(dead_ratio)

    # -------------------------------------------------
    # 3. Overall amplitude statistics
    # -------------------------------------------------
    features.extend([
        np.mean(shot_data),              # Mean amplitude
        np.std(shot_data),               # Amplitude std dev
        skew(shot_data.flatten()),       # Skewness
        kurtosis(shot_data.flatten())    # Kurtosis
    ])
    # -------------------------------------------------
    # 4. Spectral features
    # -------------------------------------------------
    fft_data = np.fft.rfft(shot_data, axis=0)  # FFT per trace
    amp_spec = np.abs(fft_data)
    avg_spec = np.mean(amp_spec, axis=1)       # Average spectrum across all traces
    freq = np.fft.rfftfreq(shot_data.shape[0], d=0.001)  # Assume 1ms sampling interval
    # Dominant frequency
    dominant_freq = freq[np.argmax(avg_spec)]
    # Spectral centroid
    spectral_centroid = np.sum(freq * avg_spec) / (np.sum(avg_spec) + 1e-8)
    # High frequency energy ratio (>30Hz)
    high_energy = np.sum(avg_spec[freq > 30])
    total_energy = np.sum(avg_spec)
    high_ratio = high_energy / (total_energy + 1e-8)

    features.extend([dominant_freq, spectral_centroid, high_ratio])
    # -------------------------------------------------
    # 5. Trace continuity (adjacent trace correlation)
    # -------------------------------------------------
    corrs = []
    for i in range(data.shape[0] - 1):
        c = np.corrcoef(data[i], data[i + 1])[0, 1]
        if not np.isnan(c):
            corrs.append(c)

    if len(corrs) > 0:
        features.extend([np.mean(corrs), np.std(corrs)])
    else:
        features.extend([0, 0])
    # -------------------------------------------------
    # 6. Envelope stability (Hilbert transform)
    # -------------------------------------------------
    analytic = hilbert(shot_data, axis=0)
    envelope = np.abs(analytic)
    features.extend([np.mean(envelope), np.std(envelope)])
    # -------------------------------------------------
    # 7. SNR estimation (using early noise window)
    # -------------------------------------------------
    # Assume first 100 samples are noise, 200-700 are signal window
    noise_window = shot_data[:100, :]     # First 100 time points
    signal_window = shot_data[200:700, :] # 200-700 time points

    signal_energy = np.mean(signal_window ** 2)
    noise_energy = np.mean(noise_window ** 2)
    snr = 10 * np.log10(signal_energy / (noise_energy + 1e-8))
    features.append(snr)
    return np.array(features)


# =========================================================
# Batch extract features for all shots
# =========================================================
print("Extracting shot features...")
X = []
for i in range(len(data_aug)):
    if i % 500 == 0:
        print(f"Progress: {i}/{len(data_aug)}")
    shot_features = extract_features_from_shot(data_aug[i])
    X.append(shot_features)

X = np.array(X)
print(f"Feature matrix shape: {X.shape}")  # Should be (2500, n_features)

# =========================================================
# Label generation (shot quality assessment)
# =========================================================
# 1 -> Good shot
# 2 -> Acceptable shot
# 3 -> Poor shot

Y = labels
print(f"Label distribution: {np.bincount(Y)}")

# =========================================================
# Split train/test
# =========================================================
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42,
    stratify=Y  # Maintain class proportions
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# =========================================================
# Train Random Forest classifier
# =========================================================
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest...")
model.fit(X_train, Y_train)

# =========================================================
# Prediction and evaluation
# =========================================================
pred = model.predict(X_test)

print("\nClassification report:")
print(classification_report(Y_test, pred))

print("\nConfusion matrix:")
print(confusion_matrix(Y_test, pred))

# =========================================================
# Feature importance analysis
# =========================================================
importance = model.feature_importances_
sorted_idx = np.argsort(importance)[::-1]

print("\nTop 20 features:")
feature_names = [
    'Mean RMS', 'RMS Std Dev', 'Max RMS', 'Min RMS', 'Dead Trace Ratio',
    'Mean Amplitude', 'Amplitude Std Dev', 'Skewness', 'Kurtosis',
    'Dominant Freq', 'Spectral Centroid', 'High Freq Energy Ratio',
    'Mean Correlation', 'Correlation Std Dev',
    'Mean Envelope', 'Envelope Std Dev', 'SNR'
]

for i in range(min(20, len(importance))):
    idx = sorted_idx[i]
    if idx < len(feature_names):
        print(f"{feature_names[idx]}: {importance[idx]:.4f}")
    else:
        print(f"Feature {idx}: {importance[idx]:.4f}")


# =========================================================
# Random shot test
# =========================================================

rand_idx = np.random.randint(0, len(data_aug))

test_shot = data_aug[rand_idx]
true_label = labels[rand_idx]

# Extract features
test_feature = extract_features_from_shot(test_shot)

# RandomForest input must be 2D
test_feature = test_feature.reshape(1, -1)

# Predict
pred_label = model.predict(test_feature)[0]

# Probability
pred_prob = model.predict_proba(test_feature)[0]

print("\n==============================")
print(f"Random shot index: {rand_idx}")
print(f"True label: {true_label}")
print(f"Predicted label: {pred_label}")

print("\nClass probabilities:")
print(f"Good prob   : {pred_prob[0]:.4f}")
print(f"Medium prob : {pred_prob[1]:.4f}")
print(f"Bad prob    : {pred_prob[2]:.4f}")

# Check prediction
if pred_label == true_label:
    print("\nPrediction correct")
else:
    print("\nPrediction incorrect")
