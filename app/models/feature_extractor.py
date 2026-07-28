"""Feature extraction module (refactored from original RF.py)"""

import numpy as np
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew
from ..config import DataConfig


def extract_features_from_shot(shot_data: np.ndarray, cfg: DataConfig = None) -> np.ndarray:
    """
    Extract a 17-dimensional feature vector from a single shot gather

    Parameters
    ----------
    shot_data : ndarray, shape (n_time_samples, n_traces)
        Amplitude data for a single shot
    cfg : DataConfig, optional
        Data configuration; uses defaults if None

    Returns
    -------
    features : ndarray, shape (17,)
    """
    if cfg is None:
        cfg = DataConfig()

    n_time = shot_data.shape[0]   # Actual sample count — adaptive

    features = []
    # Transpose to (n_traces, n_time_samples) for per-trace processing
    data = shot_data.T

    # -------------------------------------------------
    # 1. RMS energy features
    # -------------------------------------------------
    rms_trace = np.sqrt(np.mean(data ** 2, axis=1))
    features.extend([
        np.mean(rms_trace),   # Mean RMS
        np.std(rms_trace),    # RMS std dev
        np.max(rms_trace),    # Max RMS
        np.min(rms_trace),    # Min RMS
    ])

    # -------------------------------------------------
    # 2. Dead trace ratio (low energy)
    # -------------------------------------------------
    dead_ratio = np.mean(rms_trace < np.mean(rms_trace) * cfg.dead_trace_factor)
    features.append(dead_ratio)

    # -------------------------------------------------
    # 3. Overall amplitude statistics
    # -------------------------------------------------
    features.extend([
        np.mean(shot_data),                        # Mean amplitude
        np.std(shot_data),                         # Amplitude std dev
        skew(shot_data.flatten()),                 # Skewness
        kurtosis(shot_data.flatten()),             # Kurtosis
    ])

    # -------------------------------------------------
    # 4. Spectral features
    # -------------------------------------------------
    fft_data = np.fft.rfft(shot_data, axis=0)
    amp_spec = np.abs(fft_data)
    avg_spec = np.mean(amp_spec, axis=1)
    freq = np.fft.rfftfreq(shot_data.shape[0], d=cfg.sampling_interval)

    dominant_freq = freq[np.argmax(avg_spec)]
    spectral_centroid = np.sum(freq * avg_spec) / (np.sum(avg_spec) + 1e-8)
    high_energy = np.sum(avg_spec[freq > cfg.high_freq_threshold])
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
        features.extend([0.0, 0.0])

    # -------------------------------------------------
    # 6. Envelope stability (Hilbert transform)
    # -------------------------------------------------
    analytic = hilbert(shot_data, axis=0)
    envelope = np.abs(analytic)
    features.extend([np.mean(envelope), np.std(envelope)])

    # -------------------------------------------------
    # 7. SNR estimation (windows scaled proportionally to actual trace length)
    # -------------------------------------------------
    noise_start = int(n_time * cfg.noise_window_ratio * 0)      # 0
    noise_end   = int(n_time * cfg.noise_window_ratio)           # First 10%
    signal_start = int(n_time * cfg.signal_start_ratio)           # 20%
    signal_end   = int(n_time * cfg.signal_end_ratio)             # 70%

    noise_window = shot_data[noise_start:noise_end, :]
    signal_window = shot_data[signal_start:signal_end, :]

    signal_energy = np.mean(signal_window ** 2)
    noise_energy = np.mean(noise_window ** 2)
    snr = 10 * np.log10(signal_energy / (noise_energy + 1e-8))
    features.append(snr)

    return np.array(features)


def extract_features_batch(shots: np.ndarray, cfg: DataConfig = None,
                           progress_callback=None) -> np.ndarray:
    """
    Batch feature extraction

    Parameters
    ----------
    shots : ndarray, shape (n_shots, n_time_samples, n_traces)
    cfg : DataConfig, optional
    progress_callback : callable(current, total), optional

    Returns
    -------
    X : ndarray, shape (n_shots, n_features)
    """
    n_shots = shots.shape[0]
    feat_list = []
    for i in range(n_shots):
        feat_list.append(extract_features_from_shot(shots[i], cfg))
        if progress_callback and i % 50 == 0:
            progress_callback(i + 1, n_shots)

    if progress_callback:
        progress_callback(n_shots, n_shots)

    return np.array(feat_list)


# Feature names (order matches extract_features_from_shot output)
FEATURE_NAMES = [
    "Mean RMS", "RMS Std Dev", "Max RMS", "Min RMS",
    "Dead Trace Ratio",
    "Mean Amplitude", "Amplitude Std Dev", "Skewness", "Kurtosis",
    "Dominant Freq", "Spectral Centroid", "High Freq Energy Ratio",
    "Mean Correlation", "Correlation Std Dev",
    "Mean Envelope", "Envelope Std Dev",
    "SNR",
]
