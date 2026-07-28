"""I/O utility module"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple


def load_npy_data(path: str) -> np.ndarray:
    """Load a .npy file and return data"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")
    if path.suffix != ".npy":
        raise ValueError(f"Not a .npy file: {path} (extension: {path.suffix})")
    try:
        data = np.load(str(path))
        return data
    except Exception as e:
        raise ValueError(f"Cannot load .npy file ({e})")


def load_binary_data(path: str, dtype=np.float32, shape: tuple = None) -> np.ndarray:
    """Load raw binary seismic data file"""
    data = np.fromfile(path, dtype=dtype)
    if shape:
        data = data.reshape(shape)
    return data


def ensure_3d(data: np.ndarray,
              n_traces: int = 0) -> np.ndarray:
    """
    Ensure data is 3D (n_shots, n_time_samples, n_traces)
    n_traces=0 means auto-infer.
    """
    if data.ndim == 3:
        return data

    if data.ndim == 2:
        # Heuristic: shape[0] is usually time samples (larger), shape[1] is traces
        # If it is a flattened (n_shots*n_time, n_traces) version
        if n_traces > 0 and data.shape[1] == n_traces:
            # Absorb flattening along n_traces
            total = data.shape[0] * data.shape[1]
            n_time = total // n_traces
            return data.reshape(-1, n_time, n_traces)
        if n_traces > 0 and data.shape[0] == n_traces:
            return data.T[np.newaxis, ...]
        # Auto mode: assume (n_time, n_traces) → (1, n_time, n_traces)
        if n_traces == 0:
            return data[np.newaxis, ...]
        # Fallback: split as (n_shots*n_time, n_traces)
        total_samples = data.shape[0]
        if total_samples * data.shape[1] % n_traces != 0:
            raise ValueError(
                f"Cannot align to {n_traces} traces: 2D shape {data.shape}"
            )
        return data.reshape(-1, data.shape[1], n_traces).transpose(0, 2, 1)

    if data.ndim == 1:
        total = data.size
        if n_traces > 0 and total % n_traces == 0:
            data_2d = data.reshape(-1, n_traces)
            n_time = data_2d.shape[1]
            return data_2d.reshape(-1, n_time, n_traces)
        # No trace hint — suggest possible values
        import math
        factors = []
        for d in range(1, int(math.isqrt(total)) + 1):
            if total % d == 0:
                factors.append(d)
                if d != total // d:
                    factors.append(total // d)
        factors = sorted(set(factors))
        raise ValueError(
            f"Cannot determine trace count from 1D data ({total} elements).\n"
            f"Possible trace counts: {factors[:20]}{'...' if len(factors) > 20 else ''}\n"
            f"Set trace count in project config, or use 2D/3D data format."
        )

    raise ValueError(f"Cannot parse shape {data.shape} as shot data")


def load_feature_matrix(path: str) -> np.ndarray:
    """Load .npy feature matrix"""
    return load_npy_data(path)


def load_labels(path: str) -> np.ndarray:
    """Load .npy labels"""
    return load_npy_data(path)
