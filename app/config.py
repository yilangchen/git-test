"""Project default configuration and tunable parameters"""

import os
from dataclasses import dataclass, field, asdict
from typing import Optional, List

# ============================================================
# Default paths
# ============================================================
DEFAULT_PROJECT_DIR = os.path.expanduser("~/seismic_projects")


@dataclass
class RFConfig:
    """Random Forest parameters"""
    n_estimators: int = 300
    max_depth: int = 15
    random_state: int = 42
    test_size: float = 0.2
    n_jobs: int = -1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DataConfig:
    """Data parameters"""
    # Time samples per trace
    n_time_samples: int = 3001

    # Feature extraction noise/signal windows (ratio of total trace length)
    # noise_window range = [0, noise_window_ratio)
    # signal_window range = [signal_start_ratio, signal_end_ratio)
    noise_window_ratio: float = 0.10          # First 10% as noise window
    signal_start_ratio: float = 0.20          # From 20% as signal start
    signal_end_ratio: float = 0.70            # To 70% as signal end

    # Sampling interval (seconds), used for spectral calculation
    sampling_interval: float = 0.001

    # High-frequency threshold (Hz)
    high_freq_threshold: float = 30.0

    # Dead trace threshold (RMS < mean * this factor → dead trace)
    dead_trace_factor: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClassNames:
    """Class name mapping (customizable)"""
    names: List[str] = field(default_factory=lambda: ["Good", "Bad"])

    def to_dict(self) -> dict:
        return {"names": self.names}


@dataclass
class ProjectConfig:
    """Complete project configuration"""
    project_name: str = "Untitled Project"
    project_dir: str = ""
    rf: RFConfig = field(default_factory=RFConfig)
    data: DataConfig = field(default_factory=DataConfig)
    class_names: ClassNames = field(default_factory=ClassNames)

    def save_path(self) -> str:
        return os.path.join(self.project_dir, "project_config.json")

    def to_dict(self) -> dict:
        return {
            "project_name": self.project_name,
            "rf": self.rf.to_dict(),
            "data": self.data.to_dict(),
            "class_names": self.class_names.to_dict(),
        }


def config_from_dict(d: dict) -> ProjectConfig:
    """Restore ProjectConfig from a dictionary"""
    cfg = ProjectConfig()
    cfg.project_name = d.get("project_name", cfg.project_name)
    if "rf" in d:
        for k, v in d["rf"].items():
            if hasattr(cfg.rf, k):
                setattr(cfg.rf, k, v)
    if "data" in d:
        for k, v in d["data"].items():
            if hasattr(cfg.data, k):
                setattr(cfg.data, k, v)
    if "class_names" in d and "names" in d["class_names"]:
        cfg.class_names.names = d["class_names"]["names"]
    return cfg
