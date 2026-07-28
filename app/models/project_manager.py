"""Project manager — Create / Open / Save project state"""

import os
import json
import shutil
import numpy as np
from typing import Optional
from ..config import ProjectConfig, config_from_dict, DEFAULT_PROJECT_DIR


class ProjectManager:
    """
    Manages project directory structure, configuration, model, and feature data persistence.

    Each project directory structure:
    <project_dir>/
    ├── project_config.json      # project configuration
    ├── model.pkl                # trained model
    ├── features.npy             # extracted feature matrix (n_samples, n_features)
    ├── labels.npy               # labels
    ├── raw_shots.npy            # (optional) raw shot gathers (n_shots, n_time, n_traces)
    └── Data/                    # sorted raw shot gathers
        ├── <class_1>/           # e.g. "Good" — place .segd/.npy shot files here
        └── <class_2>/           # e.g. "Bad"
    """

    def __init__(self):
        self.config: Optional[ProjectConfig] = None
        self._feature_matrix: Optional[np.ndarray] = None
        self._labels: Optional[np.ndarray] = None
        self._raw_shots: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def project_dir(self) -> str:
        return self.config.project_dir if self.config else ""

    @property
    def has_data(self) -> bool:
        return self._feature_matrix is not None and self._labels is not None

    @property
    def n_samples(self) -> int:
        return len(self._labels) if self._labels is not None else 0

    @property
    def has_raw_shots(self) -> bool:
        return self._raw_shots is not None

    @property
    def n_shots(self) -> int:
        if self._raw_shots is not None:
            return self._raw_shots.shape[0]
        return self.n_samples

    @property
    def feature_matrix(self) -> Optional[np.ndarray]:
        return self._feature_matrix

    @property
    def labels(self) -> Optional[np.ndarray]:
        return self._labels

    @property
    def raw_shots(self) -> Optional[np.ndarray]:
        return self._raw_shots

    # ------------------------------------------------------------------
    # New project
    # ------------------------------------------------------------------
    def create_project(self, name: str, parent_dir: str = None,
                       config: ProjectConfig = None) -> str:
        parent_dir = parent_dir or DEFAULT_PROJECT_DIR
        project_dir = os.path.join(parent_dir, name)

        if os.path.exists(project_dir):
            raise FileExistsError(f"Project directory already exists: {project_dir}")

        os.makedirs(project_dir, exist_ok=True)

        # Create Data subdirectory for manual shot placement
        class_names = config.class_names.names if config else ["Good", "Bad"]
        for cname in class_names:
            os.makedirs(os.path.join(project_dir, "Data", cname), exist_ok=True)

        self.config = config or ProjectConfig()
        self.config.project_name = name
        self.config.project_dir = project_dir

        self._save_config()
        return project_dir

    # ------------------------------------------------------------------
    # Open project
    # ------------------------------------------------------------------
    def open_project(self, project_dir: str) -> ProjectConfig:
        config_path = os.path.join(project_dir, "project_config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Project config not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            d = json.load(f)

        self.config = config_from_dict(d)
        self.config.project_dir = project_dir

        # Load features and labels
        feat_path = self._features_path()
        lbl_path = self._labels_path()
        if os.path.exists(feat_path) and os.path.exists(lbl_path):
            self._feature_matrix = np.load(feat_path)
            self._labels = np.load(lbl_path)

        # Load raw shots
        raw_path = os.path.join(project_dir, "raw_shots.npy")
        if os.path.exists(raw_path):
            try:
                self._raw_shots = np.load(raw_path)
            except Exception:
                self._raw_shots = None

        return self.config

    # ------------------------------------------------------------------
    # Save / Load data
    # ------------------------------------------------------------------
    def save_data(self, features: np.ndarray, labels: np.ndarray):
        self._feature_matrix = features
        self._labels = labels
        np.save(self._features_path(), features)
        np.save(self._labels_path(), labels)

    def add_data(self, new_features: np.ndarray, new_labels: np.ndarray):
        if not self.has_data:
            self.save_data(new_features, new_labels)
            return
        combined_features = np.vstack([self._feature_matrix, new_features])
        combined_labels = np.concatenate([self._labels, new_labels])
        self.save_data(combined_features, combined_labels)

    def save_raw_shots(self, shots: np.ndarray, filename: str = "raw_shots.npy"):
        self._raw_shots = shots
        path = os.path.join(self.project_dir, filename)
        np.save(path, shots)

    def scan_data_folders(self) -> dict:
        """Scan .npy and .segd files under Data/<class_name>/, return {label_idx: [file_paths]}"""
        import glob as _glob

        if not self.config:
            return {}
        class_names = self.config.class_names.names
        data_dir = os.path.join(self.project_dir, "Data")
        result = {}
        for idx, cname in enumerate(class_names):
            folder = os.path.join(data_dir, cname)
            if not os.path.isdir(folder):
                continue
            npy_files = sorted(
                f for f in _glob.glob(os.path.join(folder, "*.npy"))
                if "features" not in os.path.basename(f) and "labels" not in os.path.basename(f)
            )
            segd_files = list(set(
                _glob.glob(os.path.join(folder, "*.segd"))
                + _glob.glob(os.path.join(folder, "*.SEGD"))
            ))
            segd_files.sort()
            all_files = npy_files + segd_files
            if all_files:
                result[idx] = all_files
        return result

    # ------------------------------------------------------------------
    # Config persistence
    # ------------------------------------------------------------------
    def update_config(self, project_name=None, rf=None, data=None, class_names=None):
        if self.config is None:
            return
        if project_name is not None:
            self.config.project_name = project_name
        if rf is not None:
            self.config.rf = rf
        if data is not None:
            self.config.data = data
        if class_names is not None:
            self.config.class_names = class_names
        self._save_config()

    def _save_config(self):
        if not self.config or not self.config.project_dir:
            return
        path = self.config.save_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.config.to_dict(), f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Internal paths
    # ------------------------------------------------------------------
    def _features_path(self) -> str:
        return os.path.join(self.project_dir, "features.npy")

    def _labels_path(self) -> str:
        return os.path.join(self.project_dir, "labels.npy")

    def model_path(self) -> str:
        return os.path.join(self.project_dir, "model.pkl")
