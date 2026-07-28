"""Random Forest based seismic shot classifier"""

import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from typing import Optional, Tuple
from ..config import RFConfig


class SeismicClassifier:
    """Seismic shot quality classifier (wrapping RandomForest)"""

    def __init__(self, config: RFConfig = None):
        self.config = config or RFConfig()
        self._model: Optional[RandomForestClassifier] = None
        self._feature_importances: Optional[np.ndarray] = None
        self._classes: Optional[np.ndarray] = None
        self._n_features: Optional[int] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def is_trained(self) -> bool:
        return self._model is not None

    @property
    def feature_importances(self) -> Optional[np.ndarray]:
        return self._feature_importances

    @property
    def classes(self) -> Optional[np.ndarray]:
        return self._classes

    @property
    def n_features(self) -> Optional[int]:
        return self._n_features

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(self, X: np.ndarray, Y: np.ndarray,
              val_split: bool = True, progress_callback=None):
        """
        Train the Random Forest classifier

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
            Feature matrix
        Y : ndarray, shape (n_samples,)
            Labels
        val_split : bool, default True
            Whether to split train/validation set for evaluation
        progress_callback : callable(msg), optional
        """
        if progress_callback:
            progress_callback("Splitting train/test set...")

        if val_split and len(X) >= 10:
            X_train, X_test, Y_train, Y_test = train_test_split(
                X, Y,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=Y if len(np.unique(Y)) > 1 else None,
            )
        else:
            X_train, X_test, Y_train, Y_test = X, None, Y, None

        if progress_callback:
            progress_callback(f"Training Random Forest (n_estimators={self.config.n_estimators})...")

        self._model = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )
        self._model.fit(X_train, Y_train)
        self._classes = np.unique(Y)
        self._n_features = X.shape[1]
        self._feature_importances = self._model.feature_importances_

        # Validation evaluation
        eval_result = None
        if Y_test is not None:
            pred = self._model.predict(X_test)
            report = classification_report(Y_test, pred, output_dict=True)
            cm = confusion_matrix(Y_test, pred).tolist()
            accuracy = report.get("accuracy", 0.0)
            eval_result = {
                "accuracy": accuracy,
                "report": report,
                "confusion_matrix": cm,
            }
            if progress_callback:
                progress_callback(
                    f"Validation done — Accuracy: {accuracy:.2%}  "
                    f"Test samples: {len(Y_test)}"
                )

        return eval_result

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels"""
        if not self.is_trained:
            raise RuntimeError("Model not trained. Train first.")
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities"""
        if not self.is_trained:
            raise RuntimeError("Model not trained. Train first.")
        return self._model.predict_proba(X)

    # ------------------------------------------------------------------
    # Incremental training (keep old trees + add new ones)
    # ------------------------------------------------------------------
    def incremental_train(self, X_new: np.ndarray, Y_new: np.ndarray,
                          progress_callback=None):
        """
        Incremental training: add new decision trees on top of the existing model

        Parameters
        ----------
        X_new : ndarray, shape (n_new_samples, n_features)
        Y_new : ndarray, shape (n_new_samples,)
        """
        if not self.is_trained:
            return self.train(X_new, Y_new, val_split=False,
                              progress_callback=progress_callback)

        n_new = len(Y_new)
        if n_new < 1:
            if progress_callback:
                progress_callback("No corrected samples (0), skipping incremental training")
            return

        if progress_callback:
            progress_callback(f"Incremental training ({n_new} new samples)...")

        # Keep existing forest trees
        old_estimators = self._model.estimators_

        # Train extra trees on new data, scaling tree count by sample size
        n_extra_trees = min(self.config.n_estimators, max(5, n_new * 5))
        n_extra_trees = min(n_extra_trees, n_new * 10) if n_new < 10 else n_extra_trees
        extra_forest = RandomForestClassifier(
            n_estimators=n_extra_trees,
            max_depth=self.config.max_depth,
            random_state=None,
            n_jobs=self.config.n_jobs,
        )
        extra_forest.fit(X_new, Y_new)

        # Merge old and new trees
        self._model.estimators_ = old_estimators + extra_forest.estimators_
        self._model.n_estimators = len(self._model.estimators_)
        self._model.classes_ = np.union1d(self._model.classes_, np.unique(Y_new))
        self._n_features = X_new.shape[1]

        if progress_callback:
            progress_callback(
                f"Incremental training done — Total trees: {self._model.n_estimators}"
            )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def save(self, path: str):
        """Save model to .pkl file"""
        if not self.is_trained:
            raise RuntimeError("Model not trained. Cannot save.")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self._model,
                "config": self.config.to_dict(),
                "classes": self._classes,
                "n_features": self._n_features,
            }, f)

    def load(self, path: str):
        """Load model from .pkl file"""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._model = data["model"]
        self._classes = data["classes"]
        self._n_features = data["n_features"]
        # Optional: restore self.config from saved config
