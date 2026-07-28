"""Classification & prediction page — Train + Predict + Evaluate"""

from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QMessageBox, QProgressBar, QTextEdit, QGroupBox,
    QFileDialog, QWidget, QSplitter, QFrame,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QBrush
import numpy as np
from . import BasePage
from ..models.classifier import SeismicClassifier
from ..models.feature_extractor import FEATURE_NAMES
from ..theme import (PAGE_BG, CARD_BG, CARD_BORDER, ACCENT_BLUE,
                           ACCENT_GREEN, ACCENT_ORANGE, ACCENT_PURPLE,
                           TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED)


class TrainWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, classifier: SeismicClassifier, X, Y):
        super().__init__()
        self.classifier = classifier
        self.X = X
        self.Y = Y

    def run(self):
        try:
            result = self.classifier.train(self.X, self.Y, val_split=True,
                                           progress_callback=lambda m: self.progress.emit(m))
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class ClassifyWorker(QThread):
    progress = pyqtSignal(int, int)
    finished = pyqtSignal(np.ndarray, np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, classifier: SeismicClassifier, X):
        super().__init__()
        self.classifier = classifier
        self.X = X

    def run(self):
        try:
            pred = self.classifier.predict(self.X)
            proba = self.classifier.predict_proba(self.X)
            self.finished.emit(pred, proba)
        except Exception as e:
            self.error.emit(str(e))


class ClassifyPage(BasePage):

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._title = "Classify"
        self._model = None
        self._pred_results = (None, None)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 30, 40, 20)
        layout.setSpacing(14)

        title = QLabel("Classification & Prediction")
        title.setFont(QFont("SF Pro Display,Helvetica Neue", 22, QFont.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; margin-bottom: 4px;")
        layout.addWidget(title)

        splitter = QSplitter(Qt.Vertical)

        # ── Top: Train + Predict ──
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(12)

        # Train card
        train_card = QFrame()
        train_card.setStyleSheet(self._card_style())
        train_layout = QVBoxLayout(train_card)
        train_layout.setContentsMargins(20, 16, 20, 14)
        train_layout.setSpacing(10)

        train_hdr = QLabel("Model Training")
        train_hdr.setFont(QFont("Segoe UI,Helvetica Neue", 13, QFont.Bold))
        train_hdr.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")
        train_layout.addWidget(train_hdr)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self._btn_train = QPushButton("Train Model")
        self._btn_train.setFixedHeight(40)
        self._btn_train.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_train.setCursor(Qt.PointingHandCursor)
        self._btn_train.setStyleSheet(self._btn_style(ACCENT_GREEN))
        self._btn_train.clicked.connect(self._train_model)

        self._btn_save_model = QPushButton("Save Model")
        self._btn_save_model.setFixedHeight(40)
        self._btn_save_model.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_save_model.setCursor(Qt.PointingHandCursor)
        self._btn_save_model.setEnabled(False)
        self._btn_save_model.setStyleSheet(self._btn_style(ACCENT_BLUE))
        self._btn_save_model.clicked.connect(self._save_model)

        self._btn_load_model = QPushButton("Load Model")
        self._btn_load_model.setFixedHeight(40)
        self._btn_load_model.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_load_model.setCursor(Qt.PointingHandCursor)
        self._btn_load_model.setStyleSheet(self._btn_style(TEXT_SECONDARY))
        self._btn_load_model.clicked.connect(self._load_model)

        btn_row.addWidget(self._btn_train)
        btn_row.addWidget(self._btn_save_model)
        btn_row.addWidget(self._btn_load_model)
        btn_row.addStretch()
        train_layout.addLayout(btn_row)

        self._train_progress = QProgressBar()
        self._train_progress.setVisible(False)
        self._train_progress.setFixedHeight(5)
        self._train_progress.setStyleSheet(f"""
            QProgressBar {{ border: none; border-radius: 2px; background: {PAGE_BG}; }}
            QProgressBar::chunk {{ background: {ACCENT_GREEN}; border-radius: 2px; }}
        """)
        train_layout.addWidget(self._train_progress)

        self._train_log = QTextEdit()
        self._train_log.setReadOnly(True)
        self._train_log.setMaximumHeight(160)
        self._train_log.setFont(QFont("SF Mono,Menlo,monospace", 11))
        self._train_log.setStyleSheet(f"""
            QTextEdit {{ background: {PAGE_BG}; border: 1px solid {CARD_BORDER};
                         border-radius: 8px; padding: 10px; color: {TEXT_PRIMARY}; }}
        """)
        train_layout.addWidget(self._train_log)
        top_layout.addWidget(train_card)

        # Predict card
        pred_card = QFrame()
        pred_card.setStyleSheet(self._card_style())
        pred_layout = QVBoxLayout(pred_card)
        pred_layout.setContentsMargins(20, 16, 20, 14)
        pred_layout.setSpacing(10)

        pred_hdr = QLabel("Batch Prediction")
        pred_hdr.setFont(QFont("Segoe UI,Helvetica Neue", 13, QFont.Bold))
        pred_hdr.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")
        pred_layout.addWidget(pred_hdr)

        pred_btn_row = QHBoxLayout()
        pred_btn_row.setSpacing(12)
        self._btn_predict = QPushButton("Predict All")
        self._btn_predict.setFixedHeight(40)
        self._btn_predict.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_predict.setCursor(Qt.PointingHandCursor)
        self._btn_predict.setEnabled(False)
        self._btn_predict.setStyleSheet(self._btn_style(ACCENT_ORANGE))
        self._btn_predict.clicked.connect(self._predict_all)

        self._btn_export = QPushButton("Export CSV")
        self._btn_export.setFixedHeight(40)
        self._btn_export.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_export.setCursor(Qt.PointingHandCursor)
        self._btn_export.setEnabled(False)
        self._btn_export.setStyleSheet(self._btn_style(TEXT_SECONDARY))
        self._btn_export.clicked.connect(self._export_results)

        pred_btn_row.addWidget(self._btn_predict)
        pred_btn_row.addWidget(self._btn_export)
        pred_btn_row.addStretch()
        pred_layout.addLayout(pred_btn_row)

        self._predict_progress = QProgressBar()
        self._predict_progress.setVisible(False)
        self._predict_progress.setFixedHeight(5)
        self._predict_progress.setStyleSheet(f"""
            QProgressBar {{ border: none; border-radius: 2px; background: {PAGE_BG}; }}
            QProgressBar::chunk {{ background: {ACCENT_ORANGE}; border-radius: 2px; }}
        """)
        pred_layout.addWidget(self._predict_progress)
        top_layout.addWidget(pred_card)

        splitter.addWidget(top)

        # ── Bottom: Results table ──
        bottom = QFrame()
        bottom.setStyleSheet(self._card_style())
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(20, 16, 20, 14)
        bottom_layout.setSpacing(10)

        tbl_hdr = QLabel("Prediction Results")
        tbl_hdr.setFont(QFont("Segoe UI,Helvetica Neue", 13, QFont.Bold))
        tbl_hdr.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")
        bottom_layout.addWidget(tbl_hdr)

        self._result_table = QTableWidget()
        self._result_table.setColumnCount(4)
        self._result_table.setHorizontalHeaderLabels(["Sample", "Predicted", "Probability", "Confidence"])
        self._result_table.horizontalHeader().setStretchLastSection(True)
        self._result_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._result_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._result_table.setAlternatingRowColors(True)
        self._result_table.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._result_table.setStyleSheet(f"""
            QTableWidget {{ font-size: 12px; border: 1px solid {CARD_BORDER};
                            border-radius: 8px; gridline-color: {PAGE_BG}; }}
            QHeaderView::section {{ background: {PAGE_BG}; padding: 8px;
                                   font-weight: bold; border: none; border-bottom: 1px solid {CARD_BORDER}; }}
        """)
        bottom_layout.addWidget(self._result_table, 1)

        nav = QHBoxLayout()
        nav.addStretch()
        self._btn_correct = QPushButton("Correct Labels →")
        self._btn_correct.setFixedHeight(40)
        self._btn_correct.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_correct.setCursor(Qt.PointingHandCursor)
        self._btn_correct.setEnabled(False)
        self._btn_correct.setStyleSheet(self._btn_style(ACCENT_PURPLE))
        self._btn_correct.clicked.connect(lambda: self.mw.navigate_to("correct"))
        nav.addWidget(self._btn_correct)
        bottom_layout.addLayout(nav)

        splitter.addWidget(bottom)
        splitter.setSizes([380, 420])
        layout.addWidget(splitter, 1)

    @staticmethod
    def _card_style() -> str:
        return f"""
            QFrame {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER};
                      border-radius: 12px; }}
        """

    @staticmethod
    def _btn_style(color: str) -> str:
        return f"""
            QPushButton {{ background: {color}; color: white; border: none;
                           border-radius: 8px; padding: 0 22px; font-weight: 500; }}
            QPushButton:hover {{ opacity: 0.9; }}
            QPushButton:disabled {{ background: #ccc; }}
        """

    def on_enter(self):
        pm = self.mw.project_manager
        if pm and pm.has_data:
            n = pm.n_samples
            self._train_log.setText(
                f"Project: {pm.config.project_name}\n"
                f"Samples: {n}  ·  Features: {pm.feature_matrix.shape[1]}\n"
                "Click Train to start"
            )
            if self._model and self._model.is_trained:
                self._btn_predict.setEnabled(True)

    def _train_model(self):
        pm = self.mw.project_manager
        if not pm or not pm.has_data:
            QMessageBox.warning(self, "Hint", "Load data first")
            return

        labels = pm.labels
        if len(np.unique(labels)) <= 1:
            reply = QMessageBox.warning(
                self, "No Labels",
                "All labels are the same — data is unlabeled.\n\n"
                "Training will produce meaningless results.\n\n"
                "Please label at least some data in the Correct page first.\n\n"
                "Train anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        self._model = SeismicClassifier(pm.config.rf)
        self._btn_train.setEnabled(False)
        self._train_progress.setVisible(True)
        self._train_progress.setRange(0, 0)

        self._train_worker = TrainWorker(self._model, pm.feature_matrix, labels)
        self._train_worker.progress.connect(lambda m: self._train_log.append(m))
        self._train_worker.finished.connect(self._on_train_finished)
        self._train_worker.error.connect(self._on_train_error)
        self._train_worker.start()

    def _on_train_finished(self, eval_result):
        self._train_progress.setVisible(False)
        self._btn_train.setEnabled(True)

        if eval_result:
            self._train_log.append(
                f"\nTraining done.  Accuracy: {eval_result['accuracy']:.2%}\n"
                f"Confusion matrix: {eval_result['confusion_matrix']}"
            )
        else:
            self._train_log.append("\nTraining done (no validation set)")
        self._btn_predict.setEnabled(True)
        self._btn_save_model.setEnabled(True)
        self._predict_all()

    def _on_train_error(self, err_msg):
        self._train_progress.setVisible(False)
        self._btn_train.setEnabled(True)
        QMessageBox.critical(self, "Training Failed", err_msg)

    def _predict_all(self):
        if not self._model or not self._model.is_trained:
            QMessageBox.warning(self, "Hint", "Train or load a model first")
            return
        pm = self.mw.project_manager
        X = pm.feature_matrix
        self._btn_predict.setEnabled(False)
        self._predict_progress.setVisible(True)
        self._predict_progress.setRange(0, 0)

        self._classify_worker = ClassifyWorker(self._model, X)
        self._classify_worker.finished.connect(self._on_predict_finished)
        self._classify_worker.error.connect(self._on_predict_error)
        self._classify_worker.start()

    def _on_predict_finished(self, pred, proba):
        self._predict_progress.setVisible(False)
        self._btn_predict.setEnabled(True)
        self._pred_results = (pred, proba)
        self._btn_export.setEnabled(True)
        self._btn_correct.setEnabled(True)

        n = len(pred)
        self._result_table.setRowCount(n)
        pm = self.mw.project_manager
        class_names = pm.config.class_names.names if pm and pm.config else ["Good", "Bad"]
        n_classes = proba.shape[1]

        self._result_table.setColumnCount(2 + n_classes + 1)
        headers = ["Sample", "Predicted"]
        headers += [f"{class_names[c] if c < len(class_names) else f'Class {c}'} Prob" for c in range(n_classes)]
        headers += ["Confidence"]
        self._result_table.setHorizontalHeaderLabels(headers)

        for i in range(n):
            self._result_table.setItem(i, 0, QTableWidgetItem(str(i)))
            self._result_table.item(i, 0).setTextAlignment(Qt.AlignCenter)

            p = int(pred[i])
            label_text = class_names[p] if p < len(class_names) else str(p)
            item_label = QTableWidgetItem(label_text)
            item_label.setTextAlignment(Qt.AlignCenter)

            probs = proba[i]
            items_prob = []
            for c in range(n_classes):
                items_prob.append(QTableWidgetItem(f"{probs[c]:.2%}"))
                items_prob[-1].setTextAlignment(Qt.AlignCenter)

            confidence = np.max(probs)
            item_conf = QTableWidgetItem(f"{confidence:.2%}")
            item_conf.setTextAlignment(Qt.AlignCenter)

            if confidence < 0.6:
                for item in [item_label, item_conf] + items_prob:
                    item.setBackground(QBrush(QColor("#ffe0e0")))
            elif confidence < 0.8:
                for item in [item_label, item_conf] + items_prob:
                    item.setBackground(QBrush(QColor("#fff8e0")))

            self._result_table.setItem(i, 1, item_label)
            for c, item in enumerate(items_prob):
                self._result_table.setItem(i, 2 + c, item)
            self._result_table.setItem(i, 2 + n_classes, item_conf)

        unique, counts = np.unique(pred, return_counts=True)
        stats = ", ".join(
            f"{class_names[int(u)] if int(u) < len(class_names) else u}: {c}"
            for u, c in zip(unique, counts)
        )
        self._train_log.append(f"\nPrediction done — {n} shots\nDistribution: {stats}")

    def _on_predict_error(self, err_msg):
        self._predict_progress.setVisible(False)
        self._btn_predict.setEnabled(True)
        QMessageBox.critical(self, "Prediction Failed", err_msg)

    def _export_results(self):
        if self._pred_results is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export", "", "CSV (*.csv)")
        if not path:
            return

        pred, proba = self._pred_results
        pm = self.mw.project_manager
        class_names = pm.config.class_names.names if pm and pm.config else ["Good", "Bad"]

        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            n_classes = proba.shape[1]
            header = ["Sample", "Prediction"]
            header += [f"{class_names[c] if c < len(class_names) else f'Class{c}'} Prob"
                       for c in range(n_classes)]
            header += ["Confidence"]
            writer.writerow(header)
            for i in range(len(pred)):
                p = int(pred[i])
                label = class_names[p] if p < len(class_names) else str(p)
                probs = proba[i]
                row = [i, label]
                row += [f"{probs[c]:.4f}" if c < n_classes else "" for c in range(n_classes)]
                row += [f"{np.max(probs):.4f}"]
                writer.writerow(row)

        QMessageBox.information(self, "Success", f"Saved:\n{path}")

    def _save_model(self):
        if not self._model or not self._model.is_trained:
            return
        pm = self.mw.project_manager
        default_path = pm.model_path() if pm else "model.pkl"
        path, _ = QFileDialog.getSaveFileName(self, "Save Model", default_path, "Pickle (*.pkl)")
        if path:
            self._model.save(path)
            QMessageBox.information(self, "Success", f"Model saved:\n{path}")

    def _load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Model", "", "Pickle (*.pkl)")
        if path:
            try:
                self._model = SeismicClassifier()
                self._model.load(path)
                self._btn_predict.setEnabled(True)
                self._btn_save_model.setEnabled(True)
                self._train_log.setText(f"Model loaded: {path}")
            except Exception as e:
                QMessageBox.critical(self, "Failed", str(e))