"""Label correction page — Manual correction + incremental retraining"""

from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QMessageBox, QProgressBar, QTextEdit, QGroupBox,
    QComboBox, QSpinBox, QWidget, QSplitter, QFrame,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QBrush
import numpy as np
from . import BasePage
from ..models.classifier import SeismicClassifier
from ..models.feature_extractor import FEATURE_NAMES
from ..theme import (PAGE_BG, CARD_BG, CARD_BORDER, ACCENT_BLUE,
                           ACCENT_GREEN, ACCENT_ORANGE, ACCENT_PURPLE,
                           TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, ACCENT_RED)


class RetrainWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, classifier: SeismicClassifier, X_corrected, Y_corrected):
        super().__init__()
        self.classifier = classifier
        self.X_corrected = X_corrected
        self.Y_corrected = Y_corrected

    def run(self):
        try:
            self.classifier.incremental_train(
                self.X_corrected, self.Y_corrected,
                progress_callback=lambda msg: self.progress.emit(msg),
            )
            self.finished.emit()
        except BaseException as e:
            self.error.emit(str(e))
            raise


class CorrectPage(BasePage):

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._title = "Correct"
        self._model = None
        self._modified_mask = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 30, 40, 20)
        layout.setSpacing(14)

        title = QLabel("Correct Labels & Retrain")
        title.setFont(QFont("SF Pro Display,Helvetica Neue", 22, QFont.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; margin-bottom: 4px;")
        layout.addWidget(title)

        desc = QLabel(
            "Review predictions, fix misclassifications, then retrain the model.\n"
            "Focus on low-confidence (pink/yellow) samples first."
        )
        desc.setWordWrap(True)
        desc.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        desc.setStyleSheet(f"color: {TEXT_MUTED};")
        desc.setMaximumHeight(50)
        layout.addWidget(desc)

        splitter = QSplitter(Qt.Vertical)

        # ── Table ──
        table_outer = QWidget()
        table_lyt = QVBoxLayout(table_outer)
        table_lyt.setContentsMargins(0, 0, 0, 0)
        table_lyt.setSpacing(8)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        lbl = QLabel("Filter:")
        lbl.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        filter_row.addWidget(lbl)

        self._filter_combo = QComboBox()
        self._filter_combo.addItems([
            "Show all",
            "Low confidence (< 60%)",
            "Medium (60-80%)",
            "High (>= 80%)",
        ])
        self._filter_combo.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._filter_combo.setFixedHeight(32)
        self._filter_combo.setStyleSheet(f"""
            QComboBox {{ border: 1px solid {CARD_BORDER}; border-radius: 6px;
                         padding: 4px 8px; background: white; }}
        """)
        self._filter_combo.currentTextChanged.connect(self._apply_filter)
        filter_row.addWidget(self._filter_combo)
        filter_row.addStretch()

        self._btn_reload = QPushButton("Refresh from Classify")
        self._btn_reload.setFixedHeight(34)
        self._btn_reload.setFont(QFont("Segoe UI,Helvetica Neue", 11))
        self._btn_reload.setCursor(Qt.PointingHandCursor)
        self._btn_reload.setStyleSheet(self._btn_style(ACCENT_BLUE))
        self._btn_reload.clicked.connect(self._reload_from_classify)
        filter_row.addWidget(self._btn_reload)
        table_lyt.addLayout(filter_row)

        self._table = QTableWidget()
        self._table.setColumnCount(6)
        self._table.setHorizontalHeaderLabels(["#", "Current", "Correct To", "Confidence", "Predicted", ""])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.setAlternatingRowColors(True)
        self._table.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._table.setStyleSheet(f"""
            QTableWidget {{ font-size: 12px; border: 1px solid {CARD_BORDER};
                            border-radius: 8px; gridline-color: {PAGE_BG}; }}
            QHeaderView::section {{ background: {PAGE_BG}; padding: 8px;
                                   font-weight: bold; border: none; border-bottom: 1px solid {CARD_BORDER}; }}
        """)
        table_lyt.addWidget(self._table, 1)
        splitter.addWidget(table_outer)

        # ── Bottom ──
        bottom = QFrame()
        bottom.setStyleSheet(f"""
            QFrame {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER};
                      border-radius: 12px; }}
        """)
        bottom_lyt = QVBoxLayout(bottom)
        bottom_lyt.setContentsMargins(20, 16, 20, 16)
        bottom_lyt.setSpacing(10)

        self._stats_label = QLabel("Corrected: 0 samples")
        self._stats_label.setFont(QFont("Segoe UI,Helvetica Neue", 13, QFont.Bold))
        self._stats_label.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")
        bottom_lyt.addWidget(self._stats_label)

        # Retrain
        train_btn_row = QHBoxLayout()
        train_btn_row.setSpacing(10)

        self._btn_retrain = QPushButton("Incremental Retrain")
        self._btn_retrain.setFixedHeight(42)
        self._btn_retrain.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_retrain.setCursor(Qt.PointingHandCursor)
        self._btn_retrain.setEnabled(False)
        self._btn_retrain.setStyleSheet(self._btn_style(ACCENT_ORANGE))
        self._btn_retrain.clicked.connect(self._retrain)

        self._btn_retrain_full = QPushButton("Full Retrain (from scratch)")
        self._btn_retrain_full.setFixedHeight(42)
        self._btn_retrain_full.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_retrain_full.setCursor(Qt.PointingHandCursor)
        self._btn_retrain_full.setStyleSheet(self._btn_style(TEXT_SECONDARY))
        self._btn_retrain_full.clicked.connect(self._full_retrain)

        train_btn_row.addWidget(self._btn_retrain)
        train_btn_row.addWidget(self._btn_retrain_full)
        train_btn_row.addStretch()
        bottom_lyt.addLayout(train_btn_row)

        self._retrain_progress = QProgressBar()
        self._retrain_progress.setVisible(False)
        self._retrain_progress.setFixedHeight(5)
        self._retrain_progress.setStyleSheet(f"""
            QProgressBar {{ border: none; border-radius: 2px; background: {PAGE_BG}; }}
            QProgressBar::chunk {{ background: {ACCENT_ORANGE}; border-radius: 2px; }}
        """)
        bottom_lyt.addWidget(self._retrain_progress)

        self._retrain_log = QTextEdit()
        self._retrain_log.setReadOnly(True)
        self._retrain_log.setMaximumHeight(80)
        self._retrain_log.setFont(QFont("SF Mono,Menlo,monospace", 11))
        self._retrain_log.setStyleSheet(f"""
            QTextEdit {{ background: {PAGE_BG}; border: 1px solid {CARD_BORDER};
                         border-radius: 8px; padding: 8px; color: {TEXT_PRIMARY}; }}
        """)
        bottom_lyt.addWidget(self._retrain_log)

        nav_row = QHBoxLayout()
        nav_row.addStretch()
        back = QPushButton("← Back to Classify")
        back.setFixedHeight(36)
        back.setFont(QFont("Segoe UI,Helvetica Neue", 11))
        back.setCursor(Qt.PointingHandCursor)
        back.setStyleSheet(f"""
            QPushButton {{ background: transparent; color: {TEXT_SECONDARY};
                           border: 1px solid {CARD_BORDER}; border-radius: 6px; padding: 0 16px; }}
            QPushButton:hover {{ background: {PAGE_BG}; }}
        """)
        back.clicked.connect(lambda: self.mw.navigate_to("classify"))
        nav_row.addWidget(back)
        bottom_lyt.addLayout(nav_row)

        splitter.addWidget(bottom)
        splitter.setSizes([480, 280])
        layout.addWidget(splitter, 1)

        self._predictions = None
        self._probabilities = None
        self._current_labels = None
        self._X_data = None
        self._changes = {}
        self._class_names = ["Good", "Bad"]

    @staticmethod
    def _btn_style(color: str) -> str:
        return f"""
            QPushButton {{ background: {color}; color: white; border: none;
                           border-radius: 8px; padding: 0 22px; font-weight: 500; }}
            QPushButton:hover {{ opacity: 0.9; }}
            QPushButton:disabled {{ background: #ccc; }}
        """

    def on_enter(self):
        self._retrain_running = False
        self._reload_from_classify()

    def _reload_from_classify(self):
        from .classify_page import ClassifyPage
        pm = self.mw.project_manager
        classify_page = None
        for page in self.mw.pages.values():
            if isinstance(page, ClassifyPage):
                classify_page = page
                break

        if classify_page and classify_page._pred_results[0] is not None:
            preds, probas = classify_page._pred_results
            self._model = classify_page._model
        elif pm and pm.has_data:
            preds = pm.labels.copy()
            probas = None
            self._model = getattr(classify_page, '_model', None) if classify_page else None
        else:
            QMessageBox.warning(self, "Hint", "No predictions or data available")
            return

        self._predictions = preds
        self._probabilities = probas
        self._X_data = pm.feature_matrix
        self._current_labels = pm.labels.copy()
        self._changes = {}

        if pm and pm.config:
            self._class_names = pm.config.class_names.names

        self._populate_table()

    def _populate_table(self):
        if self._predictions is None:
            return
        n = len(self._predictions)
        self._table.setRowCount(n)

        for i in range(n):
            item_id = QTableWidgetItem(str(i))
            item_id.setTextAlignment(Qt.AlignCenter)
            self._table.setItem(i, 0, item_id)

            cur_label = int(self._current_labels[i])
            cur_text = self._class_names[cur_label] if cur_label < len(self._class_names) else str(cur_label)
            item_cur = QTableWidgetItem(cur_text)
            item_cur.setTextAlignment(Qt.AlignCenter)
            self._table.setItem(i, 1, item_cur)

            combo = QComboBox()
            for cname in self._class_names:
                combo.addItem(cname)
            combo.setCurrentIndex(cur_label)
            combo.currentIndexChanged.connect(
                lambda _, row=i, cb=combo: self._on_label_changed(row, cb)
            )
            self._table.setCellWidget(i, 2, combo)

            item_conf = QTableWidgetItem("-")
            item_conf.setTextAlignment(Qt.AlignCenter)
            if self._probabilities is not None:
                conf = np.max(self._probabilities[i])
                item_conf.setText(f"{conf:.1%}")

                if conf < 0.6:
                    item_cur.setBackground(QBrush(QColor("#ffe0e0")))
                    item_conf.setBackground(QBrush(QColor("#ffe0e0")))
                elif conf < 0.8:
                    item_cur.setBackground(QBrush(QColor("#fff8e0")))
                    item_conf.setBackground(QBrush(QColor("#fff8e0")))

            self._table.setItem(i, 3, item_conf)

            orig = int(self._predictions[i])
            orig_text = self._class_names[orig] if orig < len(self._class_names) else str(orig)
            item_orig = QTableWidgetItem(orig_text)
            item_orig.setTextAlignment(Qt.AlignCenter)
            self._table.setItem(i, 4, item_orig)
            self._table.setItem(i, 5, QTableWidgetItem(""))

        self._update_stats()

    def _on_label_changed(self, row: int, combo: QComboBox):
        new_label = combo.currentIndex()
        cur_label = int(self._current_labels[row])
        if new_label != cur_label:
            self._changes[row] = new_label
        else:
            self._changes.pop(row, None)
        self._update_stats()

    def _update_stats(self):
        n_changed = len(self._changes)
        self._stats_label.setText(f"Corrected: {n_changed} samples")
        self._btn_retrain.setEnabled(n_changed > 0)

    def _apply_filter(self, filter_text: str):
        if self._predictions is None:
            return
        n = len(self._predictions)
        for i in range(n):
            hide = False
            if filter_text == "Low confidence (< 60%)":
                if self._probabilities is not None:
                    hide = np.max(self._probabilities[i]) >= 0.6
                else:
                    hide = True
            elif filter_text == "Medium (60-80%)":
                if self._probabilities is not None:
                    conf = np.max(self._probabilities[i])
                    hide = conf < 0.6 or conf >= 0.8
                else:
                    hide = True
            elif filter_text == "High (>= 80%)":
                if self._probabilities is not None:
                    hide = np.max(self._probabilities[i]) < 0.8
                else:
                    hide = True
            self._table.setRowHidden(i, hide)

    # ── Retrain ──
    def _retrain(self):
        if not self._changes:
            QMessageBox.warning(self, "Hint", "No changes to train on")
            return
        if getattr(self, '_retrain_running', False):
            return

        pm = self.mw.project_manager
        if pm is None or pm.feature_matrix is None:
            QMessageBox.warning(self, "Hint", "Data not available")
            return

        rows = list(self._changes.keys())
        X_new = pm.feature_matrix[rows]
        Y_new = np.array(list(self._changes.values()), dtype=np.int32)

        for row, label in self._changes.items():
            self._current_labels[row] = label
        pm.save_data(pm.feature_matrix, self._current_labels)

        self._retrain_running = True
        self._btn_retrain.setEnabled(False)
        self._btn_retrain_full.setEnabled(False)
        self._retrain_progress.setVisible(True)
        self._retrain_progress.setRange(0, 0)
        self._retrain_log.append("Starting incremental training...")

        if self._model is None or not self._model.is_trained:
            self._model = SeismicClassifier(pm.config.rf)
            worker = TrainRetrainWorker(self._model, pm.feature_matrix, self._current_labels)
        else:
            worker = RetrainWorker(self._model, X_new, Y_new)

        self._active_retrain_worker = worker
        worker.progress.connect(lambda m: self._retrain_log.append(m))
        worker.finished.connect(self._on_retrain_finished)
        worker.error.connect(self._on_retrain_error)
        worker.start()

    def _on_retrain_finished(self):
        self._retrain_running = False
        self._retrain_progress.setVisible(False)
        self._btn_retrain_full.setEnabled(True)
        self._btn_retrain.setEnabled(True)

        n = len(self._changes)
        self._retrain_log.append(f"Incremental training done — {n} samples learned")
        self._changes.clear()
        self._update_stats()
        self._sync_to_classify_page()

    def _on_retrain_error(self, err_msg):
        self._retrain_running = False
        self._retrain_progress.setVisible(False)
        self._btn_retrain.setEnabled(True)
        self._btn_retrain_full.setEnabled(True)
        QMessageBox.critical(self, "Retrain Failed", err_msg)

    def _full_retrain(self):
        if getattr(self, '_retrain_running', False):
            return

        pm = self.mw.project_manager
        if not pm or not pm.has_data:
            QMessageBox.warning(self, "Hint", "Data not available")
            return

        reply = QMessageBox.question(
            self, "Confirm",
            "Full retrain discards the current model and retrains from scratch.\n"
            "Continue?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.No:
            return

        for row, label in self._changes.items():
            self._current_labels[row] = label
        pm.save_data(pm.feature_matrix, self._current_labels)

        self._model = SeismicClassifier(pm.config.rf)
        self._retrain_running = True
        self._btn_retrain.setEnabled(False)
        self._btn_retrain_full.setEnabled(False)
        self._retrain_progress.setVisible(True)
        self._retrain_progress.setRange(0, 0)

        from .classify_page import TrainWorker
        worker = TrainWorker(self._model, pm.feature_matrix, self._current_labels)
        self._active_retrain_worker = worker
        worker.progress.connect(lambda m: self._retrain_log.append(m))
        worker.finished.connect(self._on_full_retrain_finished)
        worker.error.connect(self._on_retrain_error)
        worker.start()

    def _on_full_retrain_finished(self, eval_result):
        self._retrain_running = False
        self._retrain_progress.setVisible(False)
        self._btn_retrain_full.setEnabled(True)
        self._btn_retrain.setEnabled(True)

        msg = "Full retrain done!"
        if eval_result:
            msg += f"  Accuracy: {eval_result['accuracy']:.2%}"
        self._retrain_log.append(msg)
        self._changes.clear()
        self._update_stats()
        self._sync_to_classify_page()

    def _sync_to_classify_page(self):
        for page in self.mw.pages.values():
            from .classify_page import ClassifyPage
            if isinstance(page, ClassifyPage):
                page._model = self._model
                break


class TrainRetrainWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, classifier, X, Y):
        super().__init__()
        self.classifier = classifier
        self.X = X
        self.Y = Y

    def run(self):
        try:
            self.classifier.train(self.X, self.Y, val_split=True,
                                  progress_callback=lambda m: self.progress.emit(m))
            self.finished.emit()
        except BaseException as e:
            self.error.emit(str(e))
            raise