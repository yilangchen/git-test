"""Data management page — Load raw shots / feature matrix / labels"""

from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QMessageBox, QProgressBar, QGroupBox,
    QTextEdit, QRadioButton, QButtonGroup, QProgressDialog,
    QApplication, QCheckBox, QFrame,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont
import numpy as np
import os as _os
from . import BasePage
from ..utils import load_npy_data, ensure_3d
from ..utils.segd_reader import SEGDParser, SEGDBatchReader
from ..models.feature_extractor import extract_features_batch
from ..config import DataConfig
from ..theme import (PAGE_BG, CARD_BG, CARD_BORDER, ACCENT_BLUE,
                           ACCENT_PURPLE, ACCENT_GREEN, ACCENT_ORANGE,
                           TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED)


class DataLoadWorker(QThread):
    progress = pyqtSignal(str, int, int)
    finished = pyqtSignal(object, object)
    error = pyqtSignal(str)

    def __init__(self, raw_shots, data_cfg: DataConfig):
        super().__init__()
        self.raw_shots = raw_shots
        self.data_cfg = data_cfg

    def run(self):
        try:
            n_shots = self.raw_shots.shape[0]
            self.progress.emit(f"Extracting features ({n_shots} shots)...", 0, n_shots)

            def cb(cur, total):
                if cur % 100 == 0 or cur == total:
                    self.progress.emit(f"Progress: {cur}/{total}", cur, total)

            X = extract_features_batch(self.raw_shots, self.data_cfg, progress_callback=cb)
            self.finished.emit(X, None)
        except Exception as e:
            self.error.emit(str(e))


class DataPage(BasePage):

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._title = "Data"
        self._loaded_shots = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(50, 36, 50, 30)
        layout.setSpacing(16)

        title = QLabel("Data Management")
        title.setFont(QFont("SF Pro Display,Helvetica Neue", 22, QFont.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; margin-bottom: 6px;")
        layout.addWidget(title)

        # ── Source type ──
        source_card = QFrame()
        source_card.setStyleSheet(f"""
            QFrame {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER};
                      border-radius: 12px; }}
        """)
        source_layout = QVBoxLayout(source_card)
        source_layout.setContentsMargins(24, 20, 24, 16)
        source_layout.setSpacing(10)

        hdr = QLabel("Data Source")
        hdr.setFont(QFont("Segoe UI,Helvetica Neue", 13, QFont.Bold))
        hdr.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")
        source_layout.addWidget(hdr)

        self._source_group = QButtonGroup(self)
        self._radio_folder = QRadioButton("Data folder (.segd/.npy in Data/class dirs)")
        self._radio_raw = QRadioButton("Raw shots (.npy file)")
        self._radio_segd = QRadioButton("SEG-D files (.segd)")

        for rb in [self._radio_folder, self._radio_raw, self._radio_segd]:
            rb.setFont(QFont("Segoe UI,Helvetica Neue", 12))
            rb.setStyleSheet(f"color: {TEXT_PRIMARY}; spacing: 8px; padding: 2px 0;")

        self._source_group.addButton(self._radio_folder, 5)
        self._source_group.addButton(self._radio_raw, 1)
        self._source_group.addButton(self._radio_segd, 4)
        self._radio_folder.setChecked(True)

        source_layout.addWidget(self._radio_folder)
        source_layout.addWidget(self._radio_raw)
        source_layout.addWidget(self._radio_segd)

        self._folder_hint = QLabel("Place .segd or .npy files into Data/<class>/ folders")
        self._folder_hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; padding: 2px 8px;")
        source_layout.addWidget(self._folder_hint)

        self._segd_hint = QLabel("SEG-D read preserves original 3001 time samples")
        self._segd_hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px; padding: 2px 8px;")
        self._segd_hint.setVisible(False)
        source_layout.addWidget(self._segd_hint)

        layout.addWidget(source_card)
        self._source_group.buttonToggled.connect(self._on_source_toggled)

        # ── Buttons ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)

        self._btn_load = QPushButton("Load Data")
        self._btn_load.setFixedHeight(42)
        self._btn_load.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_load.setCursor(Qt.PointingHandCursor)
        self._btn_load.setStyleSheet(self._btn_style(ACCENT_BLUE))
        self._btn_load.clicked.connect(self._load_data)

        self._btn_segd_single = QPushButton("Load SEG-D File")
        self._btn_segd_single.setFixedHeight(42)
        self._btn_segd_single.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_segd_single.setCursor(Qt.PointingHandCursor)
        self._btn_segd_single.setStyleSheet(self._btn_style(ACCENT_BLUE))
        self._btn_segd_single.setVisible(False)
        self._btn_segd_single.clicked.connect(self._load_segd_single)

        self._btn_segd_folder = QPushButton("Load SEG-D Folder")
        self._btn_segd_folder.setFixedHeight(42)
        self._btn_segd_folder.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_segd_folder.setCursor(Qt.PointingHandCursor)
        self._btn_segd_folder.setStyleSheet(self._btn_style(ACCENT_PURPLE))
        self._btn_segd_folder.setVisible(False)
        self._btn_segd_folder.clicked.connect(self._load_segd_folder)

        btn_row.addWidget(self._btn_load)
        btn_row.addWidget(self._btn_segd_single)
        btn_row.addWidget(self._btn_segd_folder)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        # ── Progress ──
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._progress.setFixedHeight(6)
        self._progress.setStyleSheet(f"""
            QProgressBar {{
                border: none; border-radius: 3px; background: {PAGE_BG};
            }}
            QProgressBar::chunk {{ background: {ACCENT_BLUE}; border-radius: 3px; }}
        """)
        layout.addWidget(self._progress)

        # ── Info log ──
        self._info = QTextEdit()
        self._info.setReadOnly(True)
        self._info.setMaximumHeight(320)
        self._info.setFont(QFont("SF Mono,Menlo,monospace", 12))
        self._info.setStyleSheet(f"""
            QTextEdit {{
                background: {CARD_BG};
                border: 1px solid {CARD_BORDER};
                border-radius: 10px;
                padding: 14px;
                color: {TEXT_PRIMARY};
            }}
        """)
        layout.addWidget(self._info)

        # ── Summary ──
        self._summary_label = QLabel("No data loaded yet")
        self._summary_label.setWordWrap(True)
        self._summary_label.setFont(QFont("Segoe UI,Helvetica Neue", 13))
        self._summary_label.setStyleSheet(f"""
            QLabel {{
                background: {CARD_BG};
                border: 1px solid {CARD_BORDER};
                border-radius: 10px;
                padding: 16px 20px;
                color: {TEXT_PRIMARY};
            }}
        """)
        layout.addWidget(self._summary_label)

        # ── Nav buttons ──
        nav_row = QHBoxLayout()
        nav_row.addStretch()

        self._btn_browse = QPushButton("Browse Shots")
        self._btn_browse.setFixedHeight(42)
        self._btn_browse.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_browse.setCursor(Qt.PointingHandCursor)
        self._btn_browse.setEnabled(False)
        self._btn_browse.setStyleSheet(self._btn_style(ACCENT_ORANGE))
        self._btn_browse.clicked.connect(lambda: self.mw.navigate_to("browse"))

        self._btn_train = QPushButton("Train Model")
        self._btn_train.setFixedHeight(42)
        self._btn_train.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_train.setCursor(Qt.PointingHandCursor)
        self._btn_train.setEnabled(False)
        self._btn_train.setStyleSheet(self._btn_style(ACCENT_GREEN))
        self._btn_train.clicked.connect(lambda: self.mw.navigate_to("classify"))

        nav_row.addWidget(self._btn_browse)
        nav_row.addWidget(self._btn_train)
        layout.addLayout(nav_row)
        layout.addStretch()

    @staticmethod
    def _btn_style(color: str) -> str:
        return f"""
            QPushButton {{ background: {color}; color: white; border: none;
                           border-radius: 8px; padding: 0 24px; font-weight: 500; }}
            QPushButton:hover {{ opacity: 0.9; }}
            QPushButton:disabled {{ background: #ccc; }}
        """

    def on_enter(self):
        self._load_from_pm_raw_shots()
        self._refresh_summary()

    def _load_from_pm_raw_shots(self):
        pm = self.mw.project_manager
        if pm is None or pm.has_data or not pm.has_raw_shots:
            return
        reply = QMessageBox.question(
            self, "Auto-extract Features",
            f"Raw shot data detected ({pm.raw_shots.shape[0]} shots). Extract features?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self._auto_extract_from_pm()

    def _auto_extract_from_pm(self):
        pm = self.mw.project_manager
        cfg = pm.config.data
        shots = pm.raw_shots

        progress = QProgressDialog("Extracting features...", None, 0, shots.shape[0], self)
        progress.setWindowModality(2)
        progress.show()

        def cb(cur, total):
            if cur % 50 == 0 or cur == total:
                progress.setLabelText(f"Feature extraction: {cur}/{total}")
                progress.setValue(cur)
            QApplication.processEvents()

        X = extract_features_batch(shots, cfg, progress_callback=cb)
        progress.close()

        if pm.has_data and pm.labels is not None and len(pm.labels) == len(X):
            Y = pm.labels
        else:
            Y = np.zeros(len(X), dtype=np.int32)
        pm.save_data(X, Y)
        self._info.append(f"Auto-extract done. Features: {X.shape}")
        self._refresh_summary()

    def _refresh_summary(self):
        pm = self.mw.project_manager
        if pm and pm.has_data:
            n = pm.n_samples
            feat = pm.feature_matrix
            lbl = pm.labels
            uniq, counts = np.unique(lbl, return_counts=True)
            num_classes = len(uniq)

            if num_classes <= 1:
                warning = (
                    "<span style='color:#e74c3c;font-weight:bold'>"
                    "No valid labels (all same).  Please label data in Correct page first."
                    "</span>"
                )
                self._summary_label.setText(
                    f"Samples: {n}  ·  Features: {feat.shape[1]}  ·  {warning}"
                )
                self._btn_train.setEnabled(False)
                if not hasattr(self, '_warned_no_labels'):
                    self._info.append("All labels are identical — data is unlabeled.")
                    setattr(self, '_warned_no_labels', True)
            else:
                cnt_str = ", ".join(f"Class {int(u)}: {c}" for u, c in zip(uniq, counts))
                self._summary_label.setText(
                    f"Samples: {n}  ·  Features: {feat.shape[1]}  ·  Labels: {cnt_str}"
                )
                self._btn_train.setEnabled(n >= 10)
        else:
            self._summary_label.setText("No data loaded yet")
            self._btn_train.setEnabled(False)

        self._btn_browse.setEnabled(pm is not None and pm.has_raw_shots)

    def _on_source_toggled(self, btn, checked):
        if not checked:
            return
        mode_id = self._source_group.checkedId()
        is_segd = mode_id == 4
        is_folder = mode_id == 5
        self._segd_hint.setVisible(is_segd)
        self._folder_hint.setVisible(is_folder)
        self._btn_load.setVisible(not is_segd)
        self._btn_segd_single.setVisible(is_segd)
        self._btn_segd_folder.setVisible(is_segd)

    def _load_data(self):
        mode = self._source_group.checkedId()
        pm = self.mw.project_manager
        if not pm or not pm.config:
            QMessageBox.warning(self, "Hint", "Create or open a project first")
            return
        if mode == 5:
            self._load_from_data_folders()
        elif mode == 1:
            self._load_raw_shots()

    # ── Data folder batch load ──
    def _load_from_data_folders(self):
        pm = self.mw.project_manager
        file_map = pm.scan_data_folders()

        if not file_map:
            QMessageBox.warning(self, "Hint",
                "No .segd or .npy files found in Data folders.\n\n"
                "Place files in:\n" +
                "\n".join(f"  Data/{c}" for c in pm.config.class_names.names))
            return

        total = sum(len(files) for files in file_map.values())
        class_names = pm.config.class_names.names
        summary_lines = [f"  [{class_names[i]}] {len(files)} files" for i, files in file_map.items()]

        reply = QMessageBox.question(self, "Confirm Load",
            f"Found {total} files in Data folders:\n\n" +
            "\n".join(summary_lines) +
            "\n\nParse .segd/.npy → extract features → assign labels by folder.\nContinue?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.No:
            return

        cfg = pm.config.data
        all_shots, all_labels = [], []
        segd_parser = SEGDParser()

        for label_idx, files in file_map.items():
            for fp in files:
                ext = _os.path.splitext(fp)[1].lower()
                try:
                    if ext == '.segd':
                        result = segd_parser.parse_file(fp)
                        data = result['data']
                        shot = data.T[np.newaxis, ...]
                    else:
                        data = load_npy_data(fp)
                        shot = ensure_3d(data, 0)
                    all_shots.append(shot)
                    all_labels.extend([label_idx] * shot.shape[0])
                except Exception as e:
                    self._info.append(f"Skip {_os.path.basename(fp)}: {e}")

        if not all_shots:
            QMessageBox.warning(self, "Hint", "No shots loaded successfully")
            return

        max_samples = max(s.shape[1] for s in all_shots)
        max_traces = max(s.shape[2] for s in all_shots)
        total_shots = sum(s.shape[0] for s in all_shots)

        shots_uniform = np.zeros((total_shots, max_samples, max_traces), dtype=np.float32)
        offset = 0
        for s in all_shots:
            ns, nt, ntr = s.shape[0], s.shape[1], s.shape[2]
            shots_uniform[offset:offset + ns, :nt, :ntr] = s
            offset += ns

        labels = np.array(all_labels, dtype=np.int32)
        self._info.setText(
            f"Data Folder Load\n"
            f"{total_shots} shots loaded. Distribution: " +
            ", ".join(f"{class_names[i]}: {labels.tolist().count(i)}" for i in sorted(file_map.keys())) +
            f"\nVolume: {shots_uniform.shape}\nExtracting features..."
        )
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._btn_load.setEnabled(False)

        pm.save_raw_shots(shots_uniform)
        self._loaded_shots = shots_uniform
        self._folder_labels = labels

        self._folder_worker = DataLoadWorker(shots_uniform, cfg)
        self._folder_worker.progress.connect(self._on_extract_progress)
        self._folder_worker.finished.connect(self._on_folder_extract_finished)
        self._folder_worker.error.connect(self._on_extract_error)
        self._folder_worker.start()

    def _on_folder_extract_finished(self, features, _):
        self._progress.setVisible(False)
        self._btn_load.setEnabled(True)
        known_labels = getattr(self, '_folder_labels', None)
        if features is not None and known_labels is not None:
            self.mw.project_manager.save_data(features, known_labels)
            self._info.append(f"Extraction done. Features: {features.shape}\nLabels assigned by folder name.")
        elif features is not None:
            self.mw.project_manager.save_data(features, np.zeros(len(features), dtype=np.int32))
            self._info.append(f"Extraction done. Features: {features.shape}")
        self._refresh_summary()

    def _load_raw_shots(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select .npy file", "", "NumPy (*.npy);;All (*)")
        if not path:
            return
        try:
            data = load_npy_data(path)
            cfg = self.mw.project_manager.config.data
            shots = ensure_3d(data, 0)
            self._info.setText(f"Loaded: {path}\nShape: {shots.shape}\nExtracting features...")
            self._progress.setVisible(True)
            self._progress.setRange(0, 0)
            self._btn_load.setEnabled(False)

            self._worker = DataLoadWorker(shots, cfg)
            self._worker.progress.connect(self._on_extract_progress)
            self._worker.finished.connect(self._on_extract_finished)
            self._worker.error.connect(self._on_extract_error)
            self._worker.start()

            self.mw.project_manager.save_raw_shots(shots)
            self._loaded_shots = shots
        except Exception as e:
            QMessageBox.critical(self, "Failed", str(e))

    def _on_extract_progress(self, msg: str, cur: int, total: int):
        self._info.append(msg)
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(cur)

    def _on_extract_finished(self, features, _):
        self._progress.setVisible(False)
        self._btn_load.setEnabled(True)
        if features is not None:
            self.mw.project_manager.save_data(features, np.zeros(len(features)))
            self._info.append(f"Extraction done. Features: {features.shape}\n(Labeled all 0 — label manually in 'Correct' page)")
        self._refresh_summary()

    def _on_extract_error(self, err_msg: str):
        self._progress.setVisible(False)
        self._btn_load.setEnabled(True)
        QMessageBox.critical(self, "Failed", err_msg)

    # ── SEG-D ──
    def _load_segd_single(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select SEG-D file", "", "SEG-D (*.segd);;All (*)")
        if not path:
            return
        try:
            parser = SEGDParser()
            result = parser.parse_file(path)
            data = result['data']
            header = result['header']
            shot = data.T
            pm = self.mw.project_manager
            pm.save_raw_shots(shot[np.newaxis, ...])
            self._info.append(
                f"SEG-D loaded\n"
                f"  File: {_os.path.basename(path)}\n"
                f"  FFID: {header['ffid']}  Traces: {result['n_traces']}  Samples: {shot.shape[0]}\n"
                f"  Source: ({header['sx']:.2f}, {header['sy']:.2f})\n"
            )
            self._auto_extract_from_pm()
        except Exception as e:
            QMessageBox.critical(self, "SEG-D Failed", str(e))

    def _load_segd_folder(self):
        directory = QFileDialog.getExistingDirectory(self, "Select SEG-D folder")
        if not directory:
            return
        try:
            files = SEGDBatchReader.scan_directory(directory, ".segd")
            if not files:
                self._info.append(f"No .segd files found: {directory}")
                return

            file_paths = [str(f) for f in files]
            n_files = len(file_paths)
            self._info.setText(f"Batch SEG-D: {n_files} files\nProcessing...")
            self._progress.setVisible(True)
            self._progress.setRange(0, n_files)
            self._progress.setValue(0)
            self._btn_segd_folder.setEnabled(False)
            QApplication.processEvents()

            parser = SEGDParser()
            shot_list, ffid_list = [], []
            max_traces, max_samples = 0, 0

            for i, fp in enumerate(file_paths):
                result = parser.parse_file(fp)
                data = result['data']
                n_tr, n_samp = data.shape
                shot = data.T
                shot_list.append(shot)
                ffid_list.append(result['header']['ffid'])
                max_traces = max(max_traces, n_tr)
                max_samples = max(max_samples, n_samp)
                self._progress.setValue(i + 1)
                self._info.append(f"  [{i+1}/{n_files}] FFID {result['header']['ffid']} — {n_tr} x {n_samp}")
                QApplication.processEvents()

            n_shots = len(shot_list)
            shots_uniform = np.zeros((n_shots, max_samples, max_traces), dtype=np.float32)
            for i, s in enumerate(shot_list):
                ns, nt = s.shape
                shots_uniform[i, :ns, :nt] = s

            pm = self.mw.project_manager
            pm.save_raw_shots(shots_uniform)
            self._progress.setVisible(False)
            self._btn_segd_folder.setEnabled(True)
            self._info.append(f"\nBatch done: {n_shots} shots\nVolume: {shots_uniform.shape}\nFFIDs: {ffid_list[0]} ~ {ffid_list[-1]}")
            self._auto_extract_from_pm()
        except Exception as e:
            self._progress.setVisible(False)
            self._btn_segd_folder.setEnabled(True)
            QMessageBox.critical(self, "Batch Failed", str(e))