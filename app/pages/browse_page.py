"""Data browse page — Per-shot visualization of raw shots"""

from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QGroupBox, QWidget, QSplitter, QComboBox,
    QFileDialog, QMessageBox, QCheckBox, QFrame,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
import numpy as np

from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure

from . import BasePage
from ..utils import load_npy_data, ensure_3d
from ..models.feature_extractor import FEATURE_NAMES, extract_features_from_shot
from ..theme import (PAGE_BG, CARD_BG, CARD_BORDER, ACCENT_BLUE,
                           TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED, ACCENT_RED)


class BrowsePage(BasePage):

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._title = "Browse"
        self._current_idx = 0
        self._loaded_shots = None
        self._classifier = None
        self._pred_cache = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 30, 40, 20)
        layout.setSpacing(12)

        # ── Title row ──
        title_row = QHBoxLayout()
        title = QLabel("Shot Browse")
        title.setFont(QFont("SF Pro Display,Helvetica Neue", 22, QFont.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY};")
        title_row.addWidget(title)
        title_row.addStretch()

        self._btn_load_shots = QPushButton("Load Shots")
        self._btn_load_shots.setFixedHeight(38)
        self._btn_load_shots.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_load_shots.setCursor(Qt.PointingHandCursor)
        self._btn_load_shots.setStyleSheet(self._btn_style(ACCENT_BLUE))
        self._btn_load_shots.clicked.connect(self._load_shots_file)
        title_row.addWidget(self._btn_load_shots)
        layout.addLayout(title_row)

        # ── Main area ──
        splitter = QSplitter(Qt.Vertical)

        self._plot_container = QWidget()
        plot_layout = QVBoxLayout(self._plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(4)

        self._fig = Figure(figsize=(12, 5), dpi=100)
        self._fig.subplots_adjust(left=0.05, right=0.97, top=0.93, bottom=0.06)
        self._canvas = FigureCanvas(self._fig)
        self._ax = self._fig.add_subplot(111)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        toolbar_row = QHBoxLayout()
        toolbar_row.addWidget(self._toolbar, 1)
        self._btn_close_plot = QPushButton("Close Plot")
        self._btn_close_plot.setFixedSize(100, 30)
        self._btn_close_plot.setFont(QFont("Segoe UI,Helvetica Neue", 11))
        self._btn_close_plot.setCursor(Qt.PointingHandCursor)
        self._btn_close_plot.setStyleSheet(
            f"QPushButton {{ background: {ACCENT_RED}; color: white; border: none; "
            f"border-radius: 5px; }}"
            f"QPushButton:hover {{ background: #c0392b; }}"
        )
        self._btn_close_plot.clicked.connect(self._close_plot)
        toolbar_row.addWidget(self._btn_close_plot)
        plot_layout.addLayout(toolbar_row)
        plot_layout.addWidget(self._canvas, 1)

        splitter.addWidget(self._plot_container)

        # ── Controls ──
        ctrl = QWidget()
        ctrl_layout = QVBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(0, 8, 0, 0)
        ctrl_layout.setSpacing(10)

        # Navigation
        nav = QHBoxLayout()
        nav.setSpacing(8)
        self._btn_first = QPushButton("First")
        self._btn_prev = QPushButton("Prev")
        self._btn_next = QPushButton("Next")
        self._btn_last = QPushButton("Last")

        nav_btn_style = f"""
            QPushButton {{ background: {ACCENT_BLUE}; color: white; border: none;
                           border-radius: 6px; padding: 8px 16px; font-size: 12px; }}
            QPushButton:hover {{ background: #4a6eef; }}
            QPushButton:disabled {{ background: #ccc; }}
        """
        for btn in (self._btn_first, self._btn_prev, self._btn_next, self._btn_last):
            btn.setFixedHeight(36)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(nav_btn_style)

        nav.addWidget(self._btn_first)
        nav.addWidget(self._btn_prev)
        nav.addStretch()

        self._lbl_index = QLabel("— / —")
        self._lbl_index.setFont(QFont("SF Pro Display,Helvetica Neue", 20, QFont.Bold))
        self._lbl_index.setAlignment(Qt.AlignCenter)
        self._lbl_index.setMinimumWidth(140)
        self._lbl_index.setStyleSheet(f"color: {TEXT_PRIMARY};")
        nav.addWidget(self._lbl_index)
        nav.addStretch()
        nav.addWidget(self._btn_next)
        nav.addWidget(self._btn_last)
        ctrl_layout.addLayout(nav)

        # Settings row
        settings = QHBoxLayout()
        settings.setSpacing(12)

        step_lbl = QLabel("Step:")
        step_lbl.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        step_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        settings.addWidget(step_lbl)

        self._spin_step = QSpinBox()
        self._spin_step.setRange(1, 1000)
        self._spin_step.setValue(1)
        self._spin_step.setFixedWidth(70)
        self._spin_step.setFixedHeight(30)
        self._spin_step.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        settings.addWidget(self._spin_step)

        jump_lbl = QLabel("Jump to:")
        jump_lbl.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        jump_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        settings.addWidget(jump_lbl)

        self._spin_jump = QSpinBox()
        self._spin_jump.setRange(0, 9999)
        self._spin_jump.setFixedWidth(80)
        self._spin_jump.setFixedHeight(30)
        self._spin_jump.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._spin_jump.valueChanged.connect(self._on_jump_to)
        settings.addWidget(self._spin_jump)

        settings.addStretch()

        cmap_lbl = QLabel("Colormap:")
        cmap_lbl.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        cmap_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        settings.addWidget(cmap_lbl)

        self._cmap_combo = QComboBox()
        self._cmap_combo.addItems(["seismic", "gray", "RdBu_r", "viridis"])
        self._cmap_combo.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._cmap_combo.setFixedHeight(30)
        self._cmap_combo.currentTextChanged.connect(self._redraw)
        settings.addWidget(self._cmap_combo)

        self._cb_norm = QCheckBox("Global norm")
        self._cb_norm.setChecked(True)
        self._cb_norm.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._cb_norm.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self._cb_norm.toggled.connect(self._redraw)
        settings.addWidget(self._cb_norm)

        self._btn_show_plot = QPushButton("Show Plot")
        self._btn_show_plot.setFixedHeight(30)
        self._btn_show_plot.setFont(QFont("Segoe UI,Helvetica Neue", 11))
        self._btn_show_plot.setCursor(Qt.PointingHandCursor)
        self._btn_show_plot.setStyleSheet(self._btn_style(ACCENT_BLUE))
        self._btn_show_plot.clicked.connect(self._open_plot)
        settings.addWidget(self._btn_show_plot)

        ctrl_layout.addLayout(settings)

        # Info label
        self._info_label = QLabel("")
        self._info_label.setWordWrap(True)
        self._info_label.setTextFormat(Qt.RichText)
        self._info_label.setMaximumHeight(80)
        self._info_label.setFont(QFont("Segoe UI,Helvetica Neue", 13))
        self._info_label.setStyleSheet(
            f"font-size: 13px; padding: 12px 16px; "
            f"background: {CARD_BG}; border: 1px solid {CARD_BORDER}; border-radius: 8px;"
        )
        ctrl_layout.addWidget(self._info_label)

        splitter.addWidget(ctrl)
        splitter.setSizes([620, 200])
        layout.addWidget(splitter, 1)

        self._btn_first.clicked.connect(self._go_first)
        self._btn_prev.clicked.connect(self._go_prev)
        self._btn_next.clicked.connect(self._go_next)
        self._btn_last.clicked.connect(self._go_last)
        self._set_nav_enabled(False)

    @staticmethod
    def _btn_style(color: str) -> str:
        return f"""
            QPushButton {{ background: {color}; color: white; border: none;
                           border-radius: 6px; padding: 6px 16px; }}
            QPushButton:hover {{ opacity: 0.9; }}
            QPushButton:disabled {{ background: #ccc; }}
        """

    def on_enter(self):
        pm = self.mw.project_manager
        if pm and pm.has_raw_shots:
            self._loaded_shots = pm.raw_shots
            self._current_idx = 0
            self._pred_cache = {}
            self._classifier = self._get_classifier()
            self._sync_nav()
            self._redraw()

    def _load_shots_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load raw shot data", "", "NumPy (*.npy);;All (*)")
        if not path:
            return
        try:
            data = load_npy_data(path)
            self._loaded_shots = ensure_3d(data, 0)
            self._current_idx = 0
            self._pred_cache = {}
            self._classifier = self._get_classifier()
            self._sync_nav()
            self._redraw()
            pm = self.mw.project_manager
            if pm:
                pm.save_raw_shots(self._loaded_shots)
        except Exception as e:
            QMessageBox.critical(self, "Failed", str(e))

    def _get_classifier(self):
        from .classify_page import ClassifyPage
        for page in self.mw.pages.values():
            if isinstance(page, ClassifyPage) and page._model and page._model.is_trained:
                return page._model
        return None

    def _go_first(self):
        if self._loaded_shots is None: return
        self._current_idx = 0
        self._redraw()

    def _go_prev(self):
        if self._loaded_shots is None: return
        step = self._spin_step.value()
        self._current_idx = max(0, self._current_idx - step)
        self._redraw()

    def _go_next(self):
        if self._loaded_shots is None: return
        step = self._spin_step.value()
        n = self._loaded_shots.shape[0]
        self._current_idx = min(n - 1, self._current_idx + step)
        self._redraw()

    def _go_last(self):
        if self._loaded_shots is None: return
        self._current_idx = self._loaded_shots.shape[0] - 1
        self._redraw()

    def _on_jump_to(self, val):
        if self._loaded_shots is None: return
        idx = min(val, self._loaded_shots.shape[0] - 1)
        if idx != self._current_idx:
            self._current_idx = idx
            self._redraw()

    def _redraw(self):
        if self._loaded_shots is None: return
        n_total = self._loaded_shots.shape[0]
        idx = self._current_idx
        if idx < 0 or idx >= n_total:
            return
        shot = self._loaded_shots[idx]

        self._ax.clear()
        cmap = self._cmap_combo.currentText()
        vmax = np.percentile(np.abs(shot), 99)
        vmin = -vmax

        self._ax.imshow(shot, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
        self._ax.set_xlabel("Trace Number", fontsize=10)
        self._ax.set_ylabel("Time Sample", fontsize=10)
        self._fig.suptitle("", fontsize=1)
        self._ax.set_title("")
        self._canvas.draw_idle()

        self._lbl_index.setText(f"{idx} / {n_total - 1}")
        self._spin_jump.blockSignals(True)
        self._spin_jump.setValue(idx)
        self._spin_jump.blockSignals(False)

        # Info
        pm = self.mw.project_manager
        class_names = pm.config.class_names.names if pm and pm.config else ["Good", "Bad"]

        label_info = ""
        pred_info = ""
        color = '#333'

        if pm and pm.has_data and idx < len(pm.labels):
            lbl = int(pm.labels[idx])
            lbl_name = class_names[lbl] if lbl < len(class_names) else str(lbl)
            label_info = f"Labeled: {lbl_name}"

        if self._classifier and pm and pm.has_data and idx < len(pm.feature_matrix):
            if idx not in self._pred_cache:
                feat = pm.feature_matrix[idx].reshape(1, -1)
                p = self._classifier.predict(feat)[0]
                proba = self._classifier.predict_proba(feat)[0]
                self._pred_cache[idx] = (int(p), proba)
            pred, proba = self._pred_cache[idx]
            pred_name = class_names[pred] if pred < len(class_names) else str(pred)
            conf = np.max(proba)
            pred_info = f"Pred: {pred_name} ({conf:.1%})"
            if conf < 0.6:
                color = '#e74c3c'
            elif conf < 0.8:
                color = '#f39c12'
            else:
                color = '#27ae60'

        info_parts = [
            f"<b>Shot #{idx}</b>",
            f"Shape: {shot.shape[0]}&times;{shot.shape[1]}",
            f"Amp: [{shot.min():.3f}, {shot.max():.3f}]",
            f"RMS: {np.sqrt(np.mean(shot**2)):.4f}",
        ]
        if label_info:
            info_parts.append(f"<span style='color:{color};font-weight:bold'>{label_info}</span>")
        if pred_info:
            info_parts.append(f"<span style='color:{color};font-weight:bold'>{pred_info}</span>")
        self._info_label.setText("  ·  ".join(info_parts))
        self._set_nav_enabled(True)

    def _close_plot(self):
        self._plot_container.setVisible(False)
        self._btn_close_plot.setVisible(False)

    def _open_plot(self):
        self._plot_container.setVisible(True)
        self._btn_close_plot.setVisible(True)
        self._redraw()

    def _set_nav_enabled(self, enabled: bool):
        for btn in (self._btn_first, self._btn_prev, self._btn_next,
                    self._btn_last, self._spin_step, self._spin_jump):
            btn.setEnabled(enabled)

    def _sync_nav(self):
        if self._loaded_shots is None:
            self._set_nav_enabled(False)
            self._lbl_index.setText("— / —")
            self._info_label.setText("")
            self._ax.clear()
            self._canvas.draw_idle()
            return
        n = self._loaded_shots.shape[0]
        self._set_nav_enabled(True)
        self._spin_jump.setMaximum(n - 1)