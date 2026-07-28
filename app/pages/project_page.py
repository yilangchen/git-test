"""Project management page — New project & parameter configuration"""

from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QFormLayout, QGroupBox, QSpinBox,
    QDoubleSpinBox, QMessageBox, QFileDialog,
    QFrame, QScrollArea,QWidget
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
import os
from . import BasePage
from ..config import ProjectConfig, RFConfig, DataConfig
from ..theme import (PAGE_BG, CARD_BG, CARD_BORDER, ACCENT_BLUE,
                           ACCENT_GREEN, TEXT_PRIMARY, TEXT_SECONDARY,
                           TEXT_MUTED, ACCENT_RED)


class ProjectPage(BasePage):

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._title = "Project Config"
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(50, 36, 50, 30)
        layout.setSpacing(18)

        # ── Title ──
        title = QLabel("Project Configuration")
        title.setFont(QFont("SF Pro Display,Helvetica Neue", 22, QFont.Bold))
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; margin-bottom: 6px;")
        layout.addWidget(title)

        # ── Scrollable area (wraps all cards) ──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background: transparent; border: none; }}")

        scroll_content = QWidget()
        scroll_content.setStyleSheet(f"background: transparent;")
        card_layout = QVBoxLayout(scroll_content)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(18)

        # ── Basic info (card) ──
        info_card = QFrame()
        info_card.setStyleSheet(f"""
            QFrame {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER};
                      border-radius: 12px; }}
        """)
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(24, 20, 24, 20)
        info_layout.setSpacing(14)

        hdr = QLabel("Basic Info")
        hdr.setFont(QFont("Segoe UI,Helvetica Neue", 13, QFont.Bold))
        hdr.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")
        info_layout.addWidget(hdr)

        form = QFormLayout()
        form.setSpacing(12)
        form.setLabelAlignment(Qt.AlignRight)

        name_lbl = QLabel("Project Name")
        name_lbl.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        name_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self._edit_name = QLineEdit()
        self._edit_name.setPlaceholderText("Enter project name")
        self._edit_name.setMinimumWidth(350)
        self._edit_name.setFixedHeight(36)
        self._edit_name.setFont(QFont("Segoe UI,Helvetica Neue", 13))
        self._edit_name.setStyleSheet(self._input_style())
        form.addRow(name_lbl, self._edit_name)

        dir_lbl = QLabel("Save Location")
        dir_lbl.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        dir_lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self._edit_dir = QLineEdit()
        self._edit_dir.setPlaceholderText("Auto-generated from project name")
        self._edit_dir.setReadOnly(True)
        self._edit_dir.setMinimumWidth(350)
        self._edit_dir.setFixedHeight(36)
        self._edit_dir.setFont(QFont("Segoe UI,Helvetica Neue", 13))
        self._edit_dir.setStyleSheet(self._input_style(True))
        btn_browse = QPushButton("Browse")
        btn_browse.setFixedHeight(36)
        btn_browse.setFont(QFont("Segoe UI,Helvetica Neue", 11))
        btn_browse.setCursor(Qt.PointingHandCursor)
        btn_browse.setStyleSheet(f"""
            QPushButton {{ background: {ACCENT_BLUE}; color: white; border: none;
                           border-radius: 6px; padding: 0 16px; }}
            QPushButton:hover {{ background: #4a6eef; }}
        """)
        btn_browse.clicked.connect(self._browse_parent_dir)
        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        dir_row.addWidget(self._edit_dir, 1)
        dir_row.addWidget(btn_browse)
        form.addRow(dir_lbl, dir_row)

        info_layout.addLayout(form)
        card_layout.addWidget(info_card)

        # ── RF params (Box) ──
        rf_card = self._make_card("Random Forest Parameters")
        rf_card.setFixedHeight(200)
        form2 = QFormLayout()
        form2.setSpacing(12)
        form2.setLabelAlignment(Qt.AlignRight)

        self._rf_estimators = QSpinBox()
        self._rf_estimators.setRange(10, 2000)
        self._rf_estimators.setValue(300)
        self._rf_estimators.setSingleStep(50)
        self._rf_estimators.setFixedHeight(32)
        self._rf_estimators.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._rf_estimators.setStyleSheet(self._spin_style())
        form2.addRow(self._make_field_label("Trees"), self._rf_estimators)

        self._rf_depth = QSpinBox()
        self._rf_depth.setRange(3, 100)
        self._rf_depth.setValue(15)
        self._rf_depth.setFixedHeight(32)
        self._rf_depth.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._rf_depth.setStyleSheet(self._spin_style())
        form2.addRow(self._make_field_label("Max Depth"), self._rf_depth)

        self._rf_test_size = QDoubleSpinBox()
        self._rf_test_size.setRange(0.05, 0.5)
        self._rf_test_size.setValue(0.2)
        self._rf_test_size.setSingleStep(0.05)
        self._rf_test_size.setDecimals(2)
        self._rf_test_size.setFixedHeight(32)
        self._rf_test_size.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._rf_test_size.setStyleSheet(self._spin_style())
        form2.addRow(self._make_field_label("Test Split"), self._rf_test_size)

        rf_layout = QVBoxLayout(rf_card.findChild(QFrame))
        rf_layout.addLayout(form2)
        card_layout.addWidget(rf_card)

        # ── Data params (Box) ──
        data_card = self._make_card("Data Parameters")
        data_card.setFixedHeight(220)
        form3 = QFormLayout()
        form3.setSpacing(12)
        form3.setLabelAlignment(Qt.AlignRight)

        self._data_time = QSpinBox()
        self._data_time.setRange(100, 100000)
        self._data_time.setValue(3001)
        self._data_time.setSingleStep(100)
        self._data_time.setFixedHeight(32)
        self._data_time.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._data_time.setStyleSheet(self._spin_style())
        form3.addRow(self._make_field_label("Time Samples"), self._data_time)

        self._data_noise = QDoubleSpinBox()
        self._data_noise.setRange(0.01, 0.5)
        self._data_noise.setValue(0.10)
        self._data_noise.setSingleStep(0.01)
        self._data_noise.setDecimals(2)
        self._data_noise.setFixedHeight(32)
        self._data_noise.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._data_noise.setStyleSheet(self._spin_style())
        form3.addRow(self._make_field_label("Noise Window"), self._data_noise)

        self._data_sig_start = QDoubleSpinBox()
        self._data_sig_start.setRange(0.05, 0.95)
        self._data_sig_start.setValue(0.20)
        self._data_sig_start.setSingleStep(0.05)
        self._data_sig_start.setDecimals(2)
        self._data_sig_start.setFixedHeight(32)
        self._data_sig_start.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._data_sig_start.setStyleSheet(self._spin_style())
        form3.addRow(self._make_field_label("Signal Start"), self._data_sig_start)

        self._data_sig_end = QDoubleSpinBox()
        self._data_sig_end.setRange(0.10, 0.99)
        self._data_sig_end.setValue(0.70)
        self._data_sig_end.setSingleStep(0.05)
        self._data_sig_end.setDecimals(2)
        self._data_sig_end.setFixedHeight(32)
        self._data_sig_end.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._data_sig_end.setStyleSheet(self._spin_style())
        form3.addRow(self._make_field_label("Signal End"), self._data_sig_end)

        self._high_freq = QDoubleSpinBox()
        self._high_freq.setRange(5, 200)
        self._high_freq.setValue(30)
        self._high_freq.setDecimals(1)
        self._high_freq.setFixedHeight(32)
        self._high_freq.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._high_freq.setStyleSheet(self._spin_style())
        form3.addRow(self._make_field_label("High Freq (Hz)"), self._high_freq)

        data_layout = QVBoxLayout(data_card.findChild(QFrame))
        data_layout.addLayout(form3)
        card_layout.addWidget(data_card)

        card_layout.addStretch()

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, 1)

        # ── Button row (outside scroll — always visible) ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        btn_row.addStretch()

        self._btn_create = QPushButton("Create")
        self._btn_save = QPushButton("Save Config")
        self._btn_cancel = QPushButton("Cancel")

        self._btn_create.setFixedSize(160, 44)
        self._btn_create.setFont(QFont("Segoe UI,Helvetica Neue", 12, QFont.Bold))
        self._btn_create.setCursor(Qt.PointingHandCursor)
        self._btn_create.setStyleSheet(f"""
            QPushButton {{ background: {ACCENT_GREEN}; color: white; border: none;
                           border-radius: 8px; }}
            QPushButton:hover {{ background: #2d9f64; }}
        """)
        self._btn_create.clicked.connect(self._create_project)

        self._btn_save.setFixedSize(140, 44)
        self._btn_save.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_save.setCursor(Qt.PointingHandCursor)
        self._btn_save.setStyleSheet(f"""
            QPushButton {{ background: {ACCENT_BLUE}; color: white; border: none;
                           border-radius: 8px; }}
            QPushButton:hover {{ background: #4a6eef; }}
        """)
        self._btn_save.clicked.connect(self._save_config)

        self._btn_cancel.setFixedSize(120, 44)
        self._btn_cancel.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        self._btn_cancel.setCursor(Qt.PointingHandCursor)
        self._btn_cancel.setStyleSheet(f"""
            QPushButton {{ background: transparent; color: {TEXT_SECONDARY};
                           border: 1px solid {CARD_BORDER}; border-radius: 8px; }}
            QPushButton:hover {{ background: {PAGE_BG}; }}
        """)
        self._btn_cancel.clicked.connect(lambda: self.mw.navigate_to("welcome"))

        btn_row.addWidget(self._btn_cancel)
        btn_row.addWidget(self._btn_save)
        btn_row.addWidget(self._btn_create)
        layout.addLayout(btn_row)

        self._parent_dir = os.path.expanduser("~/seismic_projects")

        # Live-update save path
        self._edit_name.textChanged.connect(self._on_name_or_dir_changed)

    def _on_name_or_dir_changed(self, _=None):
        name = self._edit_name.text().strip()
        if name:
            self._edit_dir.setText(os.path.join(self._parent_dir, name))

    def _make_card(self, title: str) -> QFrame:
        card = QFrame()
        card.setStyleSheet(f"""
            QFrame {{ background: {CARD_BG}; border: 1px solid {CARD_BORDER};
                      border-radius: 12px; }}
        """)
        lyt = QVBoxLayout(card)
        lyt.setContentsMargins(24, 20, 24, 20)
        lyt.setSpacing(12)
        hdr = QLabel(title)
        hdr.setFont(QFont("Segoe UI,Helvetica Neue", 13, QFont.Bold))
        hdr.setStyleSheet(f"color: {TEXT_PRIMARY}; border: none;")
        lyt.addWidget(hdr)
        return card

    def _make_field_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setFont(QFont("Segoe UI,Helvetica Neue", 12))
        lbl.setStyleSheet(f"color: {TEXT_SECONDARY};")
        lbl.setMinimumWidth(120)
        return lbl

    def _input_style(self, readonly: bool = False) -> str:
        return f"""
            QLineEdit {{
                background: {'#f5f5fa' if readonly else 'white'};
                border: 1px solid {CARD_BORDER};
                border-radius: 6px;
                padding: 6px 12px;
                color: {TEXT_PRIMARY};
            }}
            QLineEdit:focus {{ border-color: {ACCENT_BLUE}; }}
        """

    def _spin_style(self) -> str:
        return f"""
            QSpinBox, QDoubleSpinBox {{
                background: white;
                border: 1px solid {CARD_BORDER};
                border-radius: 6px;
                padding: 4px 8px;
                color: {TEXT_PRIMARY};
            }}
            QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT_BLUE}; }}
        """

    def on_enter(self):
        pm = self.mw.project_manager
        if pm and pm.config:
            cfg = pm.config
            self._edit_name.setText(cfg.project_name)
            self._edit_dir.setText(cfg.project_dir)
            self._parent_dir = os.path.dirname(cfg.project_dir) or self._parent_dir

            rf = cfg.rf
            self._rf_estimators.setValue(rf.n_estimators)
            self._rf_depth.setValue(rf.max_depth)
            self._rf_test_size.setValue(rf.test_size)

            d = cfg.data
            self._data_time.setValue(d.n_time_samples)
            self._data_noise.setValue(d.noise_window_ratio)
            self._data_sig_start.setValue(d.signal_start_ratio)
            self._data_sig_end.setValue(d.signal_end_ratio)
            self._high_freq.setValue(d.high_freq_threshold)

            self._btn_create.setText("Update Project")
        else:
            self._edit_name.clear()
            self._edit_dir.clear()
            self._btn_create.setText("Create Project")

    def _browse_parent_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Select parent directory", self._parent_dir)
        if path:
            self._parent_dir = path
            self._on_name_or_dir_changed()

    def _collect_config(self) -> ProjectConfig:
        cfg = ProjectConfig()
        cfg.project_name = self._edit_name.text().strip()
        cfg.project_dir = self._edit_dir.text().strip()
        cfg.rf = RFConfig(
            n_estimators=self._rf_estimators.value(),
            max_depth=self._rf_depth.value(),
            test_size=self._rf_test_size.value(),
        )
        cfg.data = DataConfig(
            n_time_samples=self._data_time.value(),
            noise_window_ratio=self._data_noise.value(),
            signal_start_ratio=self._data_sig_start.value(),
            signal_end_ratio=self._data_sig_end.value(),
            high_freq_threshold=self._high_freq.value(),
        )
        return cfg

    def _create_project(self):
        name = self._edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Warning", "Please enter a project name")
            return

        try:
            cfg = self._collect_config()
            if self.mw.project_manager and self.mw.project_manager.config:
                self.mw.project_manager.update_config(
                    project_name=name, rf=cfg.rf, data=cfg.data,
                )
                QMessageBox.information(self, "Success", "Project config updated")
            else:
                self.mw.create_project(name, self._parent_dir, cfg)
                QMessageBox.information(self, "Success", f"Project '{name}' created")
        except FileExistsError as e:
            QMessageBox.warning(self, "Warning", str(e))
        except Exception as e:
            QMessageBox.critical(self, "Failed", str(e))

    def _save_config(self):
        if not self.mw.project_manager or not self.mw.project_manager.config:
            QMessageBox.warning(self, "Warning", "Create a project first")
            return
        self._create_project()