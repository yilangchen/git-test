"""Welcome page"""

from PyQt5.QtWidgets import (QVBoxLayout, QHBoxLayout, QLabel,
                             QPushButton, QFrame, QListWidget,
                             QListWidgetItem, QMessageBox)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
import os
from ..config import DEFAULT_PROJECT_DIR
from . import BasePage
from ..theme import (PAGE_BG, CARD_BG, CARD_BORDER, ACCENT_BLUE,
                           TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED)


class WelcomePage(BasePage):

    def __init__(self, main_window, parent=None):
        super().__init__(main_window, parent)
        self._title = "Home"
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(60, 50, 60, 40)
        layout.setSpacing(24)

        # ── Title area ──
        title = QLabel("Seismic Quality Assessment")
        title.setFont(QFont("SF Pro Display,Helvetica Neue", 26, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; margin-top: 20px;")
        layout.addWidget(title)

        sub = QLabel("Random Forest  ·  Shot Gather Classification")
        sub.setFont(QFont("Segoe UI,Helvetica Neue", 14))
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet(f"color: {TEXT_SECONDARY}; margin-bottom: 10px;")
        layout.addWidget(sub)

        # ── Quick action buttons ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(20)

        for text, slot in [
            ("New Project", lambda: self.mw.navigate_to("project")),
            ("Open Project", self._open_project_dialog),
        ]:
            btn = QPushButton(text)
            btn.setFixedSize(220, 52)
            btn.setFont(QFont("Segoe UI,Helvetica Neue", 13))
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background: {ACCENT_BLUE};
                    color: white;
                    border: none;
                    border-radius: 10px;
                    font-weight: 500;
                }}
                QPushButton:hover {{ background: #4a6eef; }}
            """)
            btn.clicked.connect(slot)
            btn_row.addStretch()
            btn_row.addWidget(btn)
            btn_row.addStretch()

        layout.addLayout(btn_row)
        layout.addSpacing(10)

        # ── Stats card row ──
        cards = QHBoxLayout()
        cards.setSpacing(16)

        self._projects_card = self._make_stat_card("Projects", "—")
        self._samples_card = self._make_stat_card("Total Samples", "—")
        self._accuracy_card = self._make_stat_card("Best Accuracy", "—")

        cards.addStretch()
        cards.addWidget(self._projects_card, 1)
        cards.addWidget(self._samples_card, 1)
        cards.addWidget(self._accuracy_card, 1)
        cards.addStretch()
        layout.addLayout(cards)

        # ── Recent projects ──
        recent_header = QHBoxLayout()
        lbl = QLabel("Recent Projects")
        lbl.setFont(QFont("Segoe UI,Helvetica Neue", 14, QFont.Bold))
        lbl.setStyleSheet(f"color: {TEXT_PRIMARY};")
        recent_header.addWidget(lbl)
        recent_header.addStretch()
        layout.addLayout(recent_header)

        self._recent_list = QListWidget()
        self._recent_list.setAlternatingRowColors(True)
        self._recent_list.setFont(QFont("Segoe UI,Helvetica Neue", 13))
        self._recent_list.setStyleSheet(f"""
            QListWidget {{
                border: 1px solid {CARD_BORDER};
                border-radius: 10px;
                padding: 8px;
                background: {CARD_BG};
                font-size: 13px;
            }}
            QListWidget::item {{
                padding: 12px 16px;
                border-radius: 6px;
            }}
            QListWidget::item:hover {{
                background: {ACCENT_BLUE}15;
            }}
            QListWidget::item:selected {{
                background: {ACCENT_BLUE}20;
                color: {ACCENT_BLUE};
            }}
        """)
        self._recent_list.itemDoubleClicked.connect(self._on_recent_double_click)
        layout.addWidget(self._recent_list, stretch=1)

        # Bottom hint
        hint = QLabel("Double-click a recent project to open  ·  Or create a new one above")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 12px; padding: 8px;")
        layout.addWidget(hint)

    def _make_stat_card(self, label: str, value: str) -> QLabel:
        text = f"<div style='text-align:center;padding:16px 8px;'>" \
               f"<span style='font-size:12px;color:{TEXT_MUTED};'>{label}</span><br>" \
               f"<span style='font-size:24px;font-weight:bold;color:{TEXT_PRIMARY};'>{value}</span>" \
               f"</div>"
        card = QLabel(text)
        card.setStyleSheet(f"""
            QLabel {{
                background: {CARD_BG};
                border: 1px solid {CARD_BORDER};
                border-radius: 10px;
            }}
        """)
        card.setMinimumHeight(80)
        return card

    def on_enter(self):
        self._refresh_recent_projects()
        self._refresh_stats()

    def _refresh_recent_projects(self):
        self._recent_list.clear()

        entries = self.mw.load_recent_projects()
        if not entries:
            entries = self._scan_existing_projects()

        if not entries:
            item = QListWidgetItem("No recent projects.  Create or open one above.")
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
            self._recent_list.addItem(item)
            return

        seen = set()
        for entry in entries:
            path = entry["path"]
            if path in seen:
                continue
            seen.add(path)
            if not os.path.isdir(path):
                continue
            cfg_path = os.path.join(path, "project_config.json")
            if not os.path.exists(cfg_path):
                continue
            name = os.path.basename(path)
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, path)
            self._recent_list.addItem(item)

    def _scan_existing_projects(self):
        proj_dir = DEFAULT_PROJECT_DIR
        if not os.path.isdir(proj_dir):
            return []
        entries = []
        for d in sorted(os.listdir(proj_dir), reverse=True):
            proj_path = os.path.join(proj_dir, d)
            cfg_path = os.path.join(proj_path, "project_config.json")
            if os.path.isdir(proj_path) and os.path.exists(cfg_path):
                entries.append({"path": proj_path, "time": ""})
        return entries

    def _refresh_stats(self):
        entries = self.mw.load_recent_projects()
        proj_count = 0
        total_samples = 0

        for entry in entries:
            path = entry["path"]
            if os.path.isdir(path):
                proj_count += 1
                feat_path = os.path.join(path, "features.npy")
                try:
                    import numpy as np
                    feat = np.load(feat_path)
                    total_samples += feat.shape[0]
                except Exception:
                    pass

        self._projects_card.setText(
            f"<div style='text-align:center;padding:16px 8px;'>"
            f"<span style='font-size:12px;color:{TEXT_MUTED};'>Projects</span><br>"
            f"<span style='font-size:24px;font-weight:bold;color:{TEXT_PRIMARY};'>{proj_count}</span>"
            f"</div>"
        )
        self._samples_card.setText(
            f"<div style='text-align:center;padding:16px 8px;'>"
            f"<span style='font-size:12px;color:{TEXT_MUTED};'>Total Samples</span><br>"
            f"<span style='font-size:24px;font-weight:bold;color:{TEXT_PRIMARY};'>"
            f"{total_samples if total_samples > 0 else '-'}</span>"
            f"</div>"
        )
        self._accuracy_card.setText(
            f"<div style='text-align:center;padding:16px 8px;'>"
            f"<span style='font-size:12px;color:{TEXT_MUTED};'>Best Accuracy</span><br>"
            f"<span style='font-size:24px;font-weight:bold;color:{TEXT_PRIMARY};'>—</span>"
            f"</div>"
        )

    def _open_project_dialog(self):
        from PyQt5.QtWidgets import QFileDialog
        path = QFileDialog.getExistingDirectory(self, "Select project folder", DEFAULT_PROJECT_DIR)
        if path:
            try:
                self.mw.open_project(path)
            except Exception as e:
                QMessageBox.critical(self, "Open Failed", str(e))

    def _on_recent_double_click(self, item: QListWidgetItem):
        path = item.data(Qt.UserRole)
        if path:
            self.mw.open_project(path)