"""Main window — Sidebar navigation + page container"""

import os
import json

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QStackedWidget, QLabel, QFrame,
    QMessageBox, QApplication, QFileDialog,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from .theme import (PAGE_BG, CARD_BG, CARD_BORDER, ACCENT_BLUE,
                    ACCENT_GREEN, ACCENT_ORANGE, ACCENT_PURPLE, ACCENT_RED,
                    TEXT_PRIMARY, TEXT_SECONDARY, TEXT_MUTED,
                    SIDEBAR_BG, SIDEBAR_HOVER, SIDEBAR_ACTIVE_BG,
                    SIDEBAR_ACTIVE_BORDER, SIDEBAR_TEXT, SIDEBAR_TEXT_HOVER)
from .models.project_manager import ProjectManager
from .config import ProjectConfig, DEFAULT_PROJECT_DIR
from .pages.welcome_page import WelcomePage
from .pages.project_page import ProjectPage
from .pages.data_page import DataPage
from .pages.browse_page import BrowsePage
from .pages.classify_page import ClassifyPage
from .pages.correct_page import CorrectPage

RECENT_PROJECTS_FILE = os.path.join(DEFAULT_PROJECT_DIR, "recent.json")


class MainWindow(QMainWindow):
    """Seismic Quality Assessment System main window"""

    def __init__(self):
        super().__init__()
        self.project_manager: ProjectManager = ProjectManager()
        self.pages: dict = {}

        self._setup_window()
        self._setup_ui()
        self._register_pages()

        self.navigate_to("welcome")

    def _setup_window(self):
        self.setWindowTitle("Seismic Quality Auto-Assessment System")
        self.setMinimumSize(1280, 860)
        self.setGeometry(150, 80, 1440, 920)
        self.setStyleSheet(f"QMainWindow {{ background: {PAGE_BG}; }}")

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── Sidebar ──
        self.sidebar = QFrame()
        self.sidebar.setFixedWidth(240)
        self.sidebar.setStyleSheet(f"""
            QFrame {{ background: {SIDEBAR_BG}; border: none; }}
        """)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(0)

        # Logo
        logo = QLabel("Seismic QA")
        logo.setFont(QFont("SF Pro Display,Helvetica Neue", 16, QFont.Bold))
        logo.setStyleSheet(f"color: #e0e0f0; padding: 28px 20px 20px 20px; "
                           f"background: {SIDEBAR_BG}; letter-spacing:1px;")
        logo.setAlignment(Qt.AlignLeft | Qt.AlignBottom)
        sidebar_layout.addWidget(logo)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"color: rgba(255,255,255,0.08); margin: 0 16px;")
        sidebar_layout.addWidget(sep)
        sidebar_layout.addSpacing(8)

        # Project status card
        self._proj_status = QLabel("  No project open")
        self._proj_status.setWordWrap(True)
        self._proj_status.setFont(QFont("Segoe UI, Helvetica Neue", 10))
        self._proj_status.setStyleSheet(
            f"color: {SIDEBAR_TEXT}; font-size: 11px; padding: 10px 16px; "
            f"background: rgba(255,255,255,0.03); "
            f"margin: 6px 12px; border-radius: 6px; line-height: 1.4;"
        )
        sidebar_layout.addWidget(self._proj_status)
        sidebar_layout.addSpacing(12)

        # Navigation buttons
        nav_items = [
            ("welcome", "Home"),
            ("project", "Project"),
            ("data",   "Data"),
            ("browse", "Browse"),
            ("classify", "Classify"),
            ("correct",  "Correct"),
        ]

        self._nav_buttons = {}
        for key, label in nav_items:
            btn = QPushButton(f"  {label}")
            btn.setFixedHeight(44)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFont(QFont("Segoe UI, Helvetica Neue", 12))
            btn.setStyleSheet(self._nav_style(False))
            btn.clicked.connect(lambda _, k=key: self.navigate_to(k))
            sidebar_layout.addWidget(btn)
            self._nav_buttons[key] = btn

        sidebar_layout.addStretch()

        # Bottom version
        ver = QLabel("v1.0  ·  Random Forest")
        ver.setFont(QFont("Segoe UI, Helvetica Neue", 9))
        ver.setStyleSheet(f"color: {SIDEBAR_TEXT}; padding: 14px 20px; opacity: 0.5;")
        ver.setAlignment(Qt.AlignCenter)
        sidebar_layout.addWidget(ver)

        main_layout.addWidget(self.sidebar)

        # ── Right: page container ──
        right = QFrame()
        right.setStyleSheet(f"QFrame {{ background: {PAGE_BG}; }}")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.stack = QStackedWidget()
        right_layout.addWidget(self.stack)

        main_layout.addWidget(right, 1)

    def _nav_style(self, active: bool) -> str:
        if active:
            return (
                f"QPushButton {{"
                f"background: {SIDEBAR_ACTIVE_BG}; color: #f0f0ff; "
                f"border: none; border-left: 3px solid {SIDEBAR_ACTIVE_BORDER}; "
                f"text-align: left; padding-left: 20px; "
                f"font-weight: 600;"
                f"}}"
            )
        return (
            f"QPushButton {{"
            f"background: transparent; color: {SIDEBAR_TEXT}; "
            f"border: none; border-left: 3px solid transparent; "
            f"text-align: left; padding-left: 20px;"
            f"}}"
            f"QPushButton:hover {{ background: {SIDEBAR_HOVER}; color: {SIDEBAR_TEXT_HOVER}; }}"
        )

    # ── Page registration ────────────────────────────────────────────
    def _register_pages(self):
        page_classes = {
            "welcome": WelcomePage,
            "project": ProjectPage,
            "data": DataPage,
            "browse": BrowsePage,
            "classify": ClassifyPage,
            "correct": CorrectPage,
        }
        for key, cls in page_classes.items():
            page = cls(self)
            self.pages[key] = page
            self.stack.addWidget(page)

    # ── Navigation ────────────────────────────────────────────────────
    def navigate_to(self, page_key: str):
        if page_key not in self.pages:
            return

        current = self.stack.currentWidget()
        if current and hasattr(current, "on_leave"):
            current.on_leave()

        self.stack.setCurrentWidget(self.pages[page_key])
        self.pages[page_key].on_enter()

        for key, btn in self._nav_buttons.items():
            btn.setStyleSheet(self._nav_style(key == page_key))

    # ── Project ops ───────────────────────────────────────────────────
    def create_project(self, name: str, parent_dir: str = None,
                       config: ProjectConfig = None):
        self.project_manager.create_project(name, parent_dir, config)
        self._record_recent_project(self.project_manager.config.project_dir)
        self._update_project_status()
        self.navigate_to("data")

    def open_project(self, project_dir: str):
        try:
            self.project_manager.open_project(project_dir)
            self._record_recent_project(project_dir)
            self._update_project_status()
            self.navigate_to("data")
        except Exception as e:
            QMessageBox.critical(self, "Open Failed", str(e))

    @staticmethod
    def load_recent_projects() -> list:
        if not os.path.exists(RECENT_PROJECTS_FILE):
            return []
        try:
            with open(RECENT_PROJECTS_FILE, "r", encoding="utf-8") as f:
                entries = json.load(f)
            entries.sort(key=lambda e: e.get("time", ""), reverse=True)
            return entries
        except Exception:
            return []

    @staticmethod
    def _record_recent_project(project_dir: str):
        import datetime
        entries = MainWindow.load_recent_projects()
        now = datetime.datetime.now().isoformat()
        entries = [e for e in entries if e["path"] != project_dir]
        entries.insert(0, {"path": project_dir, "time": now})
        entries = entries[:20]
        os.makedirs(os.path.dirname(RECENT_PROJECTS_FILE), exist_ok=True)
        with open(RECENT_PROJECTS_FILE, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)

    def _update_project_status(self):
        if self.project_manager and self.project_manager.config:
            cfg = self.project_manager.config
            has_data = self.project_manager.has_data
            n = self.project_manager.n_samples
            status = f"{cfg.project_name}\n{'' + str(n) + ' samples' if has_data else 'no data'}"
            self._proj_status.setText(status)
        else:
            self._proj_status.setText(" No project open")