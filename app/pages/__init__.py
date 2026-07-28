"""Base page class"""
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel


class BasePage(QWidget):
    """Base class for all pages"""

    def __init__(self, main_window, parent=None):
        super().__init__(parent)
        self.mw = main_window          # MainWindow reference
        self._title = ""
        self._layout: QVBoxLayout = None

    @property
    def title(self) -> str:
        return self._title

    def on_enter(self):
        """Called every time this page becomes active"""
        pass

    def on_leave(self):
        """Called when leaving this page"""
        pass
