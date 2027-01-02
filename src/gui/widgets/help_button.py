"""A small "?" button that opens a read-only window with an explanation."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
)


class HelpDialog(QDialog):
    """Read-only window with a text (rich text, selectable) and a Close button."""

    def __init__(self, title: str, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(560, 420)
        self.resize(680, 600)
        layout = QVBoxLayout(self)

        self._text = QLabel(text)
        self._text.setWordWrap(True)
        self._text.setTextFormat(Qt.TextFormat.RichText)
        self._text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._text)
        layout.addWidget(scroll, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        close = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close:
            close.setAutoDefault(False)
            close.setToolTip("Close this window.")
        layout.addWidget(buttons)

    def text(self) -> str:
        """The text the window shows."""
        return self._text.text()


class HelpButton(QPushButton):
    """A small "?" button; a click opens a ``HelpDialog`` with ``title`` and ``text``."""

    def __init__(self, title: str, text: str, tooltip: str = "", parent=None):
        super().__init__("?", parent)
        self._title = title
        self._help_text = text
        self.setObjectName("helpButton")
        self.setFixedSize(24, 24)
        self.setAutoDefault(False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tooltip or f"What is {title}? Opens an explanation.")
        # (a form that is shown read-only disables its inputs, not its explanations)
        self.clicked.connect(self.show_help)

    def dialog(self) -> HelpDialog:
        """A new window with the explanation (not shown yet)."""
        return HelpDialog(self._title, self._help_text, self.window())

    def show_help(self):
        dialog = self.dialog()
        dialog.exec()
        dialog.deleteLater()  # a new window per click: none is kept
