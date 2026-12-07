"""Reusable card container for grouping settings."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class SettingsCard(QWidget):
    """A styled card container for a group of settings controls."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("settingsCard")

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(20, 8, 20, 12)
        self._layout.setSpacing(0)

        self._row_count = 0  # tracks data rows for zebra striping
        self._header_row: QHBoxLayout | None = None

        if title:
            # Horizontal rule above the section title
            rule = QWidget()
            rule.setFixedHeight(1)
            rule.setStyleSheet("background-color: rgba(240, 223, 192, 0.12);")
            self._layout.addWidget(rule)

            title_label = QLabel(title)
            title_label.setObjectName("cardHeader")
            title_label.setContentsMargins(0, 0, 0, 4)
            # The title row: buttons can be added at its right edge (add_header_widget)
            self._header_row = QHBoxLayout()
            self._header_row.setContentsMargins(0, 0, 0, 0)
            self._header_row.addWidget(title_label, 1)
            self._layout.addLayout(self._header_row)

    def add_header_widget(self, widget):
        """Add a small widget (e.g. a help button) at the right edge of the title row."""
        if self._header_row is None:
            raise ValueError("a card without a title has no title row")
        self._header_row.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)

    def add_widget(self, widget):
        """Add a widget to the card layout."""
        self._layout.addWidget(widget)

    def add_layout(self, layout):
        """Add a sub-layout to the card."""
        self._layout.addLayout(layout)

    def _wrap_row(self, row_layout: QHBoxLayout) -> QWidget:
        """Wrap a row layout in a container with zebra-stripe background."""
        container = QWidget()
        container.setObjectName("zebraRow")
        container.setMinimumHeight(38)
        container.setLayout(row_layout)
        row_layout.setContentsMargins(8, 6, 8, 6)

        if self._row_count % 2 == 0:
            bg = "rgba(240, 223, 192, 0.03)"
        else:
            bg = "rgba(240, 223, 192, 0.07)"
        # Use #zebraRow selector so the background only applies to the
        # container itself, not to child widgets (QLabel, QComboBox, etc.)
        container.setStyleSheet(
            f"QWidget#zebraRow {{ background-color: {bg}; border-radius: 4px; }}"
        )
        self._row_count += 1
        return container

    def add_row(self, label_text: str, widget, tooltip: str = "",
                *, reset_callback=None):
        """Add a labeled row with a widget.

        Parameters
        ----------
        reset_callback:
            If provided, a small reset button (``\u21BA``) is appended to
            the row.  Clicking it calls *reset_callback()* which should
            restore the widget's default value.
        """
        row = QHBoxLayout()
        row.setSpacing(12)

        label = QLabel(label_text)
        label.setMinimumWidth(180)
        if tooltip:
            label.setToolTip(tooltip)
            widget.setToolTip(tooltip)
            if type(widget) is QWidget:
                # A plain container (e.g. a path field with a Browse button): its
                # controls get the row's tooltip too, unless they have their own.
                for child in widget.children():
                    if isinstance(child, QWidget) and not child.toolTip():
                        child.setToolTip(tooltip)
        row.addWidget(label)
        row.addWidget(widget, 1)

        if reset_callback is not None:
            row.addWidget(_make_reset_button(reset_callback))

        self._layout.addWidget(self._wrap_row(row))

    def add_toggle_row(self, label_text: str, toggle, tooltip: str = "",
                       *, reset_callback=None):
        """Add a row with a label and toggle switch (right-aligned toggle)."""
        row = QHBoxLayout()
        row.setSpacing(12)

        label = QLabel(label_text)
        if tooltip:
            label.setToolTip(tooltip)
            toggle.setToolTip(tooltip)
        row.addWidget(label, 1)
        row.addWidget(toggle)

        if reset_callback is not None:
            row.addWidget(_make_reset_button(reset_callback))

        self._layout.addWidget(self._wrap_row(row))

    def add_info(self, text: str):
        """Add an info label to the card (text is selectable for copy)."""
        info = QLabel(text)
        info.setObjectName("infoLabel")
        info.setWordWrap(True)
        info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        info.setCursor(Qt.CursorShape.IBeamCursor)
        self._layout.addWidget(info)

    def add_separator(self):
        """Add a subtle horizontal separator."""
        sep = QWidget()
        sep.setFixedHeight(1)
        sep.setContentsMargins(0, 4, 0, 4)
        sep.setStyleSheet("background-color: rgba(240, 223, 192, 0.08);")
        self._layout.addWidget(sep)


def _make_reset_button(callback) -> QPushButton:
    """Create a small ghost-style reset button."""
    btn = QPushButton("\u21BA")  # ↺ counterclockwise arrow
    btn.setObjectName("ghostButton")
    btn.setToolTip("Reset to default")
    btn.setFixedSize(36, 36)
    btn.setStyleSheet(
        "font-size: 18px; padding: 0px; background: transparent; border: none;"
    )
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.clicked.connect(lambda: callback())
    return btn
