"""Transparent, click-through, always-on-top caption bar at the bottom of the screen."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QWidget

FINAL_COLOR = QColor(255, 255, 255)
PENDING_COLOR = QColor(200, 200, 200)
BG_COLOR = QColor(0, 0, 0, 170)


def make_icon(size: int) -> QPixmap:
    """The "CC" badge used for the tray and the desktop shortcut."""
    pm = QPixmap(size, size)
    pm.fill(QColor(0, 0, 0, 0))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(30, 30, 30))
    p.setPen(QColor(255, 255, 255))
    p.drawRoundedRect(QRectF(size * 0.03, size * 0.16, size * 0.94, size * 0.68), size * 0.12, size * 0.12)
    font = QFont("Arial")
    font.setPixelSize(int(size * 0.42))
    font.setBold(True)
    p.setFont(font)
    p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "CC")
    p.end()
    return pm


class CaptionOverlay(QWidget):
    def __init__(self, font_size: int = 26, lines: int = 2, margin: int = 60, position: str = "bottom"):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.lines = lines
        self.margin = margin
        self.position = position
        self.final = ""
        self.pending = ""
        self.set_font_size(font_size)

    def set_font_size(self, size: int) -> None:
        self.font_ = QFont()
        self.font_.setFamilies(["Segoe UI", "Helvetica Neue", "Arial"])
        self.font_.setPointSize(max(10, size))
        self.font_.setWeight(QFont.Weight.DemiBold)
        self._relayout()

    def font_size(self) -> int:
        return self.font_.pointSize()

    def _relayout(self) -> None:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        fm = QFontMetrics(self.font_)
        w = int(screen.width() * 0.85)
        h = fm.lineSpacing() * self.lines + 24
        x = screen.x() + (screen.width() - w) // 2
        y = screen.y() + self.margin if self.position == "top" else screen.bottom() - h - self.margin
        self.setGeometry(x, y, w, h)
        self.update()

    def set_text(self, final: str, pending: str) -> None:
        self.final, self.pending = final, pending
        self.update()

    def _wrap(self, fm: QFontMetrics) -> list[list[tuple[str, bool]]]:
        words = [(w, False) for w in self.final.split()] + [(w, True) for w in self.pending.split()]
        max_w = self.width() - 40
        space = fm.horizontalAdvance(" ")
        lines: list[list[tuple[str, bool]]] = []
        cur: list[tuple[str, bool]] = []
        cur_w = 0
        for word, pend in words:
            ww = fm.horizontalAdvance(word)
            if cur and cur_w + space + ww > max_w:
                lines.append(cur)
                cur, cur_w = [], 0
            cur_w += (space if cur else 0) + ww
            cur.append((word, pend))
        if cur:
            lines.append(cur)
        return lines[-self.lines :]

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(self.font_)
        fm = QFontMetrics(self.font_)
        lines = self._wrap(fm)
        if not lines:
            return
        space = fm.horizontalAdvance(" ")
        widths = [sum(fm.horizontalAdvance(w) for w, _ in ln) + space * (len(ln) - 1) for ln in lines]
        lh = fm.lineSpacing()
        top = self.height() - 12 - lh * len(lines)
        box_w = max(widths) + 32
        bg = QPainterPath()
        bg.addRoundedRect(QRectF((self.width() - box_w) / 2, top - 6, box_w, lh * len(lines) + 12), 10, 10)
        p.fillPath(bg, BG_COLOR)
        for i, (ln, lw) in enumerate(zip(lines, widths)):
            x = (self.width() - lw) / 2
            y = top + i * lh + fm.ascent()
            for word, pend in ln:
                p.setPen(PENDING_COLOR if pend else FINAL_COLOR)
                p.drawText(int(x), int(y), word)
                x += fm.horizontalAdvance(word) + space
