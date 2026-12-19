"""Portrait viewport and scrub controls for Gaussian Studio."""

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QWidget,
)

STYLE = """
QWidget {font-family: "Segoe UI"; color:#eceef1; font-size:14px; background-color:transparent;}
QMainWindow,QWidget#Main {background-color:#17191c;}
QWidget#Rail {background-color:#202327;border-left:1px solid #363a3f;}
QLabel#Title {font-size:20px;font-weight:600;}
QLabel#Meta {font-size:12px;color:#a2aab3;}
QLabel#Accent {font-size:12px; color:#a8efd0; font-weight:600;}
QLabel#Section {font-size:12px; color:#b7c0c9; font-weight:600; letter-spacing:1px;}
QLabel#Value {font-family:Consolas; color:#c8d3dd; font-size:13px;}
QFrame#Rule {background:#35393d;max-height:1px;min-height:1px;}
QPushButton,QComboBox {border:1px solid #3e444a; border-radius:5px; padding:5px 10px; min-height:19px; background:#282c31;}
QPushButton:hover,QComboBox:hover {background:#343a40; border:1px solid #5c646c;}
QPushButton:pressed {background:#40464b;}
QPushButton:checked {background:#34483f;color:#b9f5da;border-color:#536e60;}
QPushButton#Go {background:#a8efd0; color:#13251e; border-color:#a8efd0; font-weight:600;}
QPushButton#Go:hover {background:#c1ffe5;}
QPushButton:disabled,QComboBox:disabled,QLabel:disabled {color:#737981;}
QComboBox QAbstractItemView {background:#21252a; padding:5px; border:1px solid #454a50; selection-background-color:#405046;}
QToolTip {background:#282c31;border:1px solid #5c646c;color:white;}
QScrollArea {border:none;background:transparent;}
QScrollBar:vertical {background:transparent;width:8px;}
QScrollBar::handle:vertical {background:#494e54;min-height:32px;border-radius:4px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0px;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
"""


def label(title, style=""):
    o = QLabel(title)
    if style:
        o.setObjectName(style)
    return o


def button(title, fn=None, tip="", check=False):
    b = QPushButton(title)
    if fn:
        b.clicked.connect(fn)
    b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    b.setCheckable(check)
    b.setFocusPolicy(Qt.NoFocus)
    return b


def rule():
    b = QFrame()
    b.setObjectName("Rule")
    return b


def row(*items, gap=8):
    layout = QHBoxLayout()
    layout.setSpacing(gap)
    layout.setContentsMargins(0, 0, 0, 0)
    for i in items:
        if type(i) == int:
            layout.addStretch(i)
        elif isinstance(i, tuple):
            layout.addWidget(*i)
        else:
            layout.addWidget(i)
    return layout


class Scrubber(QSlider):
    def __init__(self, low, high, initial, large=False):
        super().__init__(Qt.Horizontal)
        self.setRange(low, high)
        self.setValue(initial)
        self.init = initial
        self.large = large
        self.setFixedHeight(26 if large else 23)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.anchor = initial
        self.dragging = False
        self.marks = []

    def location(self, v):
        f = (v - self.minimum()) / max(1, self.maximum() - self.minimum())
        return 7 + round(f * (self.width() - 14))

    def change(self, e):
        u = (e.position().x() - 7.0) / max(1, self.width() - 14.0)
        self.setValue(round(self.minimum() + u * (self.maximum() - self.minimum())))

    def mousePressEvent(self, e):
        if e.button() == Qt.RightButton:
            self.setValue(self.init)
        elif e.button() == Qt.LeftButton:
            self.dragging = True
            self.sliderPressed.emit()
            self.change(e)

    def mouseMoveEvent(self, e):
        if self.dragging:
            self.change(e)

    def mouseReleaseEvent(self, e):
        if self.dragging:
            self.change(e)
            self.dragging = False
            self.sliderReleased.emit()

    def wheelEvent(self, e):
        e.ignore()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y = self.height() // 2
        x = self.location(self.value())
        accent = QColor("#a8efd0" if self.isEnabled() else "#495357")
        p.setPen(QPen(QColor("#40454a"), 4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(7, y, self.width() - 7, y)
        p.setPen(QPen(accent, 4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(self.location(self.anchor), y, x, y)
        p.setPen(QPen(QColor("#adb2b6"), 1))
        if self.minimum() < self.anchor < self.maximum():
            p.drawLine(self.location(self.anchor), y - 4, self.location(self.anchor), y + 4)
        for j in self.marks:
            p.drawLine(self.location(j), y + 6, self.location(j), y + 9)
        p.setPen(Qt.NoPen)
        p.setBrush(accent if self.underMouse() or not self.isEnabled() else QColor("#e4ecec"))
        p.drawEllipse(QPoint(x, y), 6, 6)
        p.end()


class StageView(QWidget):
    rotate = Signal(float, float)
    dolly = Signal(float)
    recenter = Signal()

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)
        self.rendered = self.reference = self.residual = None
        self.blink_pair = False
        self.last = None
        self.info = "Loading the Gaussian field…"
        self.setMinimumSize(380, 285)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#26292e"))
        if self.rendered is None:
            p.setPen(QColor("#bec5cb"))
            p.drawText(self.rect().adjusted(16, 16, -16, -16), Qt.AlignCenter | Qt.TextWordWrap, self.info)
        else:
            imgs = [self.rendered] if self.reference is None else [self.reference, self.rendered]
            if self.residual is not None:
                imgs.append(self.residual)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            w = self.width() // len(imgs)
            h = self.height()
            n = min(w, h)
            for j, img in enumerate(imgs):
                if self.reference is not None:
                    n = min(n, h - 47)
                area = QRect(
                    j * w + (w - n) // 2, (h - n) // 2 + (20 if self.reference is not None else 0), n, n
                )
                p.drawImage(area, img)
                if self.reference is not None:
                    p.setPen(QColor("#cdd4d9"))
                    titles = (
                        ("Eyes open", "Current pose", "Difference ×6")
                        if self.blink_pair
                        else ("Source capture", "3D Gaussians", "Difference ×4")
                    )
                    p.drawText(QRect(j * w + 14, 12, w - 28, 25), Qt.AlignLeft | Qt.AlignVCenter, titles[j])
            if self.reference is not None:
                p.setPen(QColor("#44474d"))
                for cut in range(1, len(imgs)):
                    p.drawLine(cut * w, 0, cut * w, h)
        p.end()

    def wheelEvent(self, e):
        self.dolly.emit(e.angleDelta().y() / 120.0)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.last = e.position()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.last is None:
            return
        dx = e.position() - self.last
        self.last = e.position()
        self.rotate.emit(dx.x() * 0.32, dx.y() * 0.28)

    def mouseReleaseEvent(self, e):
        self.last = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, e):
        self.recenter.emit()
