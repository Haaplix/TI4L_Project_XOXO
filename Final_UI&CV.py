import sys
from collections import deque, Counter

import cv2
import numpy as np

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QRectF, QPointF
from PyQt6.QtGui import (QImage, QPixmap, QPainter, QPen, QColor, QFont,
                         QShortcut, QKeySequence)
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                             QVBoxLayout, QHBoxLayout, QSizePolicy, QPushButton)

# ---- Settings -------------------------------------------------------------
PAPER_W_MM, PAPER_H_MM = 297, 210
SCALE = 2
OUT_W, OUT_H = PAPER_W_MM * SCALE, PAPER_H_MM * SCALE
MIN_AREA_FRACTION = 0.05
JITTER_PX = 5
LOCK_FRAMES = 20          # stable frames AND grid samples needed before locking
CAMERA_INDEX = 2
# ---------------------------------------------------------------------------


# =========================================================================
#  Detection
# =========================================================================
def order_points(pts):
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -start, axis=0).astype(np.float32)


def split_clusters(items, gap=40):
    """items: list of (position, weight). Returns [(median_pos, total_weight)]."""
    items = sorted(items)
    groups, cur = [], [items[0]]
    for it in items[1:]:
        if it[0] - cur[-1][0] > gap:
            groups.append(cur)
            cur = [it]
        else:
            cur.append(it)
    groups.append(cur)
    return [(float(np.median([p for p, _ in g])), sum(w for _, w in g))
            for g in groups]


def find_grid(lines, margin=0.08):
    xs, ys = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length = np.hypot(x2 - x1, y2 - y1)
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if 75 < ang < 105 and margin * OUT_W < mx < (1 - margin) * OUT_W:
            xs.append((mx, length))
        elif (ang < 15 or ang > 165) and margin * OUT_H < my < (1 - margin) * OUT_H:
            ys.append((my, length))
    if not xs or not ys:
        return None

    def top2(cl):
        if len(cl) < 2:
            return None
        # strongest 2 clusters by total line length, then sorted by position
        best = sorted(sorted(cl, key=lambda c: -c[1])[:2])
        return best[0][0], best[1][0]

    cx, cy = top2(split_clusters(xs)), top2(split_clusters(ys))
    if cx is None or cy is None:
        return None
    # sanity: cells should be a reasonable size
    if cx[1] - cx[0] < 0.1 * OUT_W or cy[1] - cy[0] < 0.1 * OUT_H:
        return None
    return [cx[0], cx[1], cy[0], cy[1]]


def classify_cell(cell):
    if cv2.countNonZero(cell) < 0.08 * cell.size:
        return '.'
    h, w = cell.shape
    blur = cv2.GaussianBlur(cell, (7, 7), 0)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1,
                               minDist=min(h, w),
                               param1=100, param2=20,
                               minRadius=int(0.25 * min(h, w)),
                               maxRadius=int(0.7 * min(h, w)))
    return 'O' if circles is not None else 'X'


class BoardDetector:
    def __init__(self):
        self.dst = np.array([[0, 0], [OUT_W - 1, 0],
                             [OUT_W - 1, OUT_H - 1], [0, OUT_H - 1]],
                            dtype=np.float32)
        self.reset()

    def reset(self):
        """Forget the sheet and grid: detection starts over (recalibrate)."""
        self.history = [deque(maxlen=15) for _ in range(9)]
        self.prev_src = None
        self.grid = None
        self.stable = 0
        self.grid_samples = 0
        self.locked = False

    @property
    def lock_progress(self):
        if self.locked:
            return 100
        p = min(self.stable, self.grid_samples, LOCK_FRAMES)
        return int(100 * p / LOCK_FRAMES)

    def _find_sheet(self, frame):
        """Return the 4 ordered corners of the sheet, or None."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (11, 11), 0)
        _, mask = cv2.threshold(blur, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) <= MIN_AREA_FRACTION * frame.shape[0] * frame.shape[1]:
            return None

        hull = cv2.convexHull(largest)
        peri = cv2.arcLength(hull, True)
        for eps in np.arange(0.01, 0.1, 0.005):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                return order_points(approx.reshape(4, 2).astype(np.float32))
        return None

    def process(self, frame):
        """Returns (display_frame, warped_or_None, board_or_None).
        board is a 3x3 list of '.', 'X', 'O'."""
        display = frame.copy()

        # ---- 1. sheet corners: detect until stable, then stay locked -------
        if self.locked:
            src = self.prev_src
        else:
            new_src = self._find_sheet(frame)
            if new_src is None:
                self.stable = max(0, self.stable - 2)      # decay, don't wipe
                if self.prev_src is None:
                    return display, None, None
                src = self.prev_src
            else:
                if self.prev_src is None:
                    self.prev_src = new_src
                    self.stable = 0
                else:
                    d = np.max(np.linalg.norm(new_src - self.prev_src, axis=1))
                    if d > 3 * JITTER_PX:                  # real movement: start over
                        self.prev_src = new_src
                        self.stable = 0
                        self.grid = None
                        self.grid_samples = 0
                    else:                                  # small jitter: average it out
                        self.prev_src = (0.8 * self.prev_src + 0.2 * new_src).astype(np.float32)
                        if d <= JITTER_PX:
                            self.stable += 1
                        else:
                            self.stable = max(0, self.stable - 1)
                src = self.prev_src

        colour = (0, 255, 0) if self.locked else (0, 165, 255)   # green = locked
        cv2.polylines(display, [src.astype(np.int32)], True, colour, 2)
        for i, p in enumerate(src.astype(int)):
            cv2.circle(display, (int(p[0]), int(p[1])), 6, (0, 0, 255), -1)
            cv2.putText(display, str(i), (int(p[0]) + 8, int(p[1]) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # ---- 2. rectify the sheet ------------------------------------------
        M = cv2.getPerspectiveTransform(src, self.dst)
        warped = cv2.warpPerspective(frame, M, (OUT_W, OUT_H))
        gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        lines_mask = cv2.adaptiveThreshold(gray_warped, 255,
                                           cv2.ADAPTIVE_THRESH_MEAN_C,
                                           cv2.THRESH_BINARY_INV, 15, 10)
        lines_mask = cv2.morphologyEx(lines_mask, cv2.MORPH_OPEN,
                                      np.ones((3, 3), np.uint8))

        # ---- 3. grid: smooth over many frames, lock when both are stable ---
        if not self.locked:
            lines = cv2.HoughLinesP(lines_mask, 1, np.pi / 180, 100,
                                    minLineLength=100, maxLineGap=10)
            if lines is not None:
                g = find_grid(lines)
                if g is not None:
                    g = np.array(g, dtype=np.float32)
                    self.grid = g if self.grid is None else 0.8 * self.grid + 0.2 * g
                    self.grid_samples += 1
            if self.stable >= LOCK_FRAMES and self.grid_samples >= LOCK_FRAMES:
                self.locked = True

        if self.grid is None:
            return display, warped, None

        # ---- 4. classify the 9 cells ---------------------------------------
        x1, x2, y1, y2 = self.grid
        cw, ch = x2 - x1, y2 - y1
        xe = [x1 - cw, x1, x2, x2 + cw]
        ye = [y1 - ch, y1, y2, y2 + ch]
        m = 8
        board = [['.'] * 3 for _ in range(3)]

        for r in range(3):
            for c in range(3):
                if r == 0:
                    xa, xb = int(xe[c]), int(xe[c + 1])
                    ya, yb = int(ye[r]) - 20, int(ye[r + 1]) - m
                elif r == 1:
                    xa, xb = int(xe[c]) + m, int(xe[c + 1]) - m
                    ya, yb = int(ye[r]) + m, int(ye[r + 1]) - m
                else:
                    xa, xb = int(xe[c]), int(xe[c + 1])
                    ya, yb = int(ye[r]) + 20, int(ye[r + 1]) + 20
                xa, ya = max(xa, 0), max(ya, 0)

                cell = lines_mask[ya:yb, xa:xb]
                if cell.size == 0:
                    continue
                i = r * 3 + c
                self.history[i].append(classify_cell(cell))
                label = Counter(self.history[i]).most_common(1)[0][0]
                board[r][c] = label
                cv2.rectangle(warped, (xa, ya), (xb, yb), (255, 0, 0), 1)

        return display, warped, board


# =========================================================================
#  Camera thread
# =========================================================================
def bgr_to_qimage(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class CameraWorker(QThread):
    frame_ready = pyqtSignal(QImage)  # type: ignore
    warped_ready = pyqtSignal(QImage)  # type: ignore
    board_ready = pyqtSignal(list)  # type: ignore
    lock_progress = pyqtSignal(int)  # type: ignore
    error = pyqtSignal(str)  # type: ignore

    def __init__(self):
        super().__init__()
        self._running = True
        self._reset_requested = False

    def run(self):
        cam = cv2.VideoCapture(CAMERA_INDEX)
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        if not cam.isOpened():
            self.error.emit("Could not open the camera")
            return

        detector = BoardDetector()
        while self._running:
            if self._reset_requested:
                detector.reset()
                self._reset_requested = False
            ret, frame = cam.read()
            if not ret:
                self.error.emit("Failed to grab frame")
                break
            display, warped, board = detector.process(frame)
            self.lock_progress.emit(detector.lock_progress)
            self.frame_ready.emit(bgr_to_qimage(display))
            if warped is not None:
                self.warped_ready.emit(bgr_to_qimage(warped))
            if board is not None:
                self.board_ready.emit(board)
        cam.release()

    def request_recalibrate(self):
        self._reset_requested = True

    def stop(self):
        self._running = False
        self.wait()


# =========================================================================
#  Game logic helpers
# =========================================================================
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),
         (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6)]


def analyse(board):
    """Returns (status_text, winner or None, winning_line or None)."""
    flat = [v for row in board for v in row]
    nx, no = flat.count('X'), flat.count('O')

    for a, b, c in LINES:
        if flat[a] != '.' and flat[a] == flat[b] == flat[c]:
            return f"{flat[a]} wins!", flat[a], (a, b, c)

    if '.' not in flat:
        return "Draw", None, None
    return f"{'X' if nx == no else 'O'} to play", None, None


# =========================================================================
#  Board widget (custom painted)
# =========================================================================
class BoardWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.board = [['.'] * 3 for _ in range(3)]
        self.win_line = None
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)

    def set_board(self, board, win_line=None):
        if board != self.board or win_line != self.win_line:
            self.board = [row[:] for row in board]
            self.win_line = win_line
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        side = min(self.width(), self.height()) - 30
        ox = (self.width() - side) / 2
        oy = (self.height() - side) / 2
        cell = side / 3

        # grid lines
        grid_pen = QPen(QColor("#5a6270"), max(3, side * 0.012))
        grid_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(grid_pen)
        for i in (1, 2):
            p.drawLine(QPointF(ox + i * cell, oy + 8),
                       QPointF(ox + i * cell, oy + side - 8))
            p.drawLine(QPointF(ox + 8, oy + i * cell),
                       QPointF(ox + side - 8, oy + i * cell))

        # marks
        pad = cell * 0.24
        mark_w = max(4, side * 0.028)
        x_pen = QPen(QColor("#ff6b6b"), mark_w)
        x_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        o_pen = QPen(QColor("#4dabf7"), mark_w)

        for r in range(3):
            for c in range(3):
                v = self.board[r][c]
                rect = QRectF(ox + c * cell + pad, oy + r * cell + pad,
                              cell - 2 * pad, cell - 2 * pad)
                if v == 'X':
                    p.setPen(x_pen)
                    p.drawLine(rect.topLeft(), rect.bottomRight())
                    p.drawLine(rect.topRight(), rect.bottomLeft())
                elif v == 'O':
                    p.setPen(o_pen)
                    p.drawEllipse(rect)

        # winning line
        if self.win_line:
            def centre(i):
                return QPointF(ox + (i % 3 + 0.5) * cell,
                               oy + (i // 3 + 0.5) * cell)
            win_pen = QPen(QColor("#ffd43b"), mark_w * 1.3)
            win_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(win_pen)
            p.drawLine(centre(self.win_line[0]), centre(self.win_line[2]))


# =========================================================================
#  Main window
# =========================================================================
class ImageLabel(QLabel):
    """Label that scales its pixmap to fit without forcing the window to grow."""
    def __init__(self, text=""):
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(200, 150)
        self._pix = None

    def set_image(self, img):
        self._pix = QPixmap.fromImage(img)
        self._rescale()

    def _rescale(self):
        if self._pix:
            self.setPixmap(self._pix.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._rescale()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tic-Tac-Toe Live")
        self.resize(1200, 650)

        self.camera_view = ImageLabel("Waiting for camera...")
        self.warped_view = ImageLabel("Looking for the sheet...")
        self.board_widget = BoardWidget()
        self.status = QLabel("Waiting for board...")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        status_font = QFont()
        status_font.setPointSize(18)
        status_font.setBold(True)
        self.status.setFont(status_font)

        self.calib_label = QLabel("Calibrating... 0%")
        self.recal_btn = QPushButton("Recalibrate (R)")
        self.recal_btn.clicked.connect(self.recalibrate)
        QShortcut(QKeySequence("R"), self, activated=self.recalibrate)  # type: ignore

        cam_header = QHBoxLayout()
        cam_header.addWidget(self._title("Camera"))
        cam_header.addStretch()
        cam_header.addWidget(self.calib_label)
        cam_header.addWidget(self.recal_btn)

        # left column: camera + warped
        left = QVBoxLayout()
        left.addLayout(cam_header)
        left.addWidget(self.camera_view, 3)
        left.addWidget(self._title("Rectified sheet"))
        left.addWidget(self.warped_view, 2)

        # right column: board + status
        right = QVBoxLayout()
        right.addWidget(self._title("Detected board"))
        right.addWidget(self.board_widget, 1)
        right.addWidget(self.status)

        root = QHBoxLayout()
        root.addLayout(left, 1)
        root.addLayout(right, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        self.setStyleSheet("""
            QMainWindow, QWidget { background: #1c1f26; color: #e9ecef; }
            QLabel { color: #e9ecef; }
            QPushButton { background: #343a40; border: 1px solid #495057;
                          border-radius: 6px; padding: 5px 12px; }
            QPushButton:hover { background: #495057; }
        """)

        # worker
        self.worker = CameraWorker()
        self.worker.frame_ready.connect(self.camera_view.set_image)
        self.worker.warped_ready.connect(self.warped_view.set_image)
        self.worker.board_ready.connect(self.on_board)
        self.worker.lock_progress.connect(self.on_lock_progress)
        self.worker.error.connect(lambda msg: self.status.setText(msg))
        self.worker.start()

    @staticmethod
    def _title(text):
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #868e96; font-size: 12px; font-weight: 600;")
        return lbl

    def on_lock_progress(self, pct):
        if pct >= 100:
            self.calib_label.setText("Sheet locked")
            self.calib_label.setStyleSheet("color: #51cf66;")
        else:
            self.calib_label.setText(f"Calibrating... {pct}%")
            self.calib_label.setStyleSheet("color: #ffa94d;")

    def recalibrate(self):
        self.worker.request_recalibrate()

    def on_board(self, board):
        text, _, win_line = analyse(board)
        self.board_widget.set_board(board, win_line)
        self.status.setText(text)

    def closeEvent(self, e):
        self.worker.stop()
        super().closeEvent(e)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
