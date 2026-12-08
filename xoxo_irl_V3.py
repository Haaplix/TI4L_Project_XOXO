import cv2
import numpy as np

from collections import deque, Counter

history = [deque(maxlen=15) for _ in range(9)] 

# ---- Settings -------------------------------------------------------------
# Real paper size in mm (A4 landscape). Swap to 210 x 297 if the sheet is portrait.
PAPER_W_MM, PAPER_H_MM = 210, 297
SCALE = 2                                  # 1 mm -> 3 px
OUT_W, OUT_H = PAPER_W_MM * SCALE, PAPER_H_MM * SCALE   # 891 x 630

MIN_AREA_FRACTION = 0.05                   # ignore blobs smaller than 5% of the frame
JITTER_PX = 5                              # corner moves <= this many px -> keep the old corners
# ---------------------------------------------------------------------------

prev_src = None                            # last accepted corners

grid = None                                  # [x1, x2, y1, y2] of the detected grid

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

cv2.namedWindow('Warped', cv2.WINDOW_NORMAL)   # resizable window
cv2.resizeWindow('Warped', OUT_W, OUT_H)

# Fixed destination rectangle: the same for every frame
dst = np.array([[0, 0],
                [OUT_W - 1, 0],
                [OUT_W - 1, OUT_H - 1],
                [0, OUT_H - 1]], dtype=np.float32)


def order_points(pts):
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]              # clockwise in image coordinates
    start = np.argmin(pts.sum(axis=1))      # top-left-ish point first
    return np.roll(pts, -start, axis=0).astype(np.float32)


def split_clusters(vals, gap=40):
    """Group sorted 1D values; return the median of each group."""
    vals = sorted(vals)
    groups, cur = [], [vals[0]]
    for v in vals[1:]:
        if v - cur[-1] > gap:
            groups.append(cur); cur = [v]
        else:
            cur.append(v)
    groups.append(cur)
    return [float(np.median(g)) for g in groups]

def find_grid(lines):
    """Return [x1, x2, y1, y2] from near-vertical / near-horizontal segments."""
    xs, ys = [], []

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) #! On trouge a et b (équation de la droite) et on calcule l'angle entre les deux droites
        if 75 < ang < 105:                  # vertical
            xs.append((x1 + x2) / 2)
        elif ang < 15 or ang > 165:         # horizontal
            ys.append((y1 + y2) / 2)
    if not xs or not ys:
        return None
    cx, cy = split_clusters(xs), split_clusters(ys)
    if len(cx) != 2 or len(cy) != 2:
        return None
    return cx + cy


def classify_cell(cell):
    """cell: binary ink image. Returns '.', 'X' or 'O'."""
    
    if cv2.countNonZero(cell) < 0.08 * cell.size:
        return '.'

   
    h, w = cell.shape
    blur = cv2.GaussianBlur(cell, (7, 7), 0)          # smooth jagged binary edges
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1,
                               minDist=min(h, w),     # at most one circle per cell
                               param1=100, param2=20,
                               minRadius=int(0.25 * min(h, w)),
                               maxRadius=int(0.7 * min(h, w)))
    if circles is not None:
        return 'O'

    return 'X'



while True:
    ret, frame = cam.read()
    if not ret:
        print("Failed to grab frame")
        break

    display = frame.copy()
    hull_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)

        if cv2.contourArea(largest) > MIN_AREA_FRACTION * frame.shape[0] * frame.shape[1]:
            hull = cv2.convexHull(largest)
            cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

            # Find a 4-point approximation by increasing epsilon until it has 4 vertices
            peri = cv2.arcLength(hull, True)
            corners = None
            for eps in np.arange(0.01, 0.1, 0.005):
                approx = cv2.approxPolyDP(hull, eps * peri, True) # type: ignore
                if len(approx) == 4:
                    corners = approx.reshape(4, 2).astype(np.float32)
                    break

            # No clean quad found -> skip warping this frame (minAreaRect ignores perspective)
            if corners is not None:
                new_src = order_points(corners)

                # Only accept the new corners if at least one moved more than JITTER_PX
                if prev_src is None or \
                        np.max(np.linalg.norm(new_src - prev_src, axis=1)) > JITTER_PX:
                    prev_src = new_src
                src = prev_src

                # Draw the detected quad with numbered corners (0=TL, 1=TR, 2=BR, 3=BL)
                cv2.polylines(display, [src.astype(np.int32)], True, (0, 255, 0), 2)
                for i, p in enumerate(src.astype(int)):
                    cv2.circle(display, tuple(int(v) for v in p), 6, (0, 0, 255), -1)
                    cv2.putText(display, str(i), (int(p[0]) + 8, int(p[1]) + 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Warp to the fixed, real-proportion output size
                M = cv2.getPerspectiveTransform(src, dst)
                warped = cv2.warpPerspective(frame, M, (OUT_W, OUT_H))
                

                gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
                lines_mask = cv2.adaptiveThreshold(gray_warped, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
                lines_mask = cv2.morphologyEx(lines_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

                minLineLength = 100
                maxLineGap = 10
                lines = cv2.HoughLinesP(lines_mask, 1, np.pi / 180, 100,
                                        minLineLength=minLineLength,
                                        maxLineGap=maxLineGap)

                if lines is not None:
                    g = find_grid(lines)                  # new measurement for this frame
                    # print("Grid:", g)

                    if g is not None:
                        g = np.array(g, dtype=np.float32)
                        grid = g if grid is None else 0.8 * grid + 0.2 * g

                if grid is not None:
                    x1, x2, y1, y2 = grid
                    cw, ch = x2 - x1, y2 - y1               # center-cell size, reused for the outer cells
                    xe = [x1 - cw, x1, x2, x2 + cw]
                    ye = [y1 - ch, y1, y2, y2 + ch]
                    m = 8
                    board = [[None] * 3 for _ in range(3)]
                    for r in range(3):
                        for c in range(3):
                            if r == 0:
                                xa, xb = int(xe[c]) , int(xe[c + 1])
                                ya, yb = int(ye[r]) - 20, int(ye[r + 1]) - m 
                                xa, ya = max(xa, 0), max(ya, 0)
                            if r == 1:
                                xa, xb = int(xe[c]) + m, int(xe[c + 1]) - m
                                ya, yb = int(ye[r]) + m, int(ye[r + 1]) - m
                                xa, ya = max(xa, 0), max(ya, 0)
                            if r == 2:
                                xa, xb = int(xe[c]) , int(xe[c + 1]) 
                                ya, yb = int(ye[r]) + 20, int(ye[r + 1])+20
                                xa, ya = max(xa, 0), max(ya, 0)
                            cell = lines_mask[ya:yb, xa:xb]
                            if cell.size == 0:
                                continue
                            i = r * 3 + c

                            # cell_label, circles = classify_cell(cell)
                            history[i].append(classify_cell(cell))
                            label = Counter(history[i]).most_common(1)[0][0]   # majority vote
                            board[r][c] = label
                            cv2.rectangle(warped, (xa, ya), (xb, yb), (255, 0, 0), 1)

                            # if circles is not None:
                            #     for jx, jy, jr in circles[0]:
                            #         cv2.circle(warped, (xa + jx, ya + jy), jr, (0, 255, 0), 2)
                            #         cv2.circle(warped, (xa + jx, ya + jy), 2, (0, 255, 255), 3)
                            
                            if label != '.':
                                cv2.putText(warped, label, (xa + 5, ya + 35),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    print("Board:", board)

                
                cv2.imshow("Warped", warped)
                cv2.imshow("Gray Warped", gray_warped)
                cv2.imshow("Lines mask", lines_mask)
                # cv2.imshow("Circles", warped)

    cv2.imshow("Mask", mask)
    cv2.imshow("Hull mask", hull_mask)
    cv2.imshow("Detected", display)

    if cv2.waitKey(5) == 27:  # Quit with escape key
        break

cam.release()
cv2.destroyAllWindows()