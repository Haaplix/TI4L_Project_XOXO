import cv2
import numpy as np

# ---- Settings -------------------------------------------------------------
# Real paper size in mm (A4 landscape). Swap to 210 x 297 if the sheet is portrait.
PAPER_W_MM, PAPER_H_MM = 210, 297
SCALE = 2                                  # 1 mm -> 3 px
OUT_W, OUT_H = PAPER_W_MM * SCALE, PAPER_H_MM * SCALE   # 891 x 630

MIN_AREA_FRACTION = 0.05                   # ignore blobs smaller than 5% of the frame
JITTER_PX = 5                              # corner moves <= this many px -> keep the old corners
# ---------------------------------------------------------------------------

prev_src = None                            # last accepted corners

sharp_kernel = np.array([[0, -1, 0],
                         [-1, 5, -1],
                         [0, -1, 0]])


cam = cv2.VideoCapture(2)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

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


while True:
    ret, frame = cam.read()
    if not ret:
        break

    display = frame.copy()
    hull_mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    mask = cv2.inRange(blur, 205, 255)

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
                sharpened_wraped = cv2.filter2D(warped, -1, sharp_kernel, anchor=(-1, -1), delta=0, borderType=cv2.BORDER_DEFAULT)

                gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
                range_b = cv2.inRange(gray_warped, 100, 170)
                range_b = cv2.morphologyEx(range_b, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

                minLineLength = 100
                maxLineGap = 10
                lines = cv2.HoughLinesP(range_b, 1, np.pi / 180, 100,
                                        minLineLength=minLineLength,
                                        maxLineGap=maxLineGap)

                if lines is not None:
                    for x1, y1, x2, y2 in lines.reshape(-1, 4):
                        cv2.line(warped, (int(x1), int(y1)), (int(x2), int(y2)),
                                 (0, 255, 0), 4)

                cv2.imshow('Warped', warped)
                cv2.imshow('Sharpened warped', sharpened_wraped)
                cv2.imshow('Lines mask', range_b)

    cv2.imshow('Mask', mask)
    cv2.imshow('Hull mask', hull_mask)
    cv2.imshow('Detected', display)

    if cv2.waitKey(5) == 27:  # Quit with escape key
        break

cam.release()
cv2.destroyAllWindows()