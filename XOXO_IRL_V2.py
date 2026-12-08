import cv2
import numpy as np

cam = cv2.VideoCapture(2)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

width, height = 2100, 2970
points2 = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
DISPLAY_SCALE = 0.25  # the warped image is too large to show at full size

def order_points(pts):
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(d)],   # top-left: smallest x+y
                     pts[np.argmin(s)],   # top-right: smallest y-x
                     pts[np.argmax(d)],   # bottom-right: largest x+y
                     pts[np.argmax(s)]],  # bottom-left: largest y-x
                    dtype=np.float32)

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
        hull = cv2.convexHull(largest)
        cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

        # Find a 4-point approximation by increasing epsilon until it has 4 vertices
        peri = cv2.arcLength(hull, True)
        corners = None
        for eps in np.arange(0.01, 0.1, 0.005):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                corners = approx.reshape(4, 2).astype(np.float32)
                break
        if corners is None:  # fallback: minimum-area rotated rectangle
            corners = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)

        src = order_points(corners)
        tl, tr, br, bl = src
        cv2.polylines(display, [src.astype(np.int32)], True, (0, 255, 0), 2)

        # Must match the order of points2: TL, TR, BL, BR
        points1 = np.float32([tl, tr, bl, br])

        P = cv2.getPerspectiveTransform(points1, points2)
        warped = cv2.warpPerspective(frame, P, (width, height))

        gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        range_b = cv2.inRange(gray_warped, 100, 170)

        # Line parameters scaled up for the larger image
        lines = cv2.HoughLinesP(range_b, 1, np.pi / 180, 300,
                                minLineLength=500, maxLineGap=50)

        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                cv2.line(warped, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 8)

        cv2.imshow('Warped', cv2.resize(warped, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE))
        cv2.imshow('Lines mask', cv2.resize(range_b, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE))

    cv2.imshow('Mask', mask)
    cv2.imshow('Hull mask', hull_mask)
    cv2.imshow('Detected', display)

    if cv2.waitKey(5) == 27:  # Quit with escape key
        break

cam.release()
cv2.destroyAllWindows()