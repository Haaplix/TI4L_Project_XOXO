import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

img = mpimg.imread("xoxo_sheet.jpg")
if img.dtype != np.uint8:                      # imread may return floats for PNGs
    img = (img * 255).astype(np.uint8)

gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
blur = cv2.GaussianBlur(gray, (11, 11), 0)
mask = cv2.inRange(blur, 205, 255)

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
largest = max(contours, key=cv2.contourArea)
hull = cv2.convexHull(largest)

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

def order_points(pts):
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)],   # top-left: smallest x+y
                     pts[np.argmin(d)],   # top-right: smallest y-x
                     pts[np.argmax(s)],   # bottom-right: largest x+y
                     pts[np.argmax(d)]],  # bottom-left: largest y-x
                    dtype=np.float32)

src = order_points(corners)
tl, tr, br, bl = src

# Output size from the longest edges (or hardcode e.g. 2100x2970 for A4)
w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

M = cv2.getPerspectiveTransform(src, dst)
warped = cv2.warpPerspective(img, M, (w, h))

gray_warped = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)

range_b = cv2.inRange(gray_warped, 100, 170)

minLineLength = 100
maxLineGap = 10
lines = cv2.HoughLinesP(range_b,1,np.pi/180,100,minLineLength,maxLineGap)

if lines is not None:
    for x1,y1,x2,y2 in lines:
        cv2.line(warped,(x1,y1),(x2,y2),(0,255,0),4)
plt.imshow(warped, cmap='gray')
plt.show()