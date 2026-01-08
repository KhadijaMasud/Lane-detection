# lane_regression_and_draw.py
import numpy as np

def linear_regression(points):
    """
    points: list of (x,y)
    Return best-fit slope m and intercept b.
    """
    if len(points) == 0:
        return None, None

    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])

    m = np.sum((xs - xs.mean()) * (ys - ys.mean())) / np.sum((xs - xs.mean())**2)
    b = ys.mean() - m * xs.mean()
    return m, b


def collect_points_from_lines(lines, H):
    """
    Given lines in slope-intercept form (m,b),
    convert each one into two endpoints, collect all points.
    """
    points = []
    y1 = H  # bottom row
    y2 = int(H * 0.6)  # top ROI row

    for m, b in lines:
        x1 = int((y1 - b) / m)
        x2 = int((y2 - b) / m)
        points.append((x1, y1))
        points.append((x2, y2))

    return points


def draw_line_bresenham(img, x1, y1, x2, y2, color):
    dx = abs(x2 - x1)
    dy = -abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx + dy

    while True:
        if 0 <= x1 < img.shape[1] and 0 <= y1 < img.shape[0]:
            img[y1, x1] = color

        if x1 == x2 and y1 == y2:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x1 += sx
        if e2 <= dx:
            err += dx
            y1 += sy


def draw_lane(img, m, b, H, color):
    if m is None:
        return

    y1 = H
    y2 = int(H * 0.6)

    x1 = int((y1 - b) / m)
    x2 = int((y2 - b) / m)

    draw_line_bresenham(img, x1, y1, x2, y2, color)
