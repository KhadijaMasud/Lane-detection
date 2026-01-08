# hough_and_group_lines.py
import numpy as np
import math

def hough_transform_manual(edge_img, rho_res=1, theta_res=1):
    """
    Manual Hough transform accumulator.
    edge_img: binary 0/1 edges
    """
    H, W = edge_img.shape
    diag_len = int(math.sqrt(H*H + W*W))

    rhos = np.arange(-diag_len, diag_len + 1, rho_res)
    thetas = np.deg2rad(np.arange(-90, 90, theta_res))

    accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.uint64)

    ys, xs = np.nonzero(edge_img)

    for x, y in zip(xs, ys):
        for ti, theta in enumerate(thetas):
            rho = int(round(x * np.cos(theta) + y * np.sin(theta)))
            acc_r = rho + diag_len
            accumulator[acc_r, ti] += 1

    return accumulator, rhos, thetas


def find_hough_peaks(accumulator, rhos, thetas, threshold_ratio=0.5, max_peaks=20):
    peaks = []
    max_vote = accumulator.max()
    threshold = max_vote * threshold_ratio

    for r in range(accumulator.shape[0]):
        for t in range(accumulator.shape[1]):
            if accumulator[r, t] >= threshold:
                peaks.append((rhos[r], thetas[t], accumulator[r, t]))

    peaks.sort(key=lambda x: x[2], reverse=True)
    return peaks[:max_peaks]


def convert_rho_theta_to_slope(rho, theta):
    """
    Convert Hough parameters to slope m and intercept b
    x*cos + y*sin = rho --> y = (-cos/sin)x + (rho/sin)
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    if abs(sin_t) < 1e-6:
        return None, None  # vertical line, no slope

    m = -cos_t / sin_t
    b = rho / sin_t
    return m, b


def group_lines(peaks):
    """
    Group detected peaks into left and right lanes using slope sign.
    """
    left_lines = []
    right_lines = []

    for rho, theta, votes in peaks:
        m, b = convert_rho_theta_to_slope(rho, theta)
        if m is None: 
            continue

        if m < 0:
            left_lines.append((m, b))
        else:
            right_lines.append((m, b))

    return left_lines, right_lines
