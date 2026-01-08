# Bscs23144
# Khadija Masood.
# Assignment 4

import os
import cv2
import numpy as np
from canny_process import canny_edge_detector
from roi import create_polygon_mask, apply_roi_mask
IMG_PATH = r"F:\cv\New folder\lane-detection-KhadijaMasud\images\test11.jpg"
OUT_DIR = r"./results_fin"
os.makedirs(OUT_DIR, exist_ok=True)
from hough import (
    hough_transform_manual, 
    find_hough_peaks,
    group_lines
)
from linear import (
    collect_points_from_lines,
    linear_regression,
    draw_lane
)
def save_debug_image(path, img):
    if img is None:
        return
    
    if img.dtype != np.uint8:
        arr = img.copy().astype(np.float32)
        # If float in 0..1 range, scale:
        if arr.max() <= 1.0:
            arr = (arr * 255.0).clip(0,255)
        arr = arr.astype(np.uint8)
    else:
        arr = img
    cv2.imwrite(path, arr)

def print_stats(name, arr):
    if arr is None:
        print(f"{name}: None")
        return
    vals = arr
    # compute unique only for small arrays to avoid slowdown; we show min/max and dtype
    try:
        unique = np.unique(vals) if vals.size < 200000 else None
        ucount = len(unique) if unique is not None else -1
    except Exception:
        ucount = -1
    print(f"{name}: shape={vals.shape}, dtype={vals.dtype}, min={vals.min()}, max={vals.max()}, unique_count={ucount}")

def filter_lane_colors_in_B(hsv_img, B=None):
    """
    hsv_img: HxWx3 (uint8, HSV as cv2 uses: H:0-179, S:0-255, V:0-255)
    B: optional initial binary image (0/1). If None, a ones mask is created.
    Returns: filtered B (0/1), and the combined_mask (0/255) image for visualization.
    """
    if B is None:
        B = np.ones((hsv_img.shape[0], hsv_img.shape[1]), dtype=np.uint8)

    # yellow range in OpenCV HSV (H:0-179)
    yellow_low = np.array([15, 70, 80], dtype=np.uint8)
    yellow_high = np.array([35, 255, 255], dtype=np.uint8)

    # white range: low saturation, high value
    white_low = np.array([0, 0, 200], dtype=np.uint8)
    white_high = np.array([179, 60, 255], dtype=np.uint8)

    yellow_mask = cv2.inRange(hsv_img, yellow_low, yellow_high)  # 0 or 255
    white_mask = cv2.inRange(hsv_img, white_low, white_high)     # 0 or 255

    combined_mask = cv2.bitwise_or(yellow_mask, white_mask)      # 0 or 255

    #B to zero where combined_mask == 0
    B_filtered = B.copy()
    B_filtered[combined_mask == 0] = 0
    return B_filtered, combined_mask

def main():
    img = cv2.imread(IMG_PATH)      # BGR
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {IMG_PATH}")

    save_debug_image(os.path.join(OUT_DIR, "01_original_bgr.jpg"), img)
    print_stats("Original (BGR)", img)

    # ---- Convert to HSV ----
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_visual = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    save_debug_image(os.path.join(OUT_DIR, "02_hsv_visual.jpg"), hsv_visual)
    save_debug_image(os.path.join(OUT_DIR, "03_hsv_V_channel.jpg"), hsv[:, :, 2])
    print_stats("HSV", hsv)

    # ---- Gaussian Blur ----
    hsv_blurred = cv2.GaussianBlur(
        hsv, (5,5), sigmaX=1.5, sigmaY=1.5,
        borderType=cv2.BORDER_REPLICATE
    )
    hsv_blurred_visual = cv2.cvtColor(hsv_blurred, cv2.COLOR_HSV2BGR)
    save_debug_image(os.path.join(OUT_DIR, "04_hsv_blurred_visual.jpg"), hsv_blurred_visual)
    save_debug_image(os.path.join(OUT_DIR, "05_hsv_blurred_V.jpg"), hsv_blurred[:, :, 2])
    print_stats("HSV blurred", hsv_blurred)

    # ---- Color Filtering ----
    B_init = np.ones((hsv.shape[0], hsv.shape[1]), dtype=np.uint8)
    B_filtered, combined_mask = filter_lane_colors_in_B(hsv_blurred, B_init)

    save_debug_image(os.path.join(OUT_DIR, "06_combined_mask_0-255.png"), combined_mask)
    save_debug_image(os.path.join(OUT_DIR, "07_B_filtered_0-255.png"), (B_filtered * 255).astype(np.uint8))
    print_stats("combined_mask (0/255)", combined_mask)
    print_stats("B_filtered (0/1)", B_filtered)

    # ---- Mask original image by color ----
    masked_color = cv2.bitwise_and(img, img, mask=combined_mask)
    save_debug_image(os.path.join(OUT_DIR, "08_masked_color.jpg"), masked_color)
    print_stats("masked_color", masked_color)

    masked_path = os.path.join(OUT_DIR, "10_masked_color_for_canny.png")
    save_debug_image(masked_path, masked_color)

    # ---- Manual Canny ----
    edges = canny_edge_detector(
        img_path=masked_path,
        out_folder=OUT_DIR,
        sigma=1.2
    )

    save_debug_image(os.path.join(OUT_DIR, "11_canny_edges_0-255.png"),
                     (edges * 255).astype(np.uint8))
    print_stats("Manual Canny Output", edges)

    # ---------------------------------------------------------
    # ROI
    # ---------------------------------------------------------
    H, W = edges.shape
    roi_polygon = [
    (0, H),               # bottom-left
    (int(0.4 * W), int(0.55 * H)),  
    (int(0.6 * W), int(0.55 * H)),
    (W, H)                # bottom-right
]
    roi_mask = create_polygon_mask(H, W, roi_polygon)
    roi_edges = apply_roi_mask(edges, roi_mask)

    save_debug_image(os.path.join(OUT_DIR, "12_roi_edges.png"),
                     (roi_edges * 255).astype(np.uint8))

    # ---------------------------------------------------------
    # Manual Hough Transform
    # ---------------------------------------------------------
    acc, rhos, thetas = hough_transform_manual(roi_edges)
    peaks = find_hough_peaks(acc, rhos, thetas, threshold_ratio=0.5)

    # Group by slope into left/right lanes
    left_lines, right_lines = group_lines(peaks)

    # ---------------------------------------------------------
    # Regression
    # ---------------------------------------------------------
    left_points = collect_points_from_lines(left_lines, H)
    right_points = collect_points_from_lines(right_lines, H)

    m_left, b_left = linear_regression(left_points)
    m_right, b_right = linear_regression(right_points)

    # ---------------------------------------------------------
    # Draw on original
    # ---------------------------------------------------------
    final = img.copy()

    draw_lane(final, m_left, b_left, H, (255, 0, 0))  # left lane - blue
    draw_lane(final, m_right, b_right, H, (0, 0, 255))  # right lane - red

    save_debug_image(os.path.join(OUT_DIR, "14_final_lane_lines_manual.jpg"), final)

    # ---------------------------------------------------------
    # Overlay mask visualization
    # ---------------------------------------------------------
    overlay = img.copy()
    overlay_mask = combined_mask.astype(bool)
    overlay[overlay_mask] = (0, 255, 0)
    save_debug_image(os.path.join(OUT_DIR, "09_overlay_kept_pixels_green.jpg"), overlay)

    total = img.size
    kept = np.count_nonzero(combined_mask)
    kept_B = np.count_nonzero(B_filtered)

    print("\n--- SUMMARY ---")
    print(f"Total pixels: {total}")
    print(f"Kept (HSV mask): {kept}")
    print(f"Kept B (binary mask): {kept_B}")
    print(f"Left slope: {m_left}, Right slope: {m_right}")
    print(f"Saved results in: {os.path.abspath(OUT_DIR)}")

if __name__ == "__main__":
    main()
