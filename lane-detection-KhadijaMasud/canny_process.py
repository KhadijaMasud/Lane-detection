# canny/process_canny.py
import os
from PIL import Image
import numpy as np
from filters import calculate_filter_size, calculate_gradient, gaussian_filter
from convolve import convolve2d
from gradient import compute_magnitude_and_direction, quantize_directions
from nms import non_max_suppression
from hysteresis import hysteresis
from utils import save_uint8_image, to_grayscale
def scale_array_to_uint8(arr):
    mn = np.min(arr)
    mx = np.max(arr)
    if mx <= mn:
        return np.zeros_like(arr, dtype=np.uint8)
    return np.clip((arr - mn) * 255.0 / (mx - mn), 0, 255).astype(np.uint8)
def canny_edge_detector(img_path, out_folder, sigma=1.0, T=0.3, Tl=None, Th=None):
    """Process a single image and return edge image as np.array"""
    name = os.path.splitext(os.path.basename(img_path))[0]
    im = Image.open(img_path).convert('L')
    img = np.array(im).astype(np.float64)

    N, sHalf = calculate_filter_size(sigma, T)
    G = gaussian_filter(sHalf, sigma)
    smoothed = convolve2d(img, G)
   
    Gx, Gy, scale = calculate_gradient(sHalf, sigma)
    fx = convolve2d(smoothed, Gx)
    fy = convolve2d(smoothed, Gy)
   

    magnitude, angle = compute_magnitude_and_direction(fx, fy, scale)

    q = quantize_directions(angle)

    nms_img = non_max_suppression(magnitude, q)

    maxv = np.max(magnitude)
    if Th is None: Th = 0.2 * maxv
    if Tl is None: Tl = 0.1 * maxv
    edges = hysteresis(nms_img, Tl, Th)
    save_uint8_image(edges.astype(np.uint8) * 255,
                     os.path.join(out_folder, f"{name}_canny.png"))
    return edges


