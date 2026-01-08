import numpy as np

def create_polygon_mask(height, width, polygon):
    """
    polygon: list of (x, y) points [(x1,y1), (x2,y2), ...]
    returns: mask (0/1) of shape (H, W)
    """
    mask = np.zeros((height, width), dtype=np.uint8)

    # Bounding box of polygon to speed up
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    xmin, xmax = max(min(xs), 0), min(max(xs), width - 1)
    ymin, ymax = max(min(ys), 0), min(max(ys), height - 1)

    for y in range(ymin, ymax + 1):
        for x in range(xmin, xmax + 1):

            # Ray casting algorithm
            inside = False
            j = len(polygon) - 1
            for i in range(len(polygon)):
                xi, yi = polygon[i]
                xj, yj = polygon[j]

                intersect = ((yi > y) != (yj > y)) and \
                            (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi)
                if intersect:
                    inside = not inside
                j = i

            if inside:
                mask[y, x] = 1

    return mask


def apply_roi_mask(img, mask):
    """
    img: binary or grayscale 2D array
    mask: 0/1 mask
    returns masked image
    """
    return img * mask
