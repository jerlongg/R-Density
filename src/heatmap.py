import numpy as np
import cv2
from scipy.ndimage import gaussian_filter


def generate_heatmap(centers: list[tuple], frame_shape: tuple, alpha: float = 0.6) -> np.ndarray:
    """
    Generate a heatmap overlay from detection center points.

    Args:
        centers     : list of (x, y) center points
        frame_shape : (height, width, channels) of the original frame
        alpha       : transparency of heatmap overlay

    Returns:
        heatmap as numpy array (BGR, same size as frame)
    """
    h, w = frame_shape[:2]
    canvas = np.zeros((h, w), dtype=np.float32)

    for (cx, cy) in centers:
        if 0 <= cx < w and 0 <= cy < h:
            canvas[cy, cx] += 1.0

    # Gaussian blur to smooth hotspots
    canvas = gaussian_filter(canvas, sigma=30)

    # Normalize to 0-255
    if canvas.max() > 0:
        canvas = canvas / canvas.max()
    canvas = (canvas * 255).astype(np.uint8)

    # Apply colormap
    heatmap_color = cv2.applyColorMap(canvas, cv2.COLORMAP_JET)

    return heatmap_color


def overlay_heatmap(frame: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Blend heatmap onto original frame.
    """
    return cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
