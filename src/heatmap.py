import numpy as np
import cv2
from scipy.ndimage import gaussian_filter


def generate_heatmap(centers: list, frame_shape: tuple) -> np.ndarray:
    """
    Generate a Gaussian heatmap from detection center points.

    Returns: heatmap as BGR numpy array (same size as frame)
    """
    h, w = frame_shape[:2]
    canvas = np.zeros((h, w), dtype=np.float32)

    for (cx, cy) in centers:
        if 0 <= cx < w and 0 <= cy < h:
            canvas[cy, cx] += 1.0

    canvas = gaussian_filter(canvas, sigma=30)

    if canvas.max() > 0:
        canvas = canvas / canvas.max()
    canvas = (canvas * 255).astype(np.uint8)

    heatmap_color = cv2.applyColorMap(canvas, cv2.COLORMAP_JET)
    return heatmap_color, canvas  # return raw canvas for contour detection


def detect_hot_zones(canvas: np.ndarray, frame_shape: tuple, threshold: int = 80) -> list:
    """
    Detect dense zones automatically using contour detection on the heatmap.

    Args:
        canvas    : raw grayscale heatmap (0-255)
        frame_shape : original frame shape
        threshold : intensity threshold to define a hot zone (0-255)

    Returns:
        list of contour polygons representing dense zones
    """
    _, binary = cv2.threshold(canvas, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter out tiny noise contours
    min_area = (frame_shape[0] * frame_shape[1]) * 0.005  # at least 0.5% of frame
    valid = [c for c in contours if cv2.contourArea(c) > min_area]

    return valid


def draw_hot_zones(frame: np.ndarray, contours: list) -> np.ndarray:
    """
    Draw detected hot zone contours on the frame.
    """
    output = frame.copy()
    for i, contour in enumerate(contours):
        cv2.drawContours(output, [contour], -1, (0, 0, 255), 2)
        # Label each zone
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(output, f"Zone {i+1}", (cx - 25, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return output


def overlay_heatmap(frame: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend heatmap onto original frame."""
    return cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
