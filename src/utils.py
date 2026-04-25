import cv2
import numpy as np


def draw_boxes(frame: np.ndarray, detections: list[dict], color: tuple = (255, 80, 80)) -> np.ndarray:
    """Draw bounding boxes on frame."""
    output = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        conf = det["confidence"]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return output


def draw_info(frame: np.ndarray, count: int, density: float, risk: dict) -> np.ndarray:
    """Draw count, density, and risk label on frame."""
    output = frame.copy()
    h, w = output.shape[:2]

    # Background bar
    cv2.rectangle(output, (0, 0), (w, 60), (0, 0, 0), -1)

    # Text
    cv2.putText(output, f"People: {count}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(output, f"Density: {density} p/m2", (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Risk badge
    risk_color_bgr = hex_to_bgr(risk["color"])
    cv2.putText(output, f"Risk: {risk['level']}", (w - 200, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, risk_color_bgr, 2)

    return output


def hex_to_bgr(hex_color: str) -> tuple:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return (b, g, r)


def resize_frame(frame: np.ndarray, max_width: int = 1280) -> np.ndarray:
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, int(h * scale)))
    return frame
