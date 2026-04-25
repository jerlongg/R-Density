from ultralytics import YOLO
import numpy as np


class Detector:
    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.5):
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run detection on a single frame.
        Returns list of dicts: {box, confidence, center}
        """
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)[0]
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            detections.append({
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": round(conf, 3),
                "center": (int(cx), int(cy)),
            })

        return detections
