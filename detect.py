import os
import cv2
import pandas as pd
from datetime import datetime
from ultralytics import YOLO


class PotholeDetector:
    def __init__(self, model_path="yolo11n.pt", conf=0.35):
        self.model = YOLO(model_path)
        self.conf = conf
        self.seen_ids = set()
        self.high_severity_ids = set()
        self.logs = []
        os.makedirs("outputs/snapshots", exist_ok=True)
        self.csv_path = "outputs/pothole_log.csv"

    def get_severity(self, box_area, frame_area):
        ratio = box_area / frame_area
        if ratio >= 0.05:
            return "High", (0, 0, 255)
        elif ratio >= 0.02:
            return "Medium", (0, 200, 255)
        else:
            return "Low", (0, 255, 0)

    def process_frame(self, frame):
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w
        results = self.model.track(frame, persist=True, conf=self.conf, verbose=False)
        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf_score = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else -1
                box_area = (x2 - x1) * (y2 - y1)
                severity, color = self.get_severity(box_area, frame_area)

                label = f"ID:{track_id} | {severity} ({conf_score:.2f})"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if track_id != -1 and track_id not in self.seen_ids:
                    self.seen_ids.add(track_id)
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    if severity == "High":
                        self.high_severity_ids.add(track_id)
                        cv2.imwrite(f"outputs/snapshots/pothole_{track_id}.jpg", frame)
                    self.logs.append({
                        "Timestamp": timestamp,
                        "Pothole_ID": track_id,
                        "Severity": severity,
                        "Confidence": round(conf_score, 2),
                        "Area_px": box_area,
                    })
                    pd.DataFrame(self.logs).to_csv(self.csv_path, index=False)

        return frame, len(self.seen_ids), len(self.high_severity_ids)
