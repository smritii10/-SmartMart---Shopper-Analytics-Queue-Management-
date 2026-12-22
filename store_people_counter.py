"""
Store Entry/Exit People Counter
================================
Detects people in a video (file or live camera), tracks them across frames,
and counts how many crossed a virtual "doorway line" going IN vs OUT.

How it works
------------
1. YOLOv8 (Ultralytics) detects 'person' bounding boxes in each frame.
2. A lightweight centroid tracker assigns a persistent ID to each person
   across frames (so the same person isn't double-counted).
3. A horizontal (or vertical) counting line is drawn across the doorway.
   When a tracked person's centroid crosses the line:
     - moving downward (or in the configured direction) -> counted as ENTER
     - moving upward (opposite direction)                -> counted as EXIT

Setup
-----
    pip install ultralytics opencv-python numpy

Usage
-----
    python store_people_counter.py --source 0                  # webcam
    python store_people_counter.py --source store_video.mp4    # video file
    python store_people_counter.py --source store_video.mp4 --line_pos 0.5 --orientation horizontal

Press 'q' to quit the display window.
"""

import argparse
import time
from collections import OrderedDict

import cv2
import numpy as np
from ultralytics import YOLO


# --------------------------------------------------------------------------
# Centroid Tracker: assigns stable IDs to detections across frames
# --------------------------------------------------------------------------
class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=80):
        self.next_object_id = 0
        self.objects = OrderedDict()        # object_id -> centroid (x, y)
        self.disappeared = OrderedDict()    # object_id -> frames since last seen
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, input_centroids):
        if len(input_centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = np.linalg.norm(
                np.array(object_centroids)[:, np.newaxis] - np.array(input_centroids),
                axis=2,
            )

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols

            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in unused_cols:
                self.register(input_centroids[col])

        return self.objects


# --------------------------------------------------------------------------
# Main counter application
# --------------------------------------------------------------------------
class StorePeopleCounter:
    def __init__(self, model_path="yolov8n.pt", line_pos=0.5, orientation="horizontal",
                 conf_thresh=0.4, max_disappeared=30, max_distance=80):
        self.model = YOLO(model_path)
        self.tracker = CentroidTracker(max_disappeared, max_distance)
        self.line_pos = line_pos          # fraction of frame height/width (0-1)
        self.orientation = orientation    # 'horizontal' or 'vertical' line
        self.conf_thresh = conf_thresh

        self.enter_count = 0
        self.exit_count = 0

        # Track each object's recent centroid history to determine crossing direction
        self.track_history = {}   # object_id -> list of centroids
        self.counted_ids = set()  # object_ids already counted for a crossing

    def _detect_people(self, frame):
        results = self.model(frame, classes=[0], conf=self.conf_thresh, verbose=False)  # class 0 = person
        centroids = []
        boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                centroids.append((cx, cy))
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
        return centroids, boxes

    def _check_line_crossing(self, object_id, centroid, line_coord):
        self.track_history.setdefault(object_id, []).append(centroid)
        history = self.track_history[object_id][-10:]  # keep last 10 positions
        self.track_history[object_id] = history

        if len(history) < 2 or object_id in self.counted_ids:
            return None

        if self.orientation == "horizontal":
            prev_pos = history[-2][1]
            curr_pos = history[-1][1]
        else:
            prev_pos = history[-2][0]
            curr_pos = history[-1][0]

        if prev_pos < line_coord <= curr_pos:
            self.counted_ids.add(object_id)
            return "enter"   # crossed from above/left to below/right -> entering
        elif prev_pos > line_coord >= curr_pos:
            self.counted_ids.add(object_id)
            return "exit"    # crossed from below/right to above/left -> exiting
        return None

    def run(self, source):
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        fps_time = time.time()
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            line_coord = int(h * self.line_pos) if self.orientation == "horizontal" else int(w * self.line_pos)

            centroids, boxes = self._detect_people(frame)
            objects = self.tracker.update(centroids)

            # Match tracked object IDs back to their bounding boxes (for drawing)
            for object_id, centroid in objects.items():
                event = self._check_line_crossing(object_id, centroid, line_coord)
                if event == "enter":
                    self.enter_count += 1
                elif event == "exit":
                    self.exit_count += 1

                cv2.circle(frame, centroid, 4, (0, 255, 255), -1)
                cv2.putText(frame, f"ID {object_id}", (centroid[0] - 10, centroid[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            for (x1, y1, x2, y2) in boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)

            # Draw counting line
            if self.orientation == "horizontal":
                cv2.line(frame, (0, line_coord), (w, line_coord), (255, 0, 0), 2)
            else:
                cv2.line(frame, (line_coord, 0), (line_coord, h), (255, 0, 0), 2)

            # Overlay counts
            cv2.rectangle(frame, (0, 0), (250, 90), (0, 0, 0), -1)
            cv2.putText(frame, f"IN:  {self.enter_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"OUT: {self.exit_count}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(frame, f"Inside: {max(self.enter_count - self.exit_count, 0)}", (10, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            frame_count += 1
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_time)
                fps_time = time.time()
                cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Store People Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

        print(f"\nFinal Results — Entered: {self.enter_count} | Exited: {self.exit_count} "
              f"| Currently inside (est.): {max(self.enter_count - self.exit_count, 0)}")


def main():
    parser = argparse.ArgumentParser(description="Store entry/exit people counter")
    parser.add_argument("--source", default="0", help="Video file path or camera index (default: 0)")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model weights (default: yolov8n.pt)")
    parser.add_argument("--line_pos", type=float, default=0.5,
                         help="Position of counting line as fraction of frame (0-1), default 0.5")
    parser.add_argument("--orientation", choices=["horizontal", "vertical"], default="horizontal",
                         help="Orientation of the counting line")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    args = parser.parse_args()

    counter = StorePeopleCounter(
        model_path=args.model,
        line_pos=args.line_pos,
        orientation=args.orientation,
        conf_thresh=args.conf,
    )
    counter.run(args.source)


if __name__ == "__main__":
    main()
