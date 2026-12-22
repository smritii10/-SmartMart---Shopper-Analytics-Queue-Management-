import cv2
import time
from collections import defaultdict
from ultralytics import YOLO

# ============================================================
# SHOPPER DWELL TIME ANALYTICS
# ============================================================

MODEL_PATH = "yolov8n.pt"

# 0 = laptop/webcam
# Replace with your IP camera/RTSP URL when needed.
CAMERA_SOURCE = 0

# Product/promotional display zones:
# (x1, y1, x2, y2)
ZONES = {
    "Product_A": (100, 150, 300, 400),
    "Promotion_A": (400, 150, 650, 400),
}

# ============================================================
# LOAD MODEL AND CAMERA
# ============================================================

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(CAMERA_SOURCE)

if not cap.isOpened():
    print("ERROR: Could not open camera.")
    exit()

# person_id -> {zone_name: entry_time}
entry_times = defaultdict(dict)

# person_id -> {zone_name: total completed dwell time}
dwell_times = defaultdict(lambda: defaultdict(float))

# People inside each zone in the previous frame
previous_inside = defaultdict(set)


# ============================================================
# FUNCTIONS
# ============================================================

def point_inside_zone(point, zone):
    """Return True if point is inside the rectangular zone."""
    x, y = point
    x1, y1, x2, y2 = zone
    return x1 <= x <= x2 and y1 <= y <= y2


def format_time(seconds):
    """Convert seconds into a readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"

    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes}m {seconds}s"


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    current_time = time.time()

    # YOLO detects and tracks people.
    # COCO class 0 = person.
    results = model.track(
        frame,
        persist=True,
        classes=[0],
        tracker="bytetrack.yaml",
        verbose=False
    )

    current_inside = defaultdict(set)

    # ========================================================
    # PROCESS DETECTED PEOPLE
    # ========================================================

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, person_id in zip(boxes, ids):

            x1, y1, x2, y2 = map(int, box)

            # Center of the person's bounding box
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            center = (center_x, center_y)

            # Draw person
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 255, 0),
                2
            )

            cv2.circle(
                frame,
                center,
                5,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                f"Person {person_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            # =================================================
            # CHECK PRODUCT/PROMOTION ZONES
            # =================================================

            for zone_name, zone in ZONES.items():

                zx1, zy1, zx2, zy2 = zone

                # Draw zone
                cv2.rectangle(
                    frame,
                    (zx1, zy1),
                    (zx2, zy2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    zone_name,
                    (zx1, zy1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                inside = point_inside_zone(center, zone)

                # =================================================
                # PERSON ENTERED ZONE
                # =================================================

                if inside:

                    current_inside[zone_name].add(person_id)

                    # First frame inside = start timer
                    if person_id not in previous_inside[zone_name]:

                        entry_times[person_id][zone_name] = current_time

                        print(
                            f"Person {person_id} entered {zone_name}"
                        )

                    # Current dwell time
                    start_time = entry_times[person_id].get(
                        zone_name,
                        current_time
                    )

                    current_dwell = current_time - start_time

                    # Show dwell time beside person
                    cv2.putText(
                        frame,
                        f"{zone_name}: {format_time(current_dwell)}",
                        (x1, y2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2
                    )

    # ========================================================
    # DETECT PEOPLE LEAVING ZONES
    # ========================================================

    for zone_name in ZONES:

        previous_people = previous_inside[zone_name]
        current_people = current_inside[zone_name]

        # People who were inside previously but are outside now
        left_people = previous_people - current_people

        for person_id in left_people:

            if zone_name in entry_times[person_id]:

                start_time = entry_times[person_id][zone_name]

                session_time = current_time - start_time

                # Add this visit to total dwell time
                dwell_times[person_id][zone_name] += session_time

                print(
                    f"Person {person_id} left {zone_name} "
                    f"after {session_time:.2f} seconds"
                )

                del entry_times[person_id][zone_name]

    previous_inside = current_inside

    # ========================================================
    # DISPLAY ANALYTICS
    # ========================================================

    cv2.putText(
        frame,
        "SHOPPER DWELL ANALYTICS",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    y_position = 60

    for person_id in dwell_times:

        for zone_name in dwell_times[person_id]:

            total_time = dwell_times[person_id][zone_name]

            # Include current active visit
            if zone_name in entry_times[person_id]:

                total_time += (
                    current_time -
                    entry_times[person_id][zone_name]
                )

            text = (
                f"Person {person_id} | "
                f"{zone_name} | "
                f"Dwell: {format_time(total_time)}"
            )

            cv2.putText(
                frame,
                text,
                (10, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            y_position += 25

    # ========================================================
    # SHOW VIDEO
    # ========================================================

    cv2.imshow(
        "Retail Shopper Dwell Time",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
