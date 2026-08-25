import cv2
import os
import random
from ultralytics import YOLO
from utils import log_detection
from urgency_scoring import get_urgency_score
from safe_zone import find_safe_zone_heuristic

model = YOLO('yolov8n.pt')

test_images_dir = '../data/datasets/human-detection-in-floods/test/images'
output_dir = '../data/detections/annotated_images'
os.makedirs(output_dir, exist_ok=True)

image_files = [f for f in os.listdir(test_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if not image_files:
    print(f"No images found in {test_images_dir}. Check your dataset download path.")

zone_counter = 0

for img_name in image_files:
    img_path = os.path.join(test_images_dir, img_name)
    frame = cv2.imread(img_path)

    if frame is None:
        print(f"Could not read {img_path}, skipping.")
        continue

    # Simulate one base GPS location per image, so people in the same image cluster together
    base_lat = 17.385 + random.uniform(-0.05, 0.05)
    base_lon = 78.486 + random.uniform(-0.05, 0.05)

    results = model(frame, conf=0.15, iou=0.4)

    all_boxes = []
    person_boxes = []
    for result in results:
        for box in result.boxes:
            label = result.names[int(box.cls)]
            bx1, by1, bx2, by2 = map(int, box.xyxy[0])
            all_boxes.append((bx1, by1, bx2, by2))
            if label == 'person':
                person_boxes.append((bx1, by1, bx2, by2, float(box.conf[0])))

    for (x1, y1, x2, y2, confidence) in person_boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f'Person {confidence:.2f}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        urgency = get_urgency_score(frame, (x1, y1, x2, y2))
        zone_counter += 1

        lat = base_lat + random.uniform(-0.002, 0.002)
        lon = base_lon + random.uniform(-0.002, 0.002)

        log_detection(
            zone_id=f"Zone_{zone_counter}",
            lat=lat,
            lon=lon,
            urgency=urgency,
            filepath='../data/detections/detections.json'
        )

        cv2.putText(frame, f'Urgency: {urgency}', (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        exclusion_boxes = [b for b in all_boxes if b != (x1, y1, x2, y2)]
        safe_coords = find_safe_zone_heuristic(frame, (x1, y1, x2, y2), exclusion_boxes=exclusion_boxes)

        if safe_coords:
            cv2.circle(frame, safe_coords, 15, (255, 0, 0), 3)
            cv2.putText(frame, 'Safe Drop Zone', (safe_coords[0] - 40, safe_coords[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        else:
            cv2.putText(frame, 'No safe zone nearby', (x1, y2 + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    output_path = os.path.join(output_dir, img_name)
    cv2.imwrite(output_path, frame)
    print(f"Processed {img_name} — saved to {output_path}")

print(f"\nDone. Total person detections logged: {zone_counter}")
print(f"Check '../data/detections/detections.json' for logged coordinates.")
print(f"Check '{output_dir}' for annotated images.")