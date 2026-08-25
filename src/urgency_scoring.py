import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.3)


def get_urgency_score(frame, bbox):
    x1, y1, x2, y2 = bbox
    person_crop = frame[y1:y2, x1:x2]

    if person_crop.size == 0:
        return "MEDIUM"

    width = x2 - x1
    height = y2 - y1
    aspect_ratio = width / height if height > 0 else 1

    results = pose.process(cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB))

    if results.pose_landmarks is None:
        # Fallback: use bbox shape as a secondary urgency proxy when pose estimation fails
        if aspect_ratio > 1.3:  # wider than tall = possibly lying down = higher concern
            return "HIGH"
        else:
            return "MEDIUM"  # standing but pose unclear = moderate default, not automatic HIGH

    landmarks = results.pose_landmarks.landmark
    try:
        wrist_y = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y
        shoulder_y = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y
        if wrist_y < shoulder_y:  # wrist above shoulder = likely waving/conscious
            return "MEDIUM"
        return "LOW"
    except (IndexError, AttributeError):
        return "MEDIUM"