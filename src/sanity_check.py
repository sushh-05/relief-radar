import cv2
from urgency_scoring import get_urgency_score

# Simulate a wide/horizontal bbox (like someone lying down) using any test image
frame = cv2.imread('../data/datasets/human-detection-in-floods/test/images/image_0045_jpg.rf.97db1144f6dee79235e13e9eb8ddcb6c.jpg')
wide_bbox = (50, 50, 250, 100)  # width=200, height=50 -> aspect_ratio=4.0, should trigger HIGH
print("Test result:", get_urgency_score(frame, wide_bbox))