import cv2
import os
import matplotlib.pyplot as plt
from safe_zone import load_segmentation_model, get_land_mask

seg_model = load_segmentation_model('../models/land_segmentation.pt')

test_images_dir = '../data/datasets/human-detection-in-floods/test/images'
diagnostic_output_dir = '../data/detections/mask_diagnostics'
os.makedirs(diagnostic_output_dir, exist_ok=True)

image_files = [f for f in os.listdir(test_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

for img_name in image_files:
    img_path = os.path.join(test_images_dir, img_name)
    frame = cv2.imread(img_path)

    if frame is None:
        print(f"Could not read {img_name}, skipping.")
        continue

    raw_mask = get_land_mask(seg_model, frame)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Original")
    ax[1].imshow(raw_mask, cmap='gray')
    ax[1].set_title("Predicted land mask")
    plt.tight_layout()

    output_path = os.path.join(diagnostic_output_dir, f"mask_{img_name}")
    plt.savefig(output_path)
    plt.close(fig)
    print(f"Saved diagnostic for {img_name}")

print(f"\nDone. Check '{diagnostic_output_dir}' for all mask overlays.")