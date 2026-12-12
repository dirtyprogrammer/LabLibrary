import torch
import torchvision
from torchvision.transforms import functional as F
import cv2
import numpy as np
from google.colab.patches import cv2_imshow

# Modern weights initialization to resolve the UserWarning
weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
model.eval()

COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
    'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'stop sign', 'parking meter', 'bench', 'orange', 'broccoli',
    'carrot', 'couch', 'potted plant', 'hot dog', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

def detect_objects(image_path, confidence_threshold=0.5):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}. Please check if the file path is correct or if the image format is supported.")
        return None

    original_image = image.copy()
    image_tensor = F.to_tensor(image)

    with torch.no_grad():
        predictions = model([image_tensor])

    boxes = predictions[0]['boxes'].cpu().numpy()
    labels = predictions[0]['labels'].cpu().numpy()
    scores = predictions[0]['scores'].cpu().numpy()

    for i, box in enumerate(boxes):
        if scores[i] > confidence_threshold:
            label = COCO_INSTANCE_CATEGORY_NAMES[labels[i]]
            score = scores[i]

            start_point = (int(box[0]), int(box[1]))
            end_point = (int(box[2]), int(box[3]))
            cv2.rectangle(original_image, start_point, end_point, (0, 255, 0), 2)

            cv2.putText(
                original_image, f"{label}: {score:.2f}",
                start_point, cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 0, 0), 2
            )

    return original_image

if __name__ == "__main__":
    IMAGE_PATH = "/content/man-with-cat_1303-9570.avif"
    detected_image = detect_objects(IMAGE_PATH)
    if detected_image is not None:
        cv2_imshow(detected_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Execution halted because the image could not be processed.")