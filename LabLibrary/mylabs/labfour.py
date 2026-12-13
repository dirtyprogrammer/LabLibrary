
!pip install torch torchvision opencv-python matplotlib

import torch
import torchvision
import cv2
import matplotlib.pyplot as plt
from torchvision.transforms import functional as F

# Load pretrained Faster R-CNN model
weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT

model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
    weights=weights
)

model.eval()

# Get class names
classes = weights.meta["categories"]


# Object detection function
def detect_objects(path):

    image = cv2.imread(path)

    if image is None:
        print("Image not found")
        return None

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert image into tensor
    tensor = F.to_tensor(image_rgb)

    # Perform object detection
    with torch.no_grad():
        prediction = model([tensor])[0]

    # Draw bounding boxes
    for box, label, score in zip(
        prediction['boxes'],
        prediction['labels'],
        prediction['scores']
    ):

        if score.item() > 0.5:

            x1, y1, x2, y2 = box.int().tolist()

            name = classes[label.item()]

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                name,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

    return image


# Enter image path
path = input("Enter image path: ")

result = detect_objects(path)

# Display detected image
if result is not None:

    plt.figure(figsize=(10, 7))

    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))

    plt.axis('off')

    plt.title("Faster R-CNN Object Detection")

    plt.show()
