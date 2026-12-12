!pip install torch torchvision opencv-python matplotlib
import torch
import torchvision
import cv2
import matplotlib.pyplot as plt
from torchvision.transforms import functional as F

weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
model.eval()

classes = weights.meta["categories"]

def detect_objects(path):
    image = cv2.imread(path)

    if image is None:
        print("Image not found")
        return

    tensor = F.to_tensor(image)

    with torch.no_grad():
        prediction = model([tensor])[0]

    for box, label, score in zip(
        prediction['boxes'], prediction['labels'], prediction['scores']
    ):
        if score > 0.5:
            x1, y1, x2, y2 = box.int().tolist()
            name = classes[label.item()]

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, name, (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    return image

path = input(''Enter image path:'')result = detect_objects(path)

if result is not None:
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()
