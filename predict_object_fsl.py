import pickle
import numpy as np
import cv2
import torch
from ultralytics import YOLO

# load YOLO model
model = YOLO("yolov8n.pt")

# load prototypes
with open("prototypes.pkl", "rb") as f:
    prototypes = pickle.load(f)

# cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# image path
image_path = "dataset/images/train/0000002.jpg"

# read image
img = cv2.imread(image_path)

# run YOLO detection
results = model(img)

boxes = results[0].boxes.xyxy.cpu().numpy()

print(f"\nDetected {len(boxes)} objects\n")

# process each object
for i, box in enumerate(boxes):

    x1, y1, x2, y2 = map(int, box)

    # crop object
    crop = img[y1:y2, x1:x2]

    if crop.size == 0:
        continue

    # resize to standard size
    crop = cv2.resize(crop, (224, 224))

    # convert to tensor
    crop_tensor = torch.from_numpy(crop).permute(2,0,1).unsqueeze(0).float()

    # extract embedding
    with torch.no_grad():
        results_crop = model(crop)

    boxes = results_crop[0].boxes.xyxy.cpu().numpy()

    if len(boxes) == 0:
        continue

    embedding = boxes.flatten()

    # compare with prototypes
    best_class = None
    best_score = -1

    print(f"\n🔹 Object {i+1}")

    for cls, proto in prototypes.items():
        score = cosine_similarity(embedding, proto)

        print(f"Class {cls} → {score:.4f}")

        if score > best_score:
            best_score = score
            best_class = cls

    print(f"✅ Predicted: Class {best_class} ({best_score:.4f})")