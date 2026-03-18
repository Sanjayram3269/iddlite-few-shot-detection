import pickle
import numpy as np
import cv2
import torch
from ultralytics import YOLO

# load model
model = YOLO("yolov8n.pt")

# load prototypes
with open("prototypes.pkl", "rb") as f:
    prototypes = pickle.load(f)

# cosine similarity function
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# test image (change this)
image_path = "dataset/images/train/0000002.jpg"

# read image
img = cv2.imread(image_path)

# extract embedding
with torch.no_grad():
    img_tensor = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float()
    features = model.model.model[0](img_tensor)
    embedding = features.view(features.size(0), -1).numpy()[0]

# compare with prototypes
best_class = None
best_score = -1

for cls, proto in prototypes.items():
    score = cosine_similarity(embedding, proto)

    print(f"Class {cls} → Similarity: {score:.4f}")

    if score > best_score:
        best_score = score
        best_class = cls

print("\n✅ FINAL PREDICTION")
print(f"Predicted Class: {best_class}")
print(f"Confidence Score: {best_score:.4f}")