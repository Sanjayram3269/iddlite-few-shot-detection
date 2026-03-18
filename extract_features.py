import torch
import cv2
import os
import pickle
import numpy as np
from ultralytics import YOLO

# load model
model = YOLO("yolov8n.pt")

image_folder = "dataset/images/train"
label_folder = "dataset/labels/train"

embeddings = {}

# process only first 20 images (LIGHT VERSION)
image_files = os.listdir(image_folder)[:20]

for img_name in image_files:

    img_path = os.path.join(image_folder, img_name)
    label_path = os.path.join(label_folder, img_name.replace(".jpg", ".txt"))

    if not os.path.exists(label_path):
        continue

    img = cv2.imread(img_path)

    # YOLO detection
    results = model(img)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    # read labels
    with open(label_path, "r") as f:
        lines = f.readlines()

    for i, line in enumerate(lines):

        parts = line.strip().split()
        cls = int(parts[0])   # ✅ correct class id

        if i >= len(boxes):
            continue

        x1, y1, x2, y2 = map(int, boxes[i])

        crop = img[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # resize
        crop = cv2.resize(crop, (224, 224))

        crop_tensor = torch.from_numpy(crop).permute(2,0,1).unsqueeze(0).float()

        # ✅ STABLE FEATURE EXTRACTION
        with torch.no_grad():
            results = model(crop_tensor)

    # use bounding box features as embedding proxy
    boxes = results[0].boxes.xyxy.cpu().numpy()

    if len(boxes) == 0:
        continue

    embedding = boxes.flatten()

    # store embeddings by class
    if cls not in embeddings:
        embeddings[cls] = []

        embeddings[cls].append(embedding)

    print(f"Processed: {img_name}")

# save embeddings
with open("embeddings.pkl", "wb") as f:
    pickle.dump(embeddings, f)

print("✅ Object-level Feature extraction complete")