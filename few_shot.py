import pickle
import numpy as np
import os

# load embeddings
with open("embeddings.pkl", "rb") as f:
    embeddings = pickle.load(f)

# load labels
label_folder = "dataset/labels/train"

class_embeddings = {}

# go through embeddings
for img_name, emb in embeddings.items():
    label_name = img_name.replace(".jpg", ".txt")
    label_path = os.path.join(label_folder, label_name)

    if not os.path.exists(label_path):
        continue

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        class_id = int(parts[0])

        if class_id not in class_embeddings:
            class_embeddings[class_id] = []

        class_embeddings[class_id].append(emb.flatten())

# compute prototypes
prototypes = {}

for cls, emb_list in class_embeddings.items():
    prototypes[cls] = np.mean(emb_list, axis=0)

print("✅ Prototypes created")

# save prototypes
with open("prototypes.pkl", "wb") as f:
    pickle.dump(prototypes, f)

print("✅ Saved prototypes")