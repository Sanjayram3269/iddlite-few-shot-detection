import os
import shutil
import random

# paths
train_labels = "dataset/labels/train"
val_labels = "dataset/labels/val"

# create val folder if not exists
os.makedirs(val_labels, exist_ok=True)

# get all txt files
files = [f for f in os.listdir(train_labels) if f.endswith(".txt")]

# randomly pick 200
selected = random.sample(files, 200)

# move files
for file in selected:
    src = os.path.join(train_labels, file)
    dst = os.path.join(val_labels, file)
    shutil.move(src, dst)

print("✅ Moved 200 label files to val")