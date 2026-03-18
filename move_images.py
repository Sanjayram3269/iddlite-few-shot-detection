import os
import shutil

train_images = "dataset/images/train"
val_images = "dataset/images/val"
val_labels = "dataset/labels/val"

os.makedirs(val_images, exist_ok=True)

# for each label in val, move matching image
for file in os.listdir(val_labels):
    if file.endswith(".txt"):
        img_name = file.replace(".txt", ".jpg")

        src = os.path.join(train_images, img_name)
        dst = os.path.join(val_images, img_name)

        if os.path.exists(src):
            shutil.move(src, dst)

print("✅ Moved matching images to val")