import os

image_dir = "dataset/images/val"

for file in os.listdir(image_dir):
    if file.endswith(".jpg"):
        new_name = file.replace("_image", "")
        os.rename(
            os.path.join(image_dir, file),
            os.path.join(image_dir, new_name)
        )

print("IMAGE NAMES FIXED")