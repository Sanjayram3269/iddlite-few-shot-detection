import os

img_dir = "dataset/images/train"
label_dir = "dataset/labels_yolo/train"
output_dir = "dataset/labels/train"

os.makedirs(output_dir, exist_ok=True)

for img in os.listdir(img_dir):
    if img.endswith(".jpg"):
        base = img.replace("_image.jpg", "")

        old_label = f"{base}_inst_label.txt"
        old_path = os.path.join(label_dir, old_label)

        if os.path.exists(old_path):
            new_label = f"{base}.txt"
            new_path = os.path.join(output_dir, new_label)

            with open(old_path, "r") as f:
                content = f.read()

            with open(new_path, "w") as f:
                f.write(content)

print("DONE FIXING")