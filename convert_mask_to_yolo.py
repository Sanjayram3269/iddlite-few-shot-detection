import os
import cv2
import numpy as np

mask_dir = "dataset/labels/train"
output_dir = "dataset/labels_yolo/train"

os.makedirs(output_dir, exist_ok=True)

def get_bboxes(mask):
    bboxes = []
    unique_ids = np.unique(mask)

    for obj_id in unique_ids:
        if obj_id == 0:
            continue

        ys, xs = np.where(mask == obj_id)

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        bboxes.append((obj_id, x_min, y_min, x_max, y_max))

    return bboxes


for file in os.listdir(mask_dir):
    if file.endswith(".png"):
        mask_path = os.path.join(mask_dir, file)
        mask = cv2.imread(mask_path, 0)

        h, w = mask.shape

        bboxes = get_bboxes(mask)

        txt_name = file.replace(".png", ".txt")
        txt_path = os.path.join(output_dir, txt_name)

        with open(txt_path, "w") as f:
            for obj_id, x1, y1, x2, y2 in bboxes:

                # normalize
                xc = ((x1 + x2) / 2) / w
                yc = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                class_id = int(obj_id % 10)  # TEMP mapping

                f.write(f"{class_id} {xc} {yc} {bw} {bh}\n")

print("DONE")