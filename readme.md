# IDD Few-Shot Object Detection 🚀

## Overview
This project implements an object-level few-shot learning pipeline using YOLOv8 on the IDD Lite dataset.

## Pipeline
Image → YOLO Detection → Object Cropping → Feature Extraction → Prototype Learning → Similarity Prediction

## Features
- YOLOv8 object detection
- Custom dataset (IDD Lite)
- Few-shot learning using prototypes
- Cosine similarity-based classification

## Files
- extract_features.py → extracts object embeddings
- create_prototypes.py → creates class prototypes
- predict_object_fsl.py → predicts class using similarity
- train.py → YOLO training script

## Dataset
IDD Lite dataset (converted to YOLO format)

## Future Work
- Use full IDD dataset (22GB)
- Improve embeddings (deep feature extraction)
- Add tracking + temporal learning