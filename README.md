# Explainable Vision-Based Industrial Intelligence for Zero-Shot Surface Anomaly Reasoning

## Overview

This project presents a vision-based industrial anomaly detection framework designed to identify and localise unusual surface patterns in industrial products.

The framework uses pretrained vision models to learn visual representations from normal training images and identify deviations during testing. It explores three feature extraction architectures: Vision Transformer (ViT), DINOv2 Base and DINOv2 Large.

The system combines global feature-based anomaly scoring with patch-level anomaly localisation to provide both image-level predictions and visual explanations.

## Problem Statement

In industrial quality inspection, identifying defective products is essential. However, collecting labelled examples for every possible defect type can be difficult.

This project explores a zero-shot anomaly detection approach that uses pretrained vision representations and normal-pattern modelling to identify previously unseen surface irregularities without requiring defect-specific training labels.

## Dataset

**MVTec Anomaly Detection (MVTec AD)**

The experiments cover 15 object and texture categories:

- Objects: Bottle, Cable, Capsule, Hazelnut, Metal Nut, Pill, Screw, Toothbrush, Transistor and Zipper.
- Textures: Carpet, Grid, Leather, Tile and Wood.

Images are resized to 224 × 224 pixels and normalised before feature extraction.

Dataset source: https://www.mvtec.com/company/research/datasets/mvtec-ad

## Methodology

### 1. Image Preprocessing
Images are resized and normalised using TorchVision transformations.

### 2. Pretrained Feature Extraction
Three vision architectures are evaluated:

- Vision Transformer (ViT Base Patch16)
- DINOv2 Base
- DINOv2 Large

### 3. Weighted Feature Fusion
Class-token and patch-token representations are combined using category-specific weighted feature fusion.

### 4. Feature Calibration
The extracted features undergo:

- Standard scaling
- PCA dimensionality reduction
- Regularised covariance estimation using Ledoit-Wolf
- Mahalanobis-distance-based anomaly scoring
- Threshold-based anomaly decisions

### 5. Patch-Level Anomaly Localisation
A patch memory bank is constructed using DINOv2 patch embeddings. Robust scaling, PCA and nearest-neighbour distance comparison are used to identify unusual image regions.

### 6. Explainable Visualisation
Anomaly score maps are normalised, smoothed, resized and overlaid on the original images to highlight potentially defective regions.

The application also generates a rule-based textual explanation based on the prediction, anomaly score, threshold and heatmap statistics.

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrices
- Category-wise performance

### Overall Results

| Metric | ViT | DINOv2 Base | DINOv2 Large |
|---|---:|---:|---:|
| Accuracy | 0.7965 | 0.8168 | 0.7843 |
| Precision | 0.8893 | 0.8697 | 0.9558 |
| Recall | 0.8235 | 0.8808 | 0.7385 |
| F1-score | 0.8551 | 0.8752 | 0.8332 |
| ROC-AUC | 0.8784 | 0.9048 | 0.9149 |

DINOv2 Base achieved the highest overall F1-score and accuracy, while DINOv2 Large achieved the highest ROC-AUC and precision in this evaluation.

## Technologies Used

- Python
- PyTorch
- TorchVision
- timm
- Hugging Face Transformers
- DINOv2
- Vision Transformers
- OpenCV
- NumPy and Pandas
- Scikit-learn
- SciPy
- Matplotlib and Seaborn
- PCA
- Mahalanobis Distance
- Nearest Neighbours

## Application and Demo

The application is deployed using Gradio on Hugging Face Spaces.

**Live Demo:** https://huggingface.co/spaces/divyashekar/anomaly-reasoning

## Repository Contents

- `EXPLAINABLE_VISION_BASED_INDUSTRIAL_INTELLIGENCE_FOR_ZERO_SHOT_SURFACE_ANOMALY_REASONING.ipynb` — Original implementation, calibration, evaluation, patch-level localisation and visualisation.

## How to Run

The notebook was originally developed in Google Colab.

1. Open the notebook in Google Colab.
2. Install the required Python libraries.
3. Configure Kaggle API authentication if using the notebook's dataset download workflow.
4. Download and prepare the MVTec AD dataset.
5. Run the notebook cells in sequence.
6. Allow the pretrained vision models to download.
7. Run calibration, evaluation and final prediction stages.

A GPU runtime is recommended for the vision-model experiments.
