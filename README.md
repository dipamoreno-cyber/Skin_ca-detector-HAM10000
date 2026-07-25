# Skin_ca-detector-HAM10000
An end-to-end deep learning pipeline for classifying dermatoscopic skin lesion  images into 7 diagnostic categories (including melanoma and basal cell carcinoma),  built on the [HAM10000 dataset](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).

## Overview
This project explores using automated image classification as a clinical 
decision-support tool for skin cancer triage — helping flag high-risk lesions 
for specialist review while reducing unnecessary biopsies on clearly benign ones.

## Approach
- **Model:** Transfer learning with EfficientNetB0 (pretrained on ImageNet), 
  fine-tuned in two stages — frozen base + custom head, then partial unfreezing 
  with a lower learning rate.
- **Preprocessing:** Missing value handling, outlier checks on patient age, 
  stratified train/val/test split, and data augmentation.
- **Class imbalance handling:** Combined oversampling of minority classes 
  (e.g. melanoma, dermatofibroma) with downsampling of the majority class, 
  since the dataset is heavily skewed toward benign nevi (~67% of samples).
- **Evaluation:** Beyond raw accuracy, the project emphasizes per-class recall 
  — especially for malignant classes (melanoma, basal cell carcinoma) — using 
  classification reports, confusion matrices, and per-class ROC/AUC curves, 
  since false negatives on malignant lesions carry the highest clinical cost.

## Key debugging challenges solved
- Diagnosed a class-imbalance failure mode where the model collapsed to always 
  predicting the majority class.
- Identified and fixed a double-normalization bug where manual pixel rescaling 
  conflicted with EfficientNet's built-in preprocessing layer, which was 
  silently destroying most of the visual signal before training.

## Tech stack
Python, TensorFlow/Keras, scikit-learn, pandas, matplotlib/seaborn, Google Colab

## Live demo
https://skin-lesionclassifier.netlify.app/
