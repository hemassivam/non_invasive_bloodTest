# Fingerprint-Based Blood Group Classification  
### Deep Learning using EfficientNetB3

## Overview

This project implements a deep learning pipeline for **blood group classification using fingerprint images**.

The model leverages transfer learning with EfficientNetB3 to extract high-level visual features and classify fingerprint images into corresponding blood groups.

The system includes:

- Dataset loading and preprocessing  
- Train/validation/test splitting  
- Class imbalance handling using class weights  
- Transfer learning with EfficientNetB3  
- Fine-tuning  
- Performance evaluation using classification metrics and confusion matrix  

---

## Model Architecture

The core model is built using TensorFlow / Keras and is based on EfficientNetB3 pretrained on ImageNet.

### Architecture Components

- Pretrained EfficientNetB3 backbone  
- GlobalAveragePooling2D  
- BatchNormalization  
- Dropout  
- Dense classification head  
- Softmax output layer  

Mixed precision training (`mixed_float16`) is enabled for improved GPU performance.

---

## Dataset Structure

The dataset should be organized as follows:

dataset_blood_group/
├── A+
├── A-
├── B+
├── B-
├── AB+
├── AB-
├── O+
├── O-


Each folder contains fingerprint images belonging to that blood group.

The pipeline:
- Automatically scans subdirectories  
- Encodes labels numerically  
- Displays class distribution  
- Handles class imbalance using computed class weights  

---

## Training Configuration

| Parameter      | Value |
|---------------|--------|
| Image Size    | 300 × 300 |
| Batch Size    | 32 |
| Epochs        | 25 |
| Optimizer     | Adam |
| Learning Rate | Adaptive (ReduceLROnPlateau) |

### Callbacks Used

- EarlyStopping  
- ReduceLROnPlateau  
- ModelCheckpoint  

---

## Evaluation Metrics

Model performance is evaluated using:

- Accuracy  
- F1-score  
- Classification report  
- Confusion matrix visualization  

---

## Installation

Clone the repository:

```bash
git clone https://github.com/hemassivam/non_invasive_bloodTest.git
cd non_invasive_bloodTest
```

## Create virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
```

## Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

- Open the notebook:

```bash
jupyter notebook efficientnet-final.ipynb
```

### Ensure:

- Dataset path is correctly configured

- GPU is enabled (if available)

## Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Key Features

- Transfer learning for medical image classification
- Class imbalance handling
- GPU-optimized mixed precision training
- Fine-tuning strategy
- Reproducible training workflow