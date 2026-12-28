# Cattle Disease Detection from Images (CowHealth-6K)

This repository contains the implementation of a deep learning-based computer vision system designed to detect and classify cattle diseases from digital images. The project utilizes the **CowHealth-6K** dataset to identify four primary classes: **Foot-and-Mouth Disease (FMD)**, **Healthy**, **Lumpy Skin Disease (LSD)**, and **Mastitis**.

## 📌 Project Overview
Early diagnosis of livestock diseases is crucial to maintaining farm productivity and animal welfare. This project systematically explores multiple model configurations, starting from classical baseline classifiers up to advanced transfer learning networks, to perform automated multi-class diagnosis.

### Developed Models & Ablation Study:
1. **Baseline Classifier:** Logistic Regression (flattened input features).
2. **Custom Small CNN:** 2 Convolutional blocks (Baseline Deep Learning Model).
3. **Custom Deep CNN:** 3 Convolutional blocks (with progressively added Regularization like Dropout and Image Augmentation).
4. **Transfer Learning:** MobileNetV2 (Pretrained on ImageNet) - tested in both frozen feature extraction and fine-tuned configurations.

---

## 📊 Dataset Structure
The images are split in a **70% Train / 20% Val / 10% Test** ratio, specifically designed using an **MD5-hash grouping pipeline** to eliminate data leakage from augmented duplicates.

| Class | Train Set | Validation Set | Test Set | Description |
|---|---|---|---|---|
| **FMD** | 519 | 155 | 72 | Lesions on mouth/hooves |
| **Healthy** | 928 | 263 | 126 | Control group (normal cattle) |
| **LSD** | 978 | 279 | 125 | Skin nodules and lesions |
| **Mastitis** | 118 | 34 | 17 | Udder inflammation |
| **Total** | **2543** | **731** | **340** | **Total parsed images** |

---

## 🚀 Key Results & Performance Metrics

Our models were evaluated using **Accuracy** and **Macro Recall** (critical due to class imbalance, particularly for Mastitis).

| Model | Test Accuracy | Macro Recall | Key Highlights |
|---|---|---|---|
| **Logistic Regression** | 59.4% | 61.0% | Struggles with high-dimensional spatial variance. |
| **Deep CNN + Dropout + Aug** | 72.4% | 76.2% | Robust generalization; negligible overfitting gap. |
| **MobileNetV2 (Frozen)** | 85.3% | 85.3% | Extremely fast convergence utilizing ImageNet features. |
| **MobileNetV2 (Fine-Tuned)** | **89.1%** | **88.2%** | **State-of-the-art performance** across all classes. |

---

## 🛠️ Installation & Setup

### Requirements
- Python 3.10+
- TensorFlow 2.x
- NumPy, Pandas, Matplotlib, Pillow, Scikit-learn

To clone the repository and install dependencies:
```bash
git clone https://github.com/your-username/cattle-disease-detection.git
cd cattle-disease-detection
pip install -r requirements.txt
```

## 📂 Notebook Workflow

1. **Setup & Imports:** Connects Google Drive, checks GPU availability, and sets hyperparameters.
2. **Data Preparation:** Automatically downloads the Kaggle dataset, deduplicates via MD5 hashing, splits the data cleanly, and pushes to Google Drive.
3. **Exploratory Data Analysis (EDA):** Class distribution inspection and leakage checks.
4. **Data Generation:** Prepares real-time image resizing and synthetic augmentations.
5. **Ablation Studies:** Builds, compiles, trains, and logs CNN iterations.
6. **Transfer Learning & Fine-tuning:** Implements MobileNetV2 with low learning rate updates.
7. **Evaluation:** Outputs confusion matrices and generates visual comparative diagrams.
