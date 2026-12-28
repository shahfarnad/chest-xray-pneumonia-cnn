# Pediatric Chest X-Ray Classification using CNN

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-83%25-brightgreen)

A Computer Vision project developed for the **Health Informatics Research Lab (HIRL)** to classify pediatric chest X-ray images (ages 1–5) into **Normal**, **Bacterial Pneumonia**, and **Viral Pneumonia** using a custom Convolutional Neural Network (CNN) built with TensorFlow/Keras.

---

## Project Overview

Pneumonia is a leading cause of illness in young children, and distinguishing between **bacterial** and **viral** pneumonia from chest X-rays is critical for guiding appropriate treatment. This project implements an end-to-end deep learning pipeline covering:
- Automatic separation of raw `PNEUMONIA` images into `BACTERIA` and `VIRUS` classes
- Exploratory data analysis and class distribution visualization
- Image preprocessing, normalization, and data augmentation
- Custom CNN training and validation
- Comprehensive evaluation metrics, confusion matrix analysis, and sample predictions
- **Grad-CAM** heatmap support for model interpretability

---

## Dataset Summary

The dataset contains **5,856** pediatric chest X-ray images (`JPEG`, grayscale mode `L`, sample size `2572 × 2476`) pre-split into training and testing sets:

| Class | Training Set | Testing Set | Total |
| :--- | :---: | :---: | :---: |
| **BACTERIA** | 2,538 | 242 | 2,780 |
| **NORMAL** | 1,349 | 234 | 1,583 |
| **VIRUS** | 1,345 | 148 | 1,493 |
| **Total** | **5,232** | **624** | **5,856** |

> *Note: 20% of the training set was split for validation (`4,187` training images, `1,045` validation images).*

---

## Preprocessing & Model Architecture

### Preprocessing
- **Resizing:** All images resized to `224 × 224` pixels
- **Normalization:** Pixel values scaled to `[0, 1]`
- **Data Augmentation (Training Only):**
  - Random rotation (`±15°`)
  - Random zoom (`10%`)
  - Horizontal flip

### CNN Architecture (`11,169,347` Total Trainable Parameters)
| Layer | Output Shape | Parameters |
| :--- | :--- | :---: |
| `Conv2D (32, 3×3, ReLU)` | `(222, 222, 32)` | 896 |
| `MaxPooling2D (2×2)` | `(111, 111, 32)` | 0 |
| `Conv2D (64, 3×3, ReLU)` | `(109, 109, 64)` | 18,496 |
| `MaxPooling2D (2×2)` | `(54, 54, 64)` | 0 |
| `Conv2D (128, 3×3, ReLU)` | `(52, 52, 128)` | 73,856 |
| `MaxPooling2D (2×2)` | `(26, 26, 128)` | 0 |
| `Flatten` | `(86,528)` | 0 |
| `Dense (128, ReLU)` | `(128)` | 11,075,712 |
| `Dropout (0.5)` | `(128)` | 0 |
| `Dense (3, Softmax)` | `(3)` | 387 |

- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy
- **Epochs:** 15 (Batch Size: 32)

---

## Evaluation Results

Evaluated on **624 unseen test images**, the model achieved **83% overall accuracy**:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **BACTERIA** | 0.76 | 0.98 | 0.85 | 242 |
| **NORMAL** | 0.97 | 0.73 | 0.83 | 234 |
| **VIRUS** | 0.80 | 0.74 | 0.77 | 148 |
| **Accuracy** | | | **0.83** | **624** |
| **Macro Avg** | 0.84 | 0.81 | 0.82 | 624 |
| **Weighted Avg** | 0.85 | 0.83 | 0.83 | 624 |

### Key Insights
- **Bacterial vs. Viral Pneumonia:** Bacterial pneumonia had the highest recall (`0.98`), while viral pneumonia was the most challenging class (`F1 = 0.77`) due to overlapping radiographic patterns (lung opacity) between bacterial and viral infections.
- **Class Imbalance Impact:** Because `BACTERIA` makes up nearly half of the training set (`2,538` images), the model slightly favors predicting bacterial pneumonia over viral or normal cases.
- **Augmentation Effectiveness:** Rotation, zoom, and horizontal flips helped stabilize validation loss and reduce overfitting across the 15 epochs (final training accuracy: `77.4%`, validation accuracy: `77.2%`).
- **Medical Limitations:** This model is trained solely on pediatric X-rays (ages 1–5) without clinical history or symptoms. It is intended as an educational decision-support prototype and cannot replace professional radiological diagnosis.

---

## Visualizations

### Class Distribution
![Class Distribution](outputs/1_class_distribution.png)

### Sample Chest X-Rays
![Sample Images](outputs/2_sample_images.png)

### Training vs. Validation Curves
![Training Curves](outputs/3_training_curves.png)

### Confusion Matrix
![Confusion Matrix](outputs/4_confusion_matrix.png)

### Sample Predictions
![Sample Predictions](outputs/5_sample_predictions.png)

---

## Repository Structure

```text
chest-xray-pneumonia-cnn/
├── outputs/
│   ├── 1_class_distribution.png
│   ├── 2_sample_images.png
│   ├── 3_training_curves.png
│   ├── 4_confusion_matrix.png
│   └── 5_sample_predictions.png
├── main.py
├── .gitignore
└── README.md
How to Run Locally
Clone this repository:

Bash
git clone [https://github.com/shahfarnad/chest-xray-pneumonia-cnn.git](https://github.com/shahfarnad/chest-xray-pneumonia-cnn.git)
cd chest-xray-pneumonia-cnn
Install dependencies:

Bash
pip install tensorflow numpy matplotlib seaborn scikit-learn opencv-python pillow
Download the dataset:
Download the Chest X-Ray Images (Pneumonia) dataset and place the train/ and test/ folders inside a chest_xray/ directory in the project root.

Run the pipeline:

Bash
python main.py
The script will automatically split PNEUMONIA into BACTERIA and VIRUS, train the model, and save all charts and the trained model inside outputs/.
