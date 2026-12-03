# Handwritten Optical Digit Recognition Using Support Vector Machines (SVM)

A complete implementation of **Support Vector Machines (SVM)** for multi-class image classification using Scikit-Learn's built-in **Optical Recognition of Handwritten Digits** dataset. This project demonstrates data preprocessing, model training, single-sample inference, evaluation metrics, and hyperparameter tuning across different kernels, regularization factors, and gamma scales.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Theory: Support Vector Machines (SVM)](#theory-support-vector-machines-svm)
- [Dataset Summary](#dataset-summary)
- [Workflow & Pipeline](#workflow--pipeline)
- [Installation & Setup](#installation--setup)
- [Code Implementation](#code-implementation)
- [Experiments & Hyperparameter Results](#experiments--hyperparameter-results)
- [Key Takeaways](#key-takeaways)

---

## Project Overview

The objective of this project is to recognize handwritten digits (0 through 9) from low-resolution pixel grids (8x8). By flattening each image into a 64-dimensional feature vector, we treat the task as a 10-class supervised classification problem solved via **Support Vector Classification (SVC)**.

---

## Theory: Support Vector Machines (SVM)

Support Vector Machine (SVM) is a robust supervised machine learning algorithm used for both classification (SVC) and regression (SVR).

### Core Concepts

* **Hyperplane:** In an n-dimensional feature space, a hyperplane is an (n-1)-dimensional flat affine boundary separating different classes (e.g., a line in 2D space, a plane in 3D space).
* **Support Vectors:** The critical data points that lie closest to the decision boundary. These points define the orientation and position of the hyperplane; removing all other training points leaves the boundary unchanged.
* **Margin:** The geometric distance between the decision hyperplane and the closest support vectors. SVM aims to find the **maximum-margin hyperplane** to maximize generalization on unseen data.
* **Regularization Parameter (C):** Controls the trade-off between maximizing the margin and minimizing classification errors:
  * **High C:** Strictly penalizes misclassifications, leading to a narrower margin (risks overfitting).
  * **Low C:** Tolerates misclassifications or points inside the margin, resulting in a wider margin (risks underfitting).
* **The Kernel Trick:** Maps non-linearly separable data into a higher-dimensional space where linear separation becomes feasible. It computes the dot/inner product in the transformed space directly without explicitly computing coordinate mappings:
  * **Linear Kernel:** Suitable for linearly separable features or high-dimensional sparse representations.
  * **Radial Basis Function (RBF) Kernel:** Handles complex, non-linear class boundaries.
  * **Gamma (gamma):** Defines how far the influence of a single training point reaches in the RBF kernel. A large gamma implies a tight radius of influence; a small gamma implies a broad radius.

---

## Dataset Summary

The project utilizes the `load_digits` dataset from `sklearn.datasets`:

| Property | Details |
| :--- | :--- |
| **Total Samples** | 1,797 |
| **Target Classes** | 10 (integers 0 through 9) |
| **Image Resolution** | 8 x 8 pixels |
| **Feature Representation** | Flattened 1D vector of length 64 |
| **Pixel Intensity Range** | 0 to 16 (grayscale) |

---

## Workflow & Pipeline

```text
┌──────────────────────┐
│  load_digits()       │ -> Fetch 1,797 samples of 8x8 images
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Data Preprocessing   │ -> Reshape 3D (1797, 8, 8) to 2D (1797, 64)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  train_test_split()  │ -> Partition into Train & Test sets (e.g., 75% / 25%)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Model Training (SVC) │ -> Fit hyperplane using Linear & RBF kernels
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Inference & Eval     │ -> Single-sample prediction & Accuracy Score computation
└──────────────────────┘
```

---

## Installation & Setup

### Prerequisites
* Python 3.8+
* Virtual environment (optional, but recommended)

### Dependencies
Install the required packages using `pip`:

```bash
pip install numpy matplotlib scikit-learn
```

---

## Code Implementation

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn import svm
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. Load the dataset
dataset = load_digits()

# 2. Inspect dimensions
data_image_length = len(dataset.images)
print(f"Total samples: {data_image_length}")
print(f"Feature matrix shape: {dataset.data.shape}")
print(f"Target shape: {dataset.target.shape}")

# 3. Flatten feature matrix and assign targets
X = dataset.images.reshape((data_image_length, -1))
y = dataset.target

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 5. Train baseline Linear SVM model
model = svm.SVC(kernel='linear')
model.fit(X_train, y_train)

# 6. Test a single arbitrary instance
sample_idx = 13
test_sample = dataset.images[sample_idx]
prediction = model.predict(test_sample.reshape(1, -1))

plt.imshow(test_sample, cmap=plt.cm.gray_r, interpolation='nearest')
plt.axis('off')
plt.title(f"Predicted Label: {prediction[0]}")
plt.show()

# 7. Overall baseline evaluation
y_pred = model.predict(X_test)
print(f"Baseline Linear Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")

# 8. Hyperparameter tuning & model comparisons
models = {
    "Model 1 (Linear)": svm.SVC(kernel='linear'),
    "Model 2 (Default RBF)": svm.SVC(kernel='rbf'),
    "Model 3 (RBF, gamma=0.001)": svm.SVC(gamma=0.001),
    "Model 4 (RBF, gamma=0.001, C=0.1)": svm.SVC(gamma=0.001, C=0.1)
}

for name, clf in models.items():
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds) * 100
    print(f"{name} -> Accuracy: {acc:.2f}%")
```

---

## Experiments & Hyperparameter Results

| Model | Kernel | Hyperparameters | Expected Accuracy Range | Observations |
| :--- | :--- | :--- | :--- | :--- |
| **Model 1** | Linear | `kernel='linear'`, `C=1.0` | ~97.5% - 98.0% | High performance; 64-dimensional space allows strong linear separation. |
| **Model 2** | RBF | `kernel='rbf'`, `gamma='scale'`, `C=1.0` | ~98.5% - 99.0% | Default heuristic scaling performs well on normalized/small ranges. |
| **Model 3** | RBF | `kernel='rbf'`, `gamma=0.001`, `C=1.0` | ~98.8% - 99.3% | Optimal gamma tuning for pixel values ranging 0-16. Best overall score. |
| **Model 4** | RBF | `kernel='rbf'`, `gamma=0.001`, `C=0.1` | ~95.5% - 96.5% | Lower C allows larger margins and tolerates misclassifications, leading to slight underfitting. |

---

## Key Takeaways

1. **Dimensional Flattening:** Raw spatial data must be reshaped into a 2D array of shape `(n_samples, n_features)` before passing into standard Scikit-Learn estimators.
2. **Impact of the Kernel:** The RBF kernel with a well-chosen gamma (0.001) maps complex pixel distributions effectively, outperforming basic linear separation.
3. **Role of Regularization (C):** Reducing C softens the margin penalty, which can cause underfitting when data separation requires stricter class boundaries.
