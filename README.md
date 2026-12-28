# Fashion Item Classification using Convolutional Neural Networks (CNN)

An end-to-end deep learning project built with **TensorFlow/Keras** to classify grayscale clothing and fashion item images from the **Fashion-MNIST** dataset into 10 categories. This repository compares a lightweight **Baseline CNN** against a deeper, regularized **Advanced CNN** to demonstrate how architectural improvements impact generalization and overfitting.

---

## 📌 Project Overview

* **Objective:** Design, train, evaluate, and compare CNN architectures for multi-class image classification.
* **Dataset:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) — 70,000 grayscale images ($28 \times 28$ pixels) balanced across 10 classes.
* **Framework:** TensorFlow / Keras, NumPy, Matplotlib.

---

## 📊 Dataset Details

* **Training Set:** 60,000 images (6,000 per class)
* **Test Set:** 10,000 images
* **Image Format:** $28 \times 28$ grayscale (`uint8`)
* **Classes (10):**
  `T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`

### Preprocessing
1. **Reshape:** `(28, 28)` → `(28, 28, 1)` to add the single grayscale channel dimension required by `Conv2D`.
2. **Normalize:** Converted pixel values to `float32` and scaled to the `[0.0, 1.0]` range.
3. **Labels:** Kept as integers to use directly with `sparse_categorical_crossentropy`.

---

## 🏗️ Model Architectures

Both models were trained for **5 epochs** with a **batch size of 64**, a **20% validation split**, and the **Adam** optimizer.

| Feature | Baseline CNN | Advanced CNN (Recommended) |
| :--- | :--- | :--- |
| **Conv Blocks** | 2 × (`Conv2D` + `MaxPooling2D`) | 2 × (`Conv2D` with `'same'` padding + `BatchNorm` + `MaxPooling2D` + `Dropout(0.25)`) |
| **Filters** | 32, 64 | 32, 64 |
| **Classifier Head** | `Flatten` → `Dense(64)` → `Dense(10)` | `Flatten` → `Dense(128)` → `Dropout(0.5)` → `Dense(10)` |
| **Total Parameters** | 121,930 (all trainable) | 422,538 (422,090 trainable) |

---

## 📈 Evaluation & Results

| Metric | Baseline CNN | Advanced CNN |
| :--- | :--- | :--- |
| **Training Accuracy** | 90.89% | 89.54% |
| **Validation Accuracy** | 90.53% | **90.83%** |
| **Test Accuracy** | 89.69% | **89.97%** |
| **Test Loss** | 0.2836 | **0.2660** |

### Why the Advanced CNN Wins
While the Baseline CNN is smaller and faster to train, it shows early signs of overfitting (training accuracy exceeds both validation and test accuracy). The **Advanced CNN** achieves higher test accuracy (**89.97%**), lower test loss (**0.2660**), and stronger generalization thanks to `BatchNormalization`, `Dropout`, and `'same'` padding—making it a much more stable choice, especially if trained for additional epochs.

*Side-by-side training and validation accuracy/loss curves are included in the notebook to visualize the learning dynamics of both models.*

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
