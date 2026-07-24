# ✍️ Handwritten Character Recognition

A personal deep learning project exploring how to recognize handwritten characters — both letters and digits — using convolutional neural networks.

## 📌 Problem Statement

Handwritten text varies wildly from person to person, yet humans read it effortlessly. This project builds a model that can identify individual handwritten characters from images, a foundational task behind technologies like document digitization, postal code readers, and form processing.

## 📊 Dataset

**[EMNIST — Balanced split](https://www.nist.gov/itl/products-and-services/emnist-dataset)** (Extended MNIST)
- 112,800 training images / 18,800 test images
- 47 character classes: digits (0-9), uppercase letters, and a merged lowercase set (merged where visually near-identical, e.g. 'o'/'O')
- 28×28 grayscale images

## 🛠️ Approach

1. **Preprocessing:** Corrected EMNIST's known image orientation quirk (images are stored transposed), normalized pixel values to 0-1, and reshaped to `(28, 28, 1)` for CNN input.
2. **Baseline Model:** Trained a `LogisticRegression` classifier directly on flattened pixel values as a quick benchmark.
3. **Deep Learning Model:** Built a Convolutional Neural Network (CNN) in Keras — two Conv2D + MaxPooling blocks, followed by dense layers with dropout for regularization.
4. **Evaluation:** Assessed both models using accuracy and a confusion matrix across all 47 character classes.

## 📈 Results

| Model | Test Accuracy |
|---|---|
| Baseline (Logistic Regression) | 62.77% |
| **CNN (Deep Learning)** | **88.19%** |

The CNN outperformed the flat-pixel baseline by over 25 percentage points — a clear demonstration of why convolutional layers matter for image data: they capture spatial patterns (strokes, curves, edges) that a model trained on raw flattened pixels simply cannot see.

Training and validation accuracy tracked closely together throughout training, with performance plateauing around epoch 8-9, indicating the model generalized well without significant overfitting.

**Sample training image (after orientation correction):**

![Sample Character](images/sample_character.png)

**Accuracy over training epochs:**

![Accuracy Plot](images/accuracy_plot.png)

**Confusion matrix (all 47 classes):**

![Confusion Matrix](images/confusion_matrix.png)

## 🔭 Future Work

- Extend to full word/sentence recognition using sequence models like CRNN (Convolutional Recurrent Neural Network), as full handwritten text requires modeling character sequences, not just isolated characters.
- Investigate specific confusion pairs (e.g., 'l'/'1'/'I', 'O'/'0') with targeted data augmentation or additional features.
- Try data augmentation (rotation, slight distortion) to improve robustness to varied handwriting styles.

## 🧰 Tech Stack

- Python
- TensorFlow / Keras (CNN)
- Scikit-learn (baseline model, metrics)
- Pandas & NumPy (data handling)
- Matplotlib & Seaborn (visualization)

## 🚀 How to Run

```bash
git clone https://github.com/maidaahh238/Handwritten_Character_Recognition.git
cd Handwritten_Character_Recognition
pip install -r requirements.txt
jupyter notebook Character_Recognition.ipynb
```

The notebook automatically downloads the EMNIST dataset via `kagglehub` — no manual download needed.

## 👤 Author

**Maidah Javed**
[LinkedIn](https://linkedin.com/in/maidah-javed-3667833a4) · [GitHub](https://github.com/maidaahh238)
