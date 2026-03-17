# 🫀 ECG Heartbeat Classification - 1D Convolutional Neural Network
### Deep Learning | 1D CNN | Class Imbalance | EarlyStopping | MIT-BIH Arrhythmia Dataset

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
![CNN](https://img.shields.io/badge/Architecture-1D_CNN-purple)
![Dataset](https://img.shields.io/badge/Dataset-MIT--BIH-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Problem Statement

Cardiac arrhythmias — irregular heart rhythms — affect millions of people worldwide and can be life-threatening if not detected early. The electrocardiogram (ECG) is the primary tool for arrhythmia detection, but manual interpretation by cardiologists is time-consuming and subject to human error.

This project builds a **deep 1D Convolutional Neural Network that automatically classifies ECG heartbeats** into 5 clinical categories, enabling rapid and scalable arrhythmia screening.

> **Dataset:** MIT-BIH Arrhythmia Dataset : 87,554 training samples, 187 time steps per heartbeat  
> **Domain:** Healthcare AI / Clinical Decision Support  
> **Task:** 5-class ECG heartbeat classification  
> **Clinical priority:** Recall for arrhythmia classes - missing a dangerous beat is far worse than a false alarm

---

## 📊 Results

| Metric | Score |
|--------|:---:|
| **Test Accuracy** | **91.9%** |
| Precision (weighted) | 96.2% |
| Recall (weighted) | 91.9% |
| **F1 Score (weighted)** | **93.4%** |
| Training epochs | 48 (best: epoch 28) |
| Training samples | 87,554 |

### Per-Class Performance

| Class | Label | Precision | Recall | F1 | Support |
|-------|-------|:---:|:---:|:---:|:---:|
| 0 | Normal (N) | 1.00 | 0.91 | 0.95 | 18,118 |
| 1 | Supraventricular (S) | 0.33 | 0.89 | 0.48 | 556 |
| 2 | **Ventricular (V)** | **0.86** | **0.95** | **0.90** | 1,448 |
| 3 | Fusion (F) | 0.28 | 0.93 | 0.43 | 162 |
| 4 | Unknown (Q) | 0.96 | 0.99 | 0.98 | 1,608 |

> **Clinically appropriate trade-off:** The model prioritizes recall over precision for rare arrhythmia classes. It is safer to flag a healthy patient for review than to miss a dangerous beat. Despite Fusion beats representing only 0.7% of the data, the model achieves **93% recall** on this class.

---

## 🏗️ Model Architecture

A deep **1D CNN** with 6 convolutional blocks followed by fully connected layers:

```
Input: (187, 1) — 187 time steps, 1 channel

Conv1D(32)  → BatchNorm → LeakyReLU → MaxPool → Dropout(0.3)
Conv1D(64)  → BatchNorm → LeakyReLU → MaxPool → Dropout(0.3)
Conv1D(128) → BatchNorm → LeakyReLU → MaxPool → Dropout(0.3)
Conv1D(256) → BatchNorm → LeakyReLU → MaxPool → Dropout(0.3)
Conv1D(512) → BatchNorm → LeakyReLU → MaxPool → Dropout(0.4)
Conv1D(512) → BatchNorm → LeakyReLU → MaxPool → Dropout(0.4)

Flatten
Dense(1024) → BatchNorm → LeakyReLU
Dense(512)  → BatchNorm → LeakyReLU
Dense(5, softmax) — output
```

**Key design choices:**
- Filters increase progressively (32 → 512) - early layers detect local signal features, deeper layers detect complex arrhythmia patterns
- **BatchNormalization** stabilizes training and allows higher learning rates
- **LeakyReLU(0.3)** prevents dying neurons in deep networks
- **Dropout(0.3/0.4)** prevents overfitting on the large training set
- **Adam optimizer** with `sparse_categorical_crossentropy` loss

---

## ⚖️ Handling Class Imbalance

The dataset is severely imbalanced — Normal beats represent 82.8% of all samples while Fusion beats are only 0.7%:

| Class | % of Data | Class Weight |
|-------|:---:|:---:|
| 0 — Normal (N) | 82.8% | 0.242 - downweighted |
| 1 — Supraventricular (S) | 2.5% | 7.879 - upweighted ~8x |
| 2 — Ventricular (V) | 6.6% | 3.026 - upweighted ~3x |
| 3 — Fusion (F) | 0.7% | 27.307 - upweighted ~27x |
| 4 — Unknown (Q) | 7.3% | 2.723 - upweighted ~3x |

Class weights are passed to `model.fit()` so that the loss function penalizes mistakes on rare arrhythmia classes much more heavily than mistakes on Normal beats.

---

## 🧠 Key Technical Decisions

### ✅ Three-Way Split (Train / Validation / Test)
The MIT-BIH dataset comes with an official train/test split to prevent patient data leakage. The training set is further split into train (80%) and validation (20%) for monitoring during training. This replaces cross-validation - with 87K samples, a single stratified split gives highly stable estimates.

### ✅ EarlyStopping + ReduceLROnPlateau
- **EarlyStopping** (patience=20): stops training when validation loss stops improving, restoring the best weights automatically - model stopped at epoch 48, best weights from epoch 28
- **ReduceLROnPlateau**: halves the learning rate when validation loss plateaus - learning rate reduced from 0.001 down to 2.56e-9 across training, enabling fine-grained convergence

### ✅ StandardScaler — fit on train only
Scaler is fit exclusively on training data and applied to validation and test sets - preventing data leakage from future samples into the normalization step.

### ✅ 1D CNN for Time-Series Signals
Conv1D layers treat each heartbeat as a 1D signal with 187 time steps. The sliding kernel detects local patterns (peaks, slopes, waveform shapes) at different positions in the signal - directly analogous to how cardiologists visually inspect waveform morphology.

---

## 🔑 Key Findings

1. **1D CNN is highly effective** : 91.9% accuracy on 21,892 real clinical test samples
2. **Class weighting solved the imbalance** : Fusion beats (0.7% of data) achieve 93% recall despite being 112x rarer than Normal beats
3. **Deep architecture generalizes well** : validation accuracy closely tracks training accuracy, confirming BatchNorm + Dropout prevent overfitting
4. **Ventricular beats detected with 95% recall** : a clinically dangerous class caught reliably
5. **Normal beats: 100% precision** : no healthy patient is misclassified as sick

---

## 💊 Clinical Significance

- **Ventricular ectopic beats (V)** : which can trigger life-threatening ventricular fibrillation - are detected with 95% recall
- The model processes one heartbeat in milliseconds, enabling **real-time arrhythmia screening**
- **Normal beats have 100% precision** : every patient predicted as healthy truly is healthy
- Patient-level explanations via Grad-CAM can show cardiologists which signal regions triggered the flag

---

## 📁 Project Structure

```
ECG_Heartbeat_Classification/
├── ECG_Heartbeat_Classification.ipynb         # Main notebook (fully executed)
├── README.md
├── mit-bih-arrhythmia-database-1.0.0/         # MIT-BIH raw database (used for CSV extraction)
```

> The model is trained on `mitbih_train.csv` and `mitbih_test.csv` extracted from the
> MIT-BIH database.

```

## 📂 Dataset

This project uses the following ECG datasets:

1. **MIT-BIH Arrhythmia Database (v1.0.0)** – [Download here](https://www.physionet.org/content/mitdb/1.0.0/)  
2. **PTB Diagnostic ECG Database (v1.0.0)** – [Download here](https://www.physionet.org/content/ptbdb/1.0.0/)

> Dataset source: [MIT-BIH Arrhythmia Dataset on Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)

---

## ⚙️ How to Run

```bash
# 1. Clone
git clone https://github.com/hananefellah/ECG_Heartbeat_Classification
cd ECG_Heartbeat_Classification

# 2. Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow

# 3. Place dataset files in the project folder
# mitbih_train.csv and mitbih_test.csv

# 4. Run
jupyter notebook ECG_Heartbeat_Classification.ipynb
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core language |
| TensorFlow / Keras | Deep learning framework |
| NumPy / Pandas | Data manipulation |
| Scikit-learn | Preprocessing, class weights, metrics |
| Matplotlib / Seaborn | Visualizations |

---

## 🚀 Future Work

- [ ] Add Grad-CAM visualization to show which signal regions the CNN focuses on per class
- [ ] Experiment with Transformer-based architecture (ViT for 1D signals)
- [ ] Deploy as a real-time ECG monitoring API with FastAPI
- [ ] Validate on the PTB Diagnostic database for cross-dataset generalization
- [ ] Explore data augmentation (signal shifting, noise injection) for rare classes

---
## 📄 License

MIT License


## 👩‍💻 Author

**Fellah Hanane** - Data Scientist  
🌐 [GitHub](https://github.com/hananefellah) 
📧 Email: hananefellah35@gmail.com

· Open to Remote Roles