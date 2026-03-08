# 🧠 NeuroScan — Brain Tumor MRI Classifier

A deep learning web application that classifies brain MRI scans into four categories using a custom Convolutional Neural Network (CNN), with a clean web interface for real-time inference.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-3.0+-green?style=flat-square)
![Accuracy](https://img.shields.io/badge/Val%20Accuracy-92%25+-yellow?style=flat-square)

---

## 📌 Overview

NeuroScan is a 4th-year deep learning project that uses a CNN trained on over 5,700 brain MRI images to detect and classify brain tumors. The model is trained on Kaggle's GPU infrastructure and deployed locally as a Flask web application with a custom frontend.

**Classified tumor types:**

| Class | Description |
|-------|-------------|
| 🔴 Glioma | Most common primary brain tumor. Ranges from grade I (benign) to grade IV (glioblastoma). |
| 🟡 Meningioma | Grows from the meninges. Usually benign and slow-growing. |
| 🟢 No Tumor | No tumor detected in the scan. |
| 🟣 Pituitary | Forms in the pituitary gland. Typically a benign adenoma. |

---

## 🗂️ Project Structure

```
BrainTumor/
│
├── app.py                  # Flask server — run this to launch the app
├── config.py               # All paths and settings
├── predict.py              # CLI tool for single-image prediction
├── requirements.txt        # Python dependencies
│
├── models/
│   └── bestmodel.h5        # Trained model (download from Kaggle output)
│
├── frontend/
│   ├── index.html          # Web UI
│   └── test_scans/         # Sample MRI images for demo
│       ├── Tr-gl_sample1.jpg
│       ├── Tr-me_sample1.jpg
│       ├── Tr-no_sample1.jpg
│       └── ...
│
└── outputs/
    └── training_history.png
```

> **Training notebook** lives on Kaggle — see [Training](#️-training) section below.

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YourUsername/brain-tumor-classifier.git
cd brain-tumor-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the trained model
Download `bestmodel.h5` from the [Kaggle notebook output](https://www.kaggle.com/your-username/your-notebook) and place it at:
```
models/bestmodel.h5
```

### 4. Run the app
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## 🧪 Single Image Prediction (CLI)

```bash
python predict.py --image path/to/mri_scan.jpg
```

Example output:
```
Class probabilities:
  No Tumor        0.9120  ███████████████████████████
  Glioma          0.0512  ██
  Meningioma      0.0241  █
  Pituitary       0.0127

→ Predicted: No Tumor  (91.2% confidence)
```

---

## 🏋️ Training

Training is done on **Kaggle** using a free GPU (Tesla P100).

📓 **[View Training Notebook on Kaggle](https://www.kaggle.com/code/khushhiii28/neuroscan)**

### Dataset
[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar

| Split | Images |
|-------|--------|
| Train | ~4,850 (85% of Training folder) |
| Validation | ~855 (15% of Training folder) |
| Test | 1,311 |

### To retrain
1. Open the Kaggle notebook
2. The dataset is pre-attached — no uploading needed
3. Set **Accelerator → GPU P100** in Settings
4. Click **Run All**
5. Download `bestmodel.h5` from the Output panel

---

## 🧱 Model Architecture

Custom CNN built with TensorFlow/Keras:

```
Input (224 × 224 × 3)
│
├── Conv2D(16, 3×3, relu)
├── Conv2D(36, 3×3, relu)  →  MaxPool(2×2)
│
├── Conv2D(64, 3×3, relu)  →  MaxPool(2×2)
│
├── Conv2D(128, 3×3, relu) →  MaxPool(2×2)
│
├── Dropout(0.25)
├── Flatten
├── Dense(64, relu)
├── Dropout(0.25)
└── Dense(4, softmax)
```

| Parameter | Value |
|-----------|-------|
| Total params | ~5.6M |
| Optimizer | Adam |
| Loss | Categorical Crossentropy |
| Input size | 224 × 224 × 3 |
| Output classes | 4 |
| Best val accuracy | 92%+ |
| Early stopping patience | 5 epochs |

---

## 🖥️ Web Interface

The frontend is a single-page HTML/CSS/JS app served by Flask.

**Features:**
- Drag & drop or click to upload MRI scan
- Real-time classification with confidence scores
- Animated probability bars per class
- Clinical description of the predicted tumor type
- 10 downloadable sample scans to try the app without having real MRI images

---

## ⚙️ Configuration

All settings are in `config.py`:

```python
BEST_MODEL_PATH = "models/bestmodel.h5"
CLASS_NAMES     = ["Glioma", "Meningioma", "NoTumor", "Pituitary"]
IMG_SIZE        = 224
APP_PORT        = 5000
```

---

## 📦 Dependencies

```
tensorflow >= 2.13
numpy
Pillow
flask
```

Install with:
```bash
pip install -r requirements.txt
```

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It is not intended for clinical use and should not be used as a substitute for professional medical diagnosis. Always consult a qualified radiologist or medical professional.

---

## 👩‍💻 Author

**Khushi Gupta**