# Classification of Heart Sound Signals Using Machine Learning

## Project Overview
This project implements a fully modular and reproducible system for
classifying heart sound (PCG) recordings into Normal and Abnormal classes
using machine learning techniques.

The system is designed according to PhD-level biomedical signal processing
and machine learning research standards.

---

## Dataset
PhysioNet/CinC Challenge 2016 (PCG recordings)

Folder structure:
data/
 ├── training-a/
 ├── training-b/
 ├── training-c/
 ├── training-d/
 └── training-e/

Each folder contains:
- .wav files (PCG signals)
- .txt files (labels: Normal / Abnormal)

---

## System Pipeline
PCG Signal
 → Preprocessing (Bandpass Filtering, Normalization)
 → Feature Extraction (Time, Frequency, Wavelet)
 → Machine Learning Classification (SVM)
 → Evaluation (Accuracy, Sensitivity, F1-score)

---

## How to Run

### 1. Install dependencies
```bash
pip install numpy scipy librosa pywavelets scikit-learn
