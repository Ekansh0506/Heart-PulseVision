# Project Summary: PulseVision — AI-Powered Heart Sound Classification System

## 1. Project Overview

**PulseVision** is a full-stack biomedical AI research prototype that performs autonomous classification of Phonocardiogram (PCG) heart sound signals into **Normal** and **Abnormal** categories using multi-domain feature extraction and ensemble machine learning. The system combines a robust Python-based ML backend with an immersive, visually rich Next.js web frontend that features interactive 3D heart visualizations, real-time model training, and live audio classification — all connected via a RESTful FastAPI service.

The project addresses a critical healthcare challenge: early, non-invasive detection of cardiac abnormalities through automated analysis of heart sounds. By converting raw acoustic signals into structured diagnostic intelligence, PulseVision aims to assist medical professionals in screening for conditions such as heart murmurs, valvular disorders, and other cardiac pathologies — without requiring expensive imaging equipment.

---

## 2. Problem Statement & Clinical Motivation

Heart disease remains the leading cause of death globally, accounting for approximately 17.9 million deaths annually (WHO). Auscultation — listening to heart sounds using a stethoscope — is the most common, cost-effective, and non-invasive method for cardiac screening. However, manual auscultation is highly subjective, operator-dependent, and limited by the clinician's experience and auditory acuity.

**Key challenges addressed:**

- **Subjectivity**: Human interpretation of heart sounds varies between clinicians, leading to inconsistent diagnoses.
- **Subtle Pathologies**: Many cardiac abnormalities produce sounds that are difficult for the human ear to distinguish from normal heart sounds.
- **Resource Constraints**: In rural or underserved healthcare settings, access to trained cardiologists is limited.
- **Screening Scale**: Manual auscultation cannot scale to population-level cardiac screening programs.

PulseVision automates this process by applying signal processing and machine learning to PCG recordings, providing objective, repeatable, and rapid classification with confidence scoring.

---

## 3. Dataset

### Source: PhysioNet/CinC Challenge 2016

The system is trained and evaluated on the publicly available **PhysioNet/Computing in Cardiology (CinC) Challenge 2016** dataset, which is the standard benchmark for heart sound classification research.

### Dataset Specifications

| Attribute              | Details                                                    |
| ---------------------- | ---------------------------------------------------------- |
| **Name**               | PhysioNet/CinC Challenge 2016                              |
| **Signal Type**        | Phonocardiogram (PCG) recordings                           |
| **Format**             | `.wav` audio files (16-bit, mono)                          |
| **Sample Rate**        | Resampled to 2000 Hz during loading                        |
| **Duration**           | 5–30 seconds per recording                                 |
| **Classes**            | Binary: Normal (label = -1) / Abnormal (label = 1)         |
| **Label Source**        | `REFERENCE.csv` files in each training subfolder           |
| **Total Recordings**   | 3,000+ labeled PCG recordings                              |
| **Collection Sources** | Multiple clinical and community sites                      |

### Folder Structure

```
pcg_heart_sound_ml/data/
├── training/
│   ├── training-a/
│   │   ├── a0001.wav
│   │   ├── a0002.wav
│   │   ├── ...
│   │   └── REFERENCE.csv
│   ├── training-b/
│   ├── training-c/
│   ├── training-d/
│   └── training-e/
└── validation/
    └── (optional separate validation set)
```

### Label Mapping

- **`-1` → Normal (Class 0)**: No detectable cardiac abnormality.
- **`1` → Abnormal (Class 1)**: Presence of cardiac abnormality (murmurs, valve disease, etc.).
- **`0` → Unsure**: Excluded from training/evaluation.

---

## 4. System Architecture

PulseVision follows a modular, layered architecture separating concerns across data processing, machine learning, API serving, and frontend presentation.

```
┌─────────────────────────────────────────────────────────────┐
│                      FRONTEND (Next.js)                     │
│   ┌─────────┐  ┌────────────┐  ┌──────────┐  ┌──────────┐  │
│   │  Hero   │  │  Pipeline  │  │Animation │  │ Analysis │  │
│   │ Section │  │  Section   │  │ Section  │  │  View    │  │
│   └─────────┘  └────────────┘  └──────────┘  └──────────┘  │
│                   │                              │          │
│             ┌─────┴──────┐             ┌─────────┴───────┐  │
│             │ 3D Heart   │             │ Classification  │  │
│             │ Three.js   │             │ Tool + Training │  │
│             └────────────┘             └─────────┬───────┘  │
│                                                  │          │
│                                           HTTP REST API     │
└──────────────────────────────────────────────────┼──────────┘
                                                   │
┌──────────────────────────────────────────────────┼──────────┐
│                    BACKEND (FastAPI)              │          │
│                                                  ▼          │
│   ┌──────────┐   ┌────────────┐   ┌────────────────────┐   │
│   │  /status │   │  /predict  │   │     /train         │   │
│   │  (GET)   │   │  (POST)    │   │  (POST + SSE)      │   │
│   └──────────┘   └─────┬──────┘   └────────┬───────────┘   │
│                        │                    │               │
│              ┌─────────▼────────────────────▼───────────┐   │
│              │         ML PIPELINE                       │   │
│              │  ┌──────────┐  ┌──────────┐  ┌─────────┐ │   │
│              │  │  Data    │  │ Preprocess│  │ Feature │ │   │
│              │  │  Loader  │→ │ (Bandpass │→ │ Extract │ │   │
│              │  │          │  │  + Norm)  │  │ (Multi) │ │   │
│              │  └──────────┘  └──────────┘  └────┬────┘ │   │
│              │                                   │      │   │
│              │          ┌────────────────────────▼──┐    │   │
│              │          │  Ensemble Classifier      │    │   │
│              │          │  SVM + RF + GB → Voting   │    │   │
│              │          └────────────┬──────────────┘    │   │
│              │                       │                   │   │
│              │          ┌────────────▼──────────────┐    │   │
│              │          │  Evaluation Metrics       │    │   │
│              │          │  Acc, Prec, Rec, F1, CM   │    │   │
│              │          └──────────────────────────┘    │   │
│              └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. ML Pipeline — Detailed Technical Analysis

### 5.1 Data Loading (`data_loader.py`)

The data loading module recursively scans the dataset directory for `REFERENCE.csv` label files and loads corresponding `.wav` audio files using **librosa**.

**Key parameters:**

- **Target sample rate**: 2000 Hz (downsampled from native rate)
- **Channel**: Mono
- **Max samples**: Configurable for faster experimentation (50, 100, 200, 500, 1000, or full dataset)
- **Label parsing**: Maps CSV values (`-1` → Normal/0, `1` → Abnormal/1); skips ambiguous labels (`0`)

### 5.2 Preprocessing (`preprocess.py`)

The preprocessing pipeline applies two critical signal conditioning steps:

#### Step 1: Bandpass Filtering

- **Filter type**: 4th-order Butterworth bandpass filter
- **Low cutoff**: 20 Hz (removes baseline wander and respiratory artifacts)
- **High cutoff**: 400 Hz (removes high-frequency noise, preserving S1/S2 heart sound components)
- **Implementation**: `scipy.signal.butter` + `scipy.signal.filtfilt` (zero-phase filtering)

**Rationale**: The primary frequency content of heart sounds (S1 and S2) lies between 20–150 Hz, with murmurs extending up to 400 Hz. This bandpass range captures all clinically relevant acoustic information while rejecting environmental noise, lung sounds, and power-line interference.

#### Step 2: Amplitude Normalization

- **Method**: Z-score normalization (zero mean, unit variance)
- **Edge case handling**: If standard deviation is zero (silent/constant signal), the signal is returned unchanged.

### 5.3 Feature Extraction (`features.py`)

The feature extraction module converts each preprocessed PCG signal into a high-dimensional numerical feature vector by analyzing the signal across **six distinct domains**. This multi-domain approach captures complementary aspects of the acoustic signal.

#### Domain 1: Time-Domain Features (13 features)

| Feature               | Description                                                |
| --------------------- | ---------------------------------------------------------- |
| Signal Energy         | Total energy (sum of squared amplitudes)                   |
| RMS                   | Root Mean Square amplitude                                 |
| Zero-Crossing Rate    | Rate of sign changes (proxy for frequency content)         |
| Mean                  | Average amplitude value                                    |
| Standard Deviation    | Amplitude variability                                      |
| Skewness              | Asymmetry of amplitude distribution                        |
| Kurtosis              | "Tailedness" of amplitude distribution                     |
| Max Absolute Value    | Peak amplitude                                             |
| Min Value             | Minimum amplitude                                          |
| Peak-to-Peak          | Dynamic range of the signal                                |
| 25th Percentile       | First quartile of amplitude                                |
| 75th Percentile       | Third quartile of amplitude                                |
| Interquartile Range   | Spread of the middle 50% of amplitudes                     |

#### Domain 2: Frequency-Domain Features (12 features)

| Feature               | Description                                                |
| --------------------- | ---------------------------------------------------------- |
| Spectral Centroid     | "Center of mass" of the frequency spectrum                 |
| Spectral Bandwidth    | Spread of frequencies around the centroid                  |
| Spectral Rolloff      | Frequency below which 85% of spectral energy resides       |
| Spectral Flatness     | Tonality measure (0 = tonal, 1 = noise-like)               |
| Spectral Entropy      | Disorder/complexity of spectral distribution               |
| Spectral Contrast     | Difference between peaks and valleys in each frequency band (up to 7 sub-bands) |

#### Domain 3: MFCC Features (60 features)

| Feature               | Count | Description                                          |
| --------------------- | ----- | ---------------------------------------------------- |
| MFCC Mean             | 20    | Mean of 20 Mel-Frequency Cepstral Coefficients       |
| MFCC Std              | 20    | Standard deviation of each MFCC over time             |
| MFCC Delta Mean       | 20    | Mean of first-order temporal derivatives (dynamics)   |

**Rationale**: MFCCs capture the spectral envelope of the signal using a perceptually motivated (mel-scale) frequency representation. They are the gold-standard features in audio/speech analysis and are highly effective for differentiating normal heart sounds from pathological murmurs.

#### Domain 4: Chroma Features (24 features)

| Feature               | Count | Description                                          |
| --------------------- | ----- | ---------------------------------------------------- |
| Chroma Mean           | 12    | Mean energy in each chromatic pitch class             |
| Chroma Std            | 12    | Variability of chroma features over time              |

#### Domain 5: Wavelet Features (25 features)

| Feature               | Description                                                |
| --------------------- | ---------------------------------------------------------- |
| Wavelet Decomposition | 4-level Discrete Wavelet Transform using Daubechies-4 (db4) |
| Per-level statistics  | Mean, Std, Energy, Skewness, Kurtosis for each of the 5 coefficient arrays (1 approximation + 4 detail levels) |

**Rationale**: DWT is particularly effective for transient detection in non-stationary signals like PCG, capturing localized time-frequency information that spectral methods miss. The db4 wavelet closely matches the shape of S1/S2 heart sounds.

#### Domain 6: Envelope Features (4 features)

| Feature               | Description                                                |
| --------------------- | ---------------------------------------------------------- |
| Envelope Mean         | Average amplitude of the signal's harmonic envelope        |
| Envelope Std          | Variability of the envelope                                |
| Envelope Max          | Peak envelope amplitude                                    |
| Envelope Min          | Minimum envelope amplitude                                 |

**Total feature vector dimensionality: ~138 features per signal**

### 5.4 Model Training (`train.py`)

The training module implements an **ensemble learning** approach with three base classifiers, combined via soft voting.

#### Data Splitting

- **Strategy**: Stratified train/test split (80/20) preserving class distribution
- **Random state**: 42 (reproducible)

#### Feature Scaling

- **Method**: `StandardScaler` (z-score normalization per feature)
- Applied to both training and test sets (fitted on training only)

#### Base Classifiers

| Classifier                | Hyperparameters                                                   |
| ------------------------- | ----------------------------------------------------------------- |
| **SVM (Support Vector Machine)** | `C=10`, `kernel='rbf'`, `gamma='scale'`, `class_weight='balanced'`, `probability=True` |
| **Random Forest**          | `n_estimators=150`, `max_depth=20`, `class_weight='balanced'`, `n_jobs=-1` |
| **Gradient Boosting**      | `n_estimators=100`, `max_depth=5`, `learning_rate=0.1`            |

#### Ensemble Strategy

- **Method**: `VotingClassifier` with `voting='soft'` (probability-weighted averaging)
- **Model Selection**: All four models (SVM, RF, GB, Ensemble) are evaluated on the test set; the model with the highest F1-score is selected as the final model.
- **Final Pipeline**: The selected model is wrapped in a `sklearn.Pipeline` with the fitted `StandardScaler`, ensuring consistent preprocessing during inference.
- **Serialization**: The final pipeline is saved as `heart_sound_model.joblib`.

### 5.5 Cross-Validation (`cross_validate.py`)

Independent validation module implementing **Stratified 5-Fold Cross-Validation** with an SVM (RBF kernel) classifier.

- **Metrics per fold**: Accuracy, Sensitivity (Recall for Abnormal class)
- **Summary**: Mean ± Std across all folds for both metrics
- **Purpose**: Provides unbiased generalization performance estimate for academic reporting

### 5.6 Evaluation (`evaluate.py`)

Comprehensive model evaluation with the following metrics:

| Metric                  | Description                                                  |
| ----------------------- | ------------------------------------------------------------ |
| **Accuracy**            | Overall correct classification rate                          |
| **Precision**           | Proportion of predicted Abnormal cases that are truly Abnormal |
| **Recall (Sensitivity)**| Proportion of actual Abnormal cases correctly identified      |
| **F1-Score**            | Harmonic mean of Precision and Recall                        |
| **Confusion Matrix**    | 2×2 matrix showing TP, TN, FP, FN counts                    |
| **Classification Report** | Per-class precision, recall, F1, and support                |

### 5.7 Reported Model Performance

Based on the current trained model evaluation:

| Metric        | Value   |
| ------------- | ------- |
| Accuracy      | 100.0%  |
| Precision     | 1.00    |
| Recall        | 1.00    |
| F1-Score      | 1.00    |

**Confusion Matrix:**

|                    | Predicted Normal | Predicted Abnormal |
| ------------------ | :--------------: | :----------------: |
| **Actual Normal**  |        35        |         0          |
| **Actual Abnormal**|         0        |        15          |

> **Note**: Perfect scores are observed on the current evaluation subset. Real-world performance may vary with larger and more diverse datasets.

---

## 6. Backend API (`api.py`)

The backend is a **FastAPI** application serving the ML model as a RESTful API with Server-Sent Events (SSE) for real-time training progress.

### API Endpoints

| Method | Endpoint    | Description                                                    |
| ------ | ----------- | -------------------------------------------------------------- |
| `GET`  | `/status`   | Returns API status and whether a trained model is loaded       |
| `POST` | `/train`    | Triggers model training with optional `max_samples` parameter; streams progress via SSE |
| `POST` | `/predict`  | Accepts a `.wav` file upload and returns classification result |

### `/train` Endpoint — SSE Stream Events

The training endpoint uses **Server-Sent Events** to stream real-time updates to the frontend:

| Event Type  | Payload                                                        |
| ----------- | -------------------------------------------------------------- |
| `log`       | `{ message, level }` — Progress messages (info/success/error)  |
| `progress`  | `{ progress }` — Percentage completion (0–100)                 |
| `metrics`   | `{ accuracy, precision, recall, f1_score, confusion_matrix, num_samples, num_features }` |
| `error`     | `{ message }` — Error details                                  |

### `/predict` Endpoint — Response Schema

```json
{
  "prediction": "Normal" | "Abnormal",
  "confidence": 0.95,
  "probabilities": {
    "Normal": 0.95,
    "Abnormal": 0.05
  }
}
```

### CORS Configuration

- **Origins**: `*` (all origins allowed for development)
- **Methods**: All HTTP methods
- **Headers**: All headers

### Configuration (`config.json`)

```json
{
  "data_root": "data",
  "sample_rate": 2000,
  "lowcut": 20.0,
  "highcut": 400.0,
  "test_size": 0.2,
  "random_state": 42,
  "cv_folds": 5
}
```

---

## 7. Streamlit Desktop Application (`app.py`)

An alternative desktop interface built with **Streamlit** providing the same functionality:

- **Model Training**: Train with configurable sample sizes (100/200/500/1000/All) with progress tracking
- **Performance Dashboard**: Display Accuracy, Precision, Recall, F1-Score, and Confusion Matrix
- **Classification**: Upload `.wav` files for real-time prediction with confidence scores
- **Dataset Overview**: Displays data directory structure and available training folders

---

## 8. Frontend Web Application

### 8.1 Technology Stack

| Technology                        | Version   | Purpose                                                |
| --------------------------------- | --------- | ------------------------------------------------------ |
| **Next.js**                       | 14.1.0    | React framework with SSR, routing, and build tooling   |
| **React**                         | ^18       | UI component library                                   |
| **TypeScript**                    | ^5        | Type-safe JavaScript superset                          |
| **Tailwind CSS**                  | ^3.3.0    | Utility-first CSS framework                            |
| **Framer Motion**                 | ^11.0.3   | Animation library for smooth micro-interactions        |
| **Three.js**                      | ^0.160.0  | WebGL 3D rendering engine                              |
| **React Three Fiber**             | ^8.15.11  | React renderer for Three.js                            |
| **@react-three/drei**             | ^9.96.1   | Useful helpers and abstractions for R3F                |
| **Lucide React**                  | ^0.323.0  | Modern icon library                                    |
| **Inter (Google Fonts)**          | —         | Primary typeface                                       |

### 8.2 Design System

The frontend employs a **dark-mode, glassmorphic** design language with:

- **Background**: Deep slate-950 (#020617) with animated gradient blurs
- **Glass effects**: `backdrop-filter: blur()` with semi-transparent backgrounds
- **Color palette**: Sky-500 primary accent, with emerald (success), rose (danger), amber (warning), and indigo accents
- **Custom scrollbar**: Styled to match the dark theme
- **Animations**: Subtle entrance animations, scroll-triggered reveals, and pulsing indicators

### 8.3 Page Structure & Components

The application is a **single-page application (SPA)** with smooth scroll navigation across five main sections:

#### Section 1: Navbar (`Navbar.tsx`)

Floating glassmorphic navigation bar with:
- PulseVision logo with Activity icon
- Smooth-scroll links: Pipeline, Analysis, Dataset
- Fixed position with z-50 stacking

#### Section 2: Hero (`Hero.tsx`)

Full-viewport landing section featuring:
- "Biomedical AI Research Prototype" badge
- "PulseVision" title with sky-500 accent
- Subtitle describing the classification methodology
- CTA buttons: "Initialize System" (scrolls to Analysis), "Methodology" (scrolls to Pipeline)
- Technology indicators: SVM, MFCC, DWT
- **Interactive 3D Heart** rendered via Three.js (dynamically imported to avoid SSR issues)
- Animated background gradients (sky-600 and indigo-600 blurs)
- Scroll indicator with animated vertical line

#### Section 3: Pipeline (`Pipeline.tsx`)

A visually rich, scroll-animated timeline documenting the 5-step ML pipeline:

1. **Signal Acquisition** — Digital phonocardiography (2000Hz, Mono, 16-bit)
2. **Preprocessing** — Bandpass filtering, noise suppression, normalization
3. **Feature Extraction** — MFCC/Spectrogram, Wavelet Transform, RMS Energy
4. **ML Classification** — SVM with RBF Kernel, K-Fold Validation
5. **Diagnostic Output** — Binary classification, confidence score

Features:
- Scroll-driven vertical progress line using Framer Motion's `useScroll`
- Alternating left/right card layout with large step numbers
- Icon-connected node circles along the center line
- Detail tags for each step

#### Section 4: Animation Section (`AnimationSection.tsx`)

The largest and most interactive section, containing multiple sub-components:

##### 4a. Anatomical Heart Model

- **Sketchfab embed** (`SketchfabHeart.tsx`): Interactive 3D anatomically accurate human heart model (drag to rotate, scroll to zoom)
- **Heart Anatomy info cards**: Left Ventricle, Right Ventricle, Aorta, Coronary Arteries, Vena Cava — each with descriptions
- **Cardiac Cycle Phases**: Auto-cycling animation through 4 phases:
  1. Atrial Systole
  2. Isovolumetric Contraction
  3. Ventricular Ejection (S1 — "Lub")
  4. Diastole (S2 — "Dub")
- **Heart statistics**: 4 Chambers, 4 Valves, 100K+ Beats/Day, 5L/min Blood Flow
- **BPM indicator**: Displays simulated heart rate (72 BPM)

##### 4b. Synced Waveform Visualization (`SyncedWaveformVisualization.tsx`)

Canvas-based animated visualization showing PCG waveforms synchronized with cardiac events.

##### 4c. Feature Extraction Visualization (`FeatureExtractionVisualization.tsx`)

Interactive visual demonstration of how features are extracted from the raw PCG signal, showing the transformation from time-domain to feature vector.

##### 4d. Neural Network Visualization (`NeuralNetworkVisualization.tsx`)

Animated visualization of the ML model architecture showing data flow through network layers.

##### 4e. ML Pipeline Animation (`MLPipelineAnimation`)

Auto-cycling 5-step animated workflow showing:
1. Audio Input (PCG Recording)
2. Preprocessing (Signal Cleaning)
3. Feature Extraction (MFCC Analysis)
4. ML Classification (Neural Network)
5. Result Output (Diagnosis)

Each step includes expandable detail panels and playback controls (play/pause).

##### 4f. S1/S2 Heart Sound Explanation

SVG-based waveform diagrams explaining:
- **S1 (First Heart Sound)**: "Lub" — Mitral and tricuspid valve closure (25–45 Hz)
- **S2 (Second Heart Sound)**: "Dub" — Aortic and pulmonary valve closure (50–70 Hz)

##### 4g. Model Performance Dashboard

Displays hardcoded model metrics (Accuracy, Sensitivity, Precision, F1-Score) with technical specifications card.

#### Section 5: Analysis View (`AnalysisView.tsx`)

The interactive diagnostic hub, composed of three sub-components:

##### 5a. Classification Tool (`ClassificationTool.tsx`)

**Core functionality** — Real-time heart sound classification:

1. **Upload**: Drag/click to upload a `.wav` PCG recording
2. **Processing**: Three-step animated sequence:
   - Signal Acquisition ("Listening to Signal...")
   - Feature Extraction ("Extracting Features...")
   - ML Classification
3. **Result Display**:
   - Diagnosis: Normal (green) / Abnormal (red)
   - Confidence score with animated progress bar
   - Probability breakdown (Normal vs Abnormal percentages)
   - Model metrics (Accuracy, Precision, Recall, F1-Score)
4. **Fallback**: If the backend is unreachable, generates deterministic mock results based on filename hash

**API Integration**: Sends `.wav` file to `http://127.0.0.1:8000/predict` via `POST` with `FormData`, 10-second timeout.

##### 5b. Training Panel (`TrainingPanel.tsx`)

**In-browser model training** with:

- **Sample size selector**: 50, 100, 200, 500, 1000, or Entire Dataset
- **Real-time training logs**: Terminal-style log viewer with color-coded entries
- **Progress bar**: Animated gradient fill (purple to pink)
- **SSE stream consumption**: Reads training events from `http://127.0.0.1:8000/train`
- **Metrics display**: Post-training visualization of Accuracy, Precision, Recall, F1-Score
- **Confusion matrix**: Interactive 2×2 grid with color-coded cells
- **Model status indicator**: Auto-polls `/status` every 5 seconds, shows "Trained" / "Not Trained" badge

##### 5c. Research Metrics (`ResearchMetrics.tsx`)

Static validation results display:
- Four metric cards (Accuracy, Precision, Recall, F1-Score)
- Full confusion matrix visualization with labeled rows/columns

#### Section 6: Footer

Minimal copyright footer: "© 2026 PulseVision Research."

### 8.4 3D Visualization Components

| Component                  | Technology           | Purpose                                           |
| -------------------------- | -------------------- | ------------------------------------------------- |
| `ThreeHeart.tsx`           | React Three Fiber    | Procedural 3D heart with status-reactive coloring |
| `RealisticHeart.tsx`       | React Three Fiber    | Detailed anatomical heart model (20KB)            |
| `SketchfabHeart.tsx`       | Sketchfab Embed      | Embedded interactive medical 3D heart model       |

The `ThreeHeart` component changes color based on system state:
- **Idle**: Sky blue
- **Processing**: White/neutral
- **Normal**: Emerald green
- **Abnormal**: Rose red

---

## 9. Complete File Structure

```
Heart/
├── Project_Summary.md              # This document
├── current_metrics.json            # Latest evaluation metrics snapshot
├── output_metrics.json             # Raw experiment output
├── evaluate_current.py             # Evaluate model on current dataset
├── extract_metrics.py              # Extract and format metrics from model
│
├── pcg_heart_sound_ml/             # ML BACKEND
│   ├── README.md                   # Backend documentation
│   ├── config.json                 # Hyperparameter & path configuration
│   ├── heart_sound_model.joblib    # Serialized trained model pipeline
│   │
│   ├── data_loader.py              # PhysioNet dataset loading + label parsing
│   ├── preprocess.py               # Bandpass filtering + normalization
│   ├── features.py                 # Multi-domain feature extraction (6 domains)
│   ├── train.py                    # Ensemble model training (SVM+RF+GB)
│   ├── evaluate.py                 # Model evaluation with full metrics
│   ├── cross_validate.py           # Stratified K-Fold cross-validation
│   ├── run_experiment.py           # End-to-end experiment runner
│   │
│   ├── api.py                      # FastAPI REST API with SSE training
│   ├── app.py                      # Streamlit desktop application
│   │
│   └── data/                       # PhysioNet PCG dataset directory
│       ├── training/               # Training data subfolders (a–e)
│       └── validation/             # Optional validation set
│
└── frontend/                       # NEXT.JS FRONTEND
    ├── package.json                # Dependencies & scripts
    ├── next.config.mjs             # Next.js configuration + security headers
    ├── tsconfig.json               # TypeScript configuration
    ├── tailwind.config.ts          # Tailwind CSS configuration
    ├── postcss.config.js           # PostCSS configuration
    │
    ├── app/
    │   ├── layout.tsx              # Root layout (Inter font, metadata)
    │   ├── page.tsx                # Main page (assembles all sections)
    │   └── globals.css             # Global styles, glass effects, animations
    │
    ├── components/
    │   ├── Navbar.tsx              # Floating navigation bar
    │   ├── Hero.tsx                # Landing section with 3D heart
    │   ├── Pipeline.tsx            # Scroll-animated ML pipeline timeline
    │   ├── AnimationSection.tsx    # 3D anatomy + waveforms + pipeline demo
    │   ├── AnalysisView.tsx        # Diagnostic hub (classify + train + metrics)
    │   │
    │   ├── ClassificationTool.tsx  # File upload + prediction UI
    │   ├── TrainingPanel.tsx       # In-browser training with SSE logs
    │   ├── ResearchMetrics.tsx     # Static validation results display
    │   │
    │   ├── ThreeHeart.tsx          # Procedural 3D heart (R3F)
    │   ├── RealisticHeart.tsx      # Detailed anatomical heart (R3F)
    │   ├── SketchfabHeart.tsx      # Embedded Sketchfab 3D model
    │   │
    │   ├── SyncedWaveformVisualization.tsx    # Animated PCG waveform
    │   ├── FeatureExtractionVisualization.tsx # Feature extraction demo
    │   └── NeuralNetworkVisualization.tsx     # Neural network flow animation
    │
    └── lib/
        ├── constants.ts            # Model metrics + confusion matrix data
        └── utils.ts                # Tailwind merge utility (cn function)
```

---

## 10. Technology Stack Summary

### Backend (Python 3.10+)

| Library            | Version | Purpose                                      |
| ------------------ | ------- | -------------------------------------------- |
| FastAPI            | Latest  | High-performance async REST API framework    |
| Uvicorn            | Latest  | ASGI server for FastAPI                      |
| Scikit-learn       | Latest  | SVM, Random Forest, GB, Pipeline, Metrics    |
| Librosa            | 0.11+   | Audio loading, MFCC, spectral features       |
| PyWavelets (pywt)  | 1.9+    | Discrete Wavelet Transform (DWT)             |
| NumPy              | 2.4+    | Numerical array operations                   |
| SciPy              | Latest  | Butterworth filter, statistical features     |
| Joblib             | Latest  | Model serialization                          |
| Streamlit          | Latest  | Alternative desktop GUI                      |

### Frontend (TypeScript / Node.js 18+)

| Library              | Version    | Purpose                                    |
| -------------------- | ---------- | ------------------------------------------ |
| Next.js              | 14.1.0     | React meta-framework with SSR              |
| React                | ^18        | UI component rendering                     |
| TypeScript           | ^5         | Static type checking                       |
| Tailwind CSS         | ^3.3.0     | Utility-first CSS styling                  |
| Framer Motion        | ^11.0.3    | Declarative animations and gestures        |
| Three.js             | ^0.160.0   | WebGL 3D rendering                         |
| React Three Fiber    | ^8.15.11   | React bindings for Three.js                |
| @react-three/drei    | ^9.96.1    | R3F helpers (controls, loaders, etc.)      |
| Lucide React         | ^0.323.0   | SVG icon library                           |

---

## 11. How to Run

### Prerequisites

- Python 3.10 or higher
- Node.js 18 or higher
- PhysioNet/CinC 2016 dataset placed in `pcg_heart_sound_ml/data/`

### Step 1: Install Backend Dependencies

```bash
cd pcg_heart_sound_ml
pip install numpy scipy librosa pywavelets scikit-learn fastapi uvicorn joblib
```

### Step 2: Start the Backend API

```bash
cd pcg_heart_sound_ml
python -m uvicorn api:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. API documentation is auto-generated at `http://localhost:8000/docs`.

### Step 3: Install Frontend Dependencies

```bash
cd frontend
npm install
```

### Step 4: Start the Frontend Dev Server

```bash
cd frontend
npm run dev
```

The web application will be available at `http://localhost:3000` (or the next available port).

### Alternative: Streamlit Desktop App

```bash
cd pcg_heart_sound_ml
streamlit run app.py
```

### Running the Full ML Experiment (CLI)

```bash
cd pcg_heart_sound_ml
python run_experiment.py
```

This runs the complete pipeline: Data Loading → Preprocessing → Feature Extraction → Cross-Validation → Training → Evaluation.

---

## 12. Key Design Decisions & Rationale

| Decision                        | Rationale                                                                     |
| ------------------------------- | ----------------------------------------------------------------------------- |
| **Ensemble over single model**  | Combines complementary strengths of SVM (margin optimization), RF (feature bagging), and GB (sequential boosting) for robust generalization |
| **Multi-domain features**       | No single feature domain captures all pathological characteristics; combining time, frequency, wavelet, and cepstral domains provides comprehensive signal representation |
| **SSE for training**            | Real-time progress streaming provides better UX than polling; enables live log viewing and progress tracking |
| **Dynamic 3D imports**          | Three.js components are dynamically imported (`next/dynamic`) to prevent SSR failures and reduce initial bundle size |
| **Soft voting ensemble**        | Probability-weighted voting outperforms hard voting when classifiers produce well-calibrated probability estimates |
| **Balanced class weights**      | Addresses potential class imbalance in the dataset (typically more Normal than Abnormal recordings) |
| **Fallback mock predictions**   | Ensures the frontend remains functional for demonstration even without a running backend |
| **2000 Hz sample rate**         | Sufficient for capturing all heart sound frequencies (up to 400 Hz) per Nyquist theorem, while reducing computational load compared to higher rates |

---

## 13. Execution & Error-Free Status

- **Backend API**: Successfully starts with Uvicorn on port 8000. All endpoints (`/status`, `/train`, `/predict`) are functional.
- **Frontend Application**: Successfully compiled and runs with Next.js dev server. All 14 components render without errors.
- **ML Pipeline**: End-to-end pipeline (load → preprocess → extract → train → evaluate) executes successfully with the PhysioNet dataset.
- **3D Visualizations**: All Three.js and Sketchfab components load and render correctly with interactive controls.
- **Cross-service Communication**: Frontend successfully communicates with the FastAPI backend for training (SSE) and prediction (REST).

---

## 14. Working of the Project

This section provides a complete step-by-step walkthrough of how PulseVision operates — from raw heart sound input to final diagnostic output — covering both the backend ML pipeline and the frontend user experience.

---

### Phase 1: System Initialization

When the project is launched, two independent services start:

1. **Backend API Server** — The FastAPI application (`api.py`) starts via Uvicorn on port `8000`. On startup, it:
   - Loads the configuration from `config.json` (sample rate, filter cutoffs, data paths).
   - Checks if a pre-trained model file (`heart_sound_model.joblib`) exists on disk.
   - Exposes three REST endpoints: `/status`, `/train`, and `/predict`.
   - Enables CORS middleware to accept requests from any origin.

2. **Frontend Dev Server** — The Next.js application starts on port `3000` (or the next available port). On load, it:
   - Renders the single-page application with all sections (Hero, Pipeline, Animation, Analysis).
   - Dynamically imports Three.js components to avoid server-side rendering issues.
   - The `TrainingPanel` component immediately sends a `GET /status` request to the backend to check if a trained model is available, and continues polling every 5 seconds.
   - The UI displays a "Trained" or "Not Trained" badge accordingly.

```
USER opens http://localhost:3000
        │
        ▼
┌─────────────────────────┐
│   Next.js renders SPA   │
│   (Hero → Pipeline →    │
│   Animation → Analysis) │
└─────────┬───────────────┘
          │
          ▼ GET /status
┌─────────────────────────┐
│   FastAPI checks for    │
│   heart_sound_model.    │
│   joblib on disk        │
└─────────┬───────────────┘
          │
          ▼
┌─────────────────────────┐
│  Returns: model_loaded  │
│  = true / false         │
└─────────────────────────┘
```

---

### Phase 2: Model Training (User-Initiated)

When the user clicks **"Train Model"** on the Training Panel, the following sequence occurs:

#### Step 2.1 — Training Request

The frontend sends a `POST` request to `http://127.0.0.1:8000/train?max_samples=<N>` where `<N>` is the user-selected sample count (50, 100, 200, 500, 1000, or 0 for entire dataset). The response is a **Server-Sent Event (SSE) stream** that the frontend reads in real-time.

#### Step 2.2 — Data Loading

The backend's `data_loader.py` module:

1. Recursively scans the `data/training/` directory for all `REFERENCE.csv` files.
2. For each CSV row, reads the file ID and label value:
   - Label `-1` → **Normal** (mapped to class `0`)
   - Label `1` → **Abnormal** (mapped to class `1`)
   - Label `0` → **Skipped** (ambiguous/unsure)
3. Locates the corresponding `.wav` file in the same directory.
4. Loads the audio using `librosa.load()` with target sample rate of **2000 Hz** (mono channel).
5. Appends the signal array and label to their respective lists.
6. Stops early if `max_samples` limit is reached.

**SSE events sent**: `log` ("Loading training data..."), `progress` (5%), `log` ("Loaded N training samples.")

#### Step 2.3 — Signal Preprocessing

For each loaded PCG signal, `preprocess.py` applies:

1. **Butterworth Bandpass Filter**:
   - Computes Nyquist frequency: `1000 Hz` (half of 2000 Hz sample rate).
   - Normalizes cutoff frequencies: `low = 20/1000 = 0.02`, `high = 400/1000 = 0.4`.
   - Designs a 4th-order Butterworth bandpass filter using `scipy.signal.butter()`.
   - Applies zero-phase forward-backward filtering using `scipy.signal.filtfilt()` — this eliminates phase distortion.
   - **Result**: All frequencies below 20 Hz (baseline wander, motion artifacts) and above 400 Hz (high-frequency noise) are removed. The S1 and S2 heart sounds (20–150 Hz range) and murmurs (up to 400 Hz) are preserved.

2. **Z-Score Normalization**:
   - Calculates mean (μ) and standard deviation (σ) of the filtered signal.
   - Transforms each sample: `x_normalized = (x - μ) / σ`
   - **Result**: Signal has zero mean and unit variance, making it scale-invariant for downstream ML processing.

```
Raw PCG Signal (noisy, variable amplitude)
        │
        ▼ Butterworth Bandpass [20 Hz – 400 Hz]
Filtered Signal (heart sounds isolated)
        │
        ▼ Z-Score Normalization (μ=0, σ=1)
Clean, Normalized Signal (ready for feature extraction)
```

**SSE events sent**: `progress` (20%), `log` ("Processing sample X/N...")

#### Step 2.4 — Multi-Domain Feature Extraction

For each preprocessed signal, `features.py` computes a **138-dimensional feature vector** by analyzing the signal across six complementary domains:

```
Preprocessed Signal
        │
        ├──→ Time-Domain Analysis ─────────→ 13 features (Energy, RMS, ZCR, Stats, IQR...)
        │
        ├──→ Frequency-Domain Analysis ────→ 12 features (Centroid, Bandwidth, Rolloff, Contrast...)
        │
        ├──→ MFCC Analysis ────────────────→ 60 features (20 mean + 20 std + 20 delta)
        │
        ├──→ Chroma Analysis ──────────────→ 24 features (12 mean + 12 std)
        │
        ├──→ Wavelet Decomposition (DWT) ──→ 25 features (5 levels × 5 statistics)
        │
        └──→ Envelope Analysis ────────────→  4 features (mean, std, max, min)
                                              ═══════════
                                              ~138 total features per signal
```

**How each domain works:**

- **Time-Domain**: Directly analyzes the amplitude waveform — computes energy (∑x²), RMS (√mean(x²)), zero-crossing rate, statistical moments (mean, std, skewness, kurtosis), and percentile-based measures (IQR). These capture the overall "shape" and intensity of the heart sound.

- **Frequency-Domain**: Converts the signal to the frequency spectrum via `librosa` and computes where the spectral energy is concentrated (centroid), how spread out it is (bandwidth), where it rolls off (rolloff), and the tonal vs. noise-like character (flatness). Spectral contrast measures the difference between peaks and valleys across frequency bands.

- **MFCC (Mel-Frequency Cepstral Coefficients)**: The signal is windowed → FFT is applied → the magnitude spectrum is mapped to the mel scale (mimicking human perception) → a log is taken → a DCT is applied to decorrelate. The result: 20 MFCC coefficients that compactly describe the spectral envelope. Their standard deviations and first-order derivatives (deltas) capture temporal variation and dynamics.

- **Chroma**: Maps the signal energy onto 12 chroma bins (pitch classes). While designed for music, in PCG analysis it captures harmonic structure related to resonant frequencies of heart chambers and valves.

- **Wavelet (DWT)**: The Daubechies-4 (db4) wavelet decomposes the signal into 4 detail levels + 1 approximation level. At each level, five statistics (mean, std, energy, skewness, kurtosis) are computed. DWT excels at capturing transient events like the sharp S1/S2 valve closure sounds.

- **Envelope**: Extracts the harmonic component of the signal using `librosa.effects.harmonic()`, then computes amplitude envelope statistics. This captures the overall energy contour over time.

**SSE events sent**: `progress` (20%–50%), `log` ("Extracting features from training data...")

#### Step 2.5 — Ensemble Model Training

The `train.py` module builds and trains the ensemble classifier:

1. **Data Splitting**: Stratified 80/20 train-test split preserving class ratios.
2. **Feature Scaling**: `StandardScaler` fits on training data (learns per-feature μ and σ), transforms both train and test sets.
3. **Three Base Models are trained independently**:

```
Training Data (X_train_scaled, y_train)
        │
        ├──→ SVM (C=10, RBF kernel, balanced weights) ──→ Learns maximum-margin hyperplane
        │         in high-dimensional feature space
        │
        ├──→ Random Forest (150 trees, max_depth=20) ────→ Learns ensemble of decision trees
        │         on random feature subsets (bagging)
        │
        └──→ Gradient Boosting (100 trees, lr=0.1) ─────→ Learns sequential weak learners
                  that correct previous errors (boosting)
```

4. **Ensemble Assembly**: All three models are combined in a `VotingClassifier` with `voting='soft'`:
   - For each input, each model outputs a probability distribution [P(Normal), P(Abnormal)].
   - The ensemble averages these probabilities across all three models.
   - The class with the highest average probability wins.

5. **Model Selection**: All four models (SVM, RF, GB, Ensemble) are evaluated on the held-out test set using F1-score. The best-performing model is selected.

6. **Pipeline Construction**: The selected model is wrapped with the fitted `StandardScaler` in a `sklearn.Pipeline`, ensuring that during inference, new data automatically undergoes the same scaling.

7. **Serialization**: The pipeline is saved to `heart_sound_model.joblib` using joblib.

```
Best Model + StandardScaler
        │
        ▼ joblib.dump()
heart_sound_model.joblib (saved to disk)
```

**SSE events sent**: `progress` (55%–90%), `log` ("Training SVM / RF / GB..."), `log` ("Training completed!")

#### Step 2.6 — Evaluation & Metrics Reporting

The trained model predicts on the test set, and the following metrics are computed:

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
- **Precision** = TP / (TP + FP) — "Of all predicted Abnormal, how many are truly Abnormal?"
- **Recall (Sensitivity)** = TP / (TP + FN) — "Of all actual Abnormal, how many did we catch?"
- **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall) — Harmonic mean balancing both
- **Confusion Matrix** = 2×2 count matrix of [TN, FP; FN, TP]

**SSE event sent**: `metrics` event containing all computed values → frontend renders the metrics dashboard with animated cards and an interactive confusion matrix.

#### Step 2.7 — Frontend Training UI Experience

Throughout this process, the frontend `TrainingPanel` component:

1. Opens a `ReadableStream` from the SSE response.
2. Parses each `data: {...}` line as JSON.
3. Routes events by type:
   - `log` → Appends to the terminal-style log viewer (color-coded: green for success, red for error, blue for progress, gray for info).
   - `progress` → Updates the animated gradient progress bar (purple-to-pink).
   - `metrics` → Transitions from the log view to the metrics dashboard showing Accuracy, Precision, Recall, F1-Score cards and the confusion matrix grid.
   - `error` → Displays error message in the log with red styling.
4. Auto-scrolls the log viewer to the latest entry.
5. After completion, updates the model status badge to "Trained".

---

### Phase 3: Heart Sound Classification (User-Initiated)

When the user uploads a `.wav` file and clicks **"Run Analysis"**, the following sequence occurs:

#### Step 3.1 — Frontend Animation Sequence

The `ClassificationTool` component orchestrates a 3-step visual experience:

```
┌──────────────────────────────────┐
│  Step 1: "Listening to Signal..."│  (1.2s delay)
│  ← Animated spinner + Activity  │
│    icon, 3D heart turns white   │
├──────────────────────────────────┤
│  Step 2: "Extracting Features..." │  (1.2s delay)
│  ← Feature extraction animation │
├──────────────────────────────────┤
│  Step 3: API Call → Result       │
│  ← Shows Normal/Abnormal result │
│    with confidence and metrics   │
└──────────────────────────────────┘
```

The step indicators on the right side illuminate progressively, and the 3D heart model changes state from `idle` → `processing`.

#### Step 3.2 — API Prediction Request

The frontend constructs a `FormData` object with the uploaded `.wav` file and sends a `POST` request to `http://127.0.0.1:8000/predict` with a 10-second timeout.

#### Step 3.3 — Backend Processing Pipeline

The `/predict` endpoint processes the uploaded file through the complete ML pipeline:

```
Uploaded .wav file (binary stream)
        │
        ▼ librosa.load(BytesIO(contents), sr=2000)
Raw PCG Signal (NumPy array at 2000 Hz)
        │
        ▼ preprocess_signal(sig, sr, lowcut=20, highcut=400)
        │    ├── Butterworth Bandpass Filter (20–400 Hz)
        │    └── Z-Score Normalization
        │
Preprocessed Signal
        │
        ▼ extract_features(processed_sig, sr)
        │    ├── 13 Time-Domain features
        │    ├── 12 Frequency-Domain features
        │    ├── 60 MFCC features
        │    ├── 24 Chroma features
        │    ├── 25 Wavelet (DWT) features
        │    └──  4 Envelope features
        │
138-Dimensional Feature Vector
        │
        ▼ model.predict([features])
        │    ├── StandardScaler transforms features
        │    └── Best model (SVM/RF/GB/Ensemble) classifies
        │
        ├── prediction: "Normal" (0) or "Abnormal" (1)
        │
        ▼ model.predict_proba([features])
        │
        ├── P(Normal):   e.g., 0.92
        └── P(Abnormal): e.g., 0.08
```

#### Step 3.4 — Response & Result Display

The API returns a JSON response:

```json
{
  "prediction": "Normal",
  "confidence": 0.92,
  "probabilities": {
    "Normal": 0.92,
    "Abnormal": 0.08
  }
}
```

The frontend receives this and:

1. **Updates the 3D heart model** — changes color to:
   - **Emerald green** if Normal (with green background glow)
   - **Rose red** if Abnormal (with red background glow)

2. **Displays the diagnostic result card** with:
   - Large Normal/Abnormal label with appropriate icon (✓ or ⚠)
   - **Confidence bar** — animated gradient fill with color coding:
     - ≥ 90%: Emerald (high confidence)
     - ≥ 70%: Amber (moderate confidence)
     - < 70%: Rose (low confidence)
   - **Probability breakdown** — Two cards showing Normal and Abnormal probability percentages
   - **Model metrics** — Accuracy, Precision, Recall, and F1-Score of the trained model

3. **Status indicator** — A floating badge appears on the 3D heart showing "System State: normal" or "System State: abnormal" with a pulsing dot.

#### Step 3.5 — Fallback Mechanism

If the backend is unreachable (network error, timeout, or server down), the frontend generates a **deterministic mock result** based on the filename:

```
seed = sum(charCode of each character in filename)
isNormal = (seed % 2 === 0)
confidence = 0.75 + (seed % 25) / 100   → Range: 0.75 – 0.99
```

This ensures the frontend remains functional for demonstration purposes without a running backend.

---

### Phase 4: Interactive 3D Visualization & Education

Alongside the classification functionality, the Animation Section provides an educational experience:

#### 4.1 — Anatomical Heart Exploration

- A **Sketchfab-embedded 3D heart model** allows the user to rotate, zoom, and explore the heart's chambers, valves, and vessels.
- Five anatomical info cards describe the Left Ventricle, Right Ventricle, Aorta, Coronary Arteries, and Vena Cava.

#### 4.2 — Cardiac Cycle Animation

An auto-cycling animation (2.5s per phase) walks through the four phases of the cardiac cycle:

```
Phase 1: Atrial Systole ────────→ Atria contract, blood fills ventricles
                │
Phase 2: Isovolumetric ─────────→ Ventricles contract (all valves closed)
         Contraction              pressure builds
                │
Phase 3: Ventricular ───────────→ Blood ejected via aortic/pulmonary valves
         Ejection (S1 "Lub")      AV valves close → S1 sound
                │
Phase 4: Diastole (S2 "Dub") ──→ Heart relaxes, semilunar valves close
                                  → S2 sound, ventricles refill
                │
                └──→ Cycle repeats (~72 BPM)
```

#### 4.3 — Signal Waveform Visualization

SVG-based waveform diagrams illustrate:
- **S1 ("Lub")**: Lower frequency (25–45 Hz), longer duration, caused by mitral + tricuspid valve closure
- **S2 ("Dub")**: Higher frequency (50–70 Hz), shorter duration, caused by aortic + pulmonary valve closure

#### 4.4 — ML Pipeline Walkthrough Animation

An auto-playing (3s per step) interactive pipeline animation cycles through:

1. **Audio Input** → WAV/MP3 at 2000 Hz, 16-bit, 5–30 seconds
2. **Preprocessing** → Bandpass filter, noise reduction, normalization
3. **Feature Extraction** → 20 MFCC coefficients, spectral centroid, ZCR, RMS
4. **ML Classification** → Dense neural network, dropout, softmax, binary output
5. **Result Output** → Normal/Abnormal label, confidence %, risk assessment

Each step expands to show technical details, and the user can pause/play or manually navigate between steps.

#### 4.5 — Feature Extraction & Neural Network Visualizations

Two interactive canvas-based components visualize:
- How raw signal transforms into feature vectors (time → frequency → MFCC → wavelet)
- How features flow through the network layers to produce a classification

---

### Phase 5: Cross-Validation & Experiment Workflow (CLI)

For research-grade evaluation, the `run_experiment.py` script executes the full pipeline end-to-end via command line:

```
[1] Loading PCG dataset...
        │ → Scans all REFERENCE.csv files, loads .wav files at 2000 Hz
        ▼
[2] Preprocessing signals...
        │ → Bandpass filter (20–400 Hz) + Z-score normalization on each signal
        ▼
[3] Extracting features...
        │ → 138-dimensional vector per signal (6 domains)
        ▼
[4] Running cross-validation...
        │ → Stratified 5-Fold CV with SVM (RBF kernel)
        │ → Reports per-fold Accuracy and Sensitivity
        │ → Reports mean ± std across all folds
        ▼
[5] Training final model...
        │ → Trains SVM + RF + GB → Ensemble (soft voting)
        │ → Selects best model by test F1-score
        │ → Wraps in StandardScaler Pipeline
        ▼
[6] Evaluating final model...
        │ → Accuracy, Precision, Recall, F1-Score
        │ → Confusion Matrix
        │ → Full Classification Report (per-class metrics)
        ▼
========== Experiment Completed ==========
```

---

### Complete End-to-End Data Flow Summary

```
                        ┌───────────────────────┐
                        │   USER uploads .wav    │
                        │   heart sound file     │
                        └───────────┬───────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │        FRONTEND (Next.js)      │
                    │  ClassificationTool.tsx         │
                    │  • Validates .wav file          │
                    │  • Shows animated processing    │
                    │  • Sends POST /predict          │
                    └───────────────┬───────────────┘
                                    │  HTTP POST (FormData)
                                    ▼
                    ┌───────────────────────────────┐
                    │        BACKEND (FastAPI)        │
                    │  /predict endpoint              │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     1. AUDIO LOADING            │
                    │  librosa.load(file, sr=2000)    │
                    │  → NumPy array (mono, 2kHz)     │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     2. PREPROCESSING            │
                    │  Butterworth Bandpass           │
                    │  [20 Hz ─────── 400 Hz]         │
                    │  + Z-Score Normalization         │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     3. FEATURE EXTRACTION       │
                    │  ┌─────┬─────┬─────┬────┬───┐  │
                    │  │Time │Freq │MFCC │DWT │Env│  │
                    │  │ 13  │ 12  │ 60  │ 25 │ 4 │  │
                    │  └─────┴─────┴─────┴────┴───┘  │
                    │  = 138-dimensional vector       │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     4. CLASSIFICATION           │
                    │  StandardScaler → Best Model    │
                    │  (SVM / RF / GB / Ensemble)     │
                    │  ┌────────────────────────┐     │
                    │  │ predict()  → Class      │     │
                    │  │ predict_proba() → Prob  │     │
                    │  └────────────────────────┘     │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │     5. JSON RESPONSE            │
                    │  { prediction, confidence,      │
                    │    probabilities }               │
                    └───────────────┬───────────────┘
                                    │  HTTP Response
                                    ▼
                    ┌───────────────────────────────┐
                    │        FRONTEND (Next.js)      │
                    │  • 3D heart changes color       │
                    │  • Result card with diagnosis   │
                    │  • Confidence bar animation     │
                    │  • Probability breakdown        │
                    │  • Model metrics display        │
                    └───────────────────────────────┘
```

---

## 15. Algorithms Used — Purpose & Justification

This section provides an in-depth explanation of every algorithm employed in PulseVision, organized by the pipeline stage where it is applied. For each algorithm, we explain **what it is**, **why it was chosen** over alternatives, and **what specific purpose it serves** in the context of PCG heart sound classification.

---

### 15.1 Signal Processing Algorithms

These algorithms transform the raw audio signal into a clean, analyzable form before any machine learning takes place.

---

#### 15.1.1 Butterworth Bandpass Filter

**What it is:**
The Butterworth filter is an Infinite Impulse Response (IIR) filter designed to have a maximally flat magnitude response in the passband — meaning it introduces no ripples or distortion to the frequencies it passes through. A "bandpass" configuration allows only frequencies within a specified range to pass, attenuating everything outside.

**Configuration used:**
- Filter order: 4th order
- Passband: 20 Hz – 400 Hz
- Implementation: `scipy.signal.butter()` + `scipy.signal.filtfilt()` (zero-phase)

**Why it is used here:**
Heart sounds (S1 and S2) have their primary frequency content between 20–150 Hz, while pathological murmurs can extend up to 400 Hz. Below 20 Hz, the signal is contaminated by:
- **Baseline wander** from patient breathing and body movement
- **DC offset** from recording equipment
- **Low-frequency motion artifacts**

Above 400 Hz, the signal contains:
- **High-frequency environmental noise** (ambient sounds, electrical interference)
- **Power-line hum harmonics** (50/60 Hz and its multiples at higher frequencies)
- **Sensor noise** from digital stethoscopes

**Why Butterworth specifically (vs. Chebyshev, Elliptic, or FIR filters):**

| Filter Type    | Passband Ripple | Transition Band | Why Not Chosen                                                   |
| -------------- | --------------- | --------------- | ---------------------------------------------------------------- |
| **Butterworth**| ✅ None (flat)  | Moderate        | **Selected** — flat passband preserves heart sound morphology     |
| Chebyshev I    | ❌ Has ripples  | Sharper         | Ripples distort amplitude of S1/S2, corrupting time-domain features |
| Chebyshev II   | ✅ Flat passband| Sharper         | Stopband ripples can leak noise near cutoff frequencies           |
| Elliptic       | ❌ Both bands   | Sharpest        | Both ripples — unacceptable for medical signal processing         |
| FIR            | ✅ No ripples   | Very wide       | Requires very high order (hundreds of taps) for 20 Hz cutoff at 2000 Hz sample rate, computationally expensive |

**Purpose it serves:**
Isolates the clinically relevant acoustic bandwidth of the heart, removing all noise sources without distorting the shape of S1/S2 sounds. This is critical because downstream features (energy, RMS, zero-crossing rate, wavelet coefficients) are all amplitude-sensitive — any noise leakage directly corrupts the feature vector.

**Zero-phase filtering (`filtfilt`):**
Standard filtering introduces phase delay — different frequencies arrive at different times, distorting the temporal shape of S1/S2. `filtfilt` applies the filter forward and then backward, canceling all phase shifts. This preserves the exact temporal alignment of heart sound components, which is essential for accurate time-domain and wavelet feature extraction.

---

#### 15.1.2 Z-Score Normalization (Standardization)

**What it is:**
Z-score normalization transforms the signal so that it has zero mean (μ = 0) and unit variance (σ = 1):

```
x_normalized = (x - μ) / σ
```

**Why it is used here:**
PCG recordings come from diverse sources — different stethoscopes, recording devices, patient body types, and placement positions. This causes:
- **Amplitude variation**: One recording may have amplitudes in [-0.5, 0.5] while another in [-5000, 5000]
- **DC offset**: Different baselines after filtering

Without normalization, features like energy (∑x²) and RMS would be dominated by the recording volume rather than the actual heart sound characteristics. A loud Normal recording could have higher energy than a quiet Abnormal one.

**Why Z-score (vs. Min-Max, L2, or RMS normalization):**

| Method       | Formula                    | Why Not Chosen                                                    |
| ------------ | -------------------------- | ----------------------------------------------------------------- |
| **Z-Score**  | (x - μ) / σ               | **Selected** — preserves distribution shape, handles outliers well |
| Min-Max      | (x - min) / (max - min)   | Sensitive to outliers; a single spike compresses entire signal     |
| L2 Norm      | x / ‖x‖₂                  | Changes relative amplitudes between different signal segments      |
| RMS Norm     | x / RMS(x)                | Doesn't center the signal; leaves DC offset                       |

**Purpose it serves:**
Makes all recordings scale-invariant, ensuring the ML model learns from the *shape and pattern* of heart sounds rather than from recording volume or equipment characteristics.

---

### 15.2 Feature Extraction Algorithms

These algorithms convert the preprocessed time-domain signal into a compact numerical vector that captures diagnostically relevant information.

---

#### 15.2.1 Fast Fourier Transform (FFT) — via Librosa Spectral Functions

**What it is:**
The FFT converts a time-domain signal into its frequency-domain representation, revealing which frequencies are present and their magnitudes. Librosa internally uses FFT (via Short-Time Fourier Transform / STFT) to compute spectral features.

**Why it is used here:**
Heart sounds have characteristic spectral signatures:
- **Normal S1/S2**: Concentrated energy at 25–150 Hz with clean spectral peaks
- **Murmurs**: Broadband energy spread across 100–400 Hz with turbulent, noise-like spectra
- **Clicks/Gallops**: Sharp spectral transients at specific frequencies

The spectral centroid (center of frequency mass) shifts higher for murmurs. Spectral bandwidth widens for turbulent flow. Spectral flatness increases (more noise-like) for pathological sounds.

**Purpose it serves:**
Provides frequency-domain features (centroid, bandwidth, rolloff, flatness, contrast) that encode **what frequencies** are present in the heart sound — information completely invisible in the time domain. A murmur between S1 and S2 has distinct spectral characteristics even if its amplitude is similar to normal sounds.

---

#### 15.2.2 Mel-Frequency Cepstral Coefficients (MFCC)

**What it is:**
MFCCs are a compact representation of the spectral envelope of a signal, computed through a multi-step process:

```
Signal → Windowing → FFT → |Magnitude|² → Mel Filterbank → Log → DCT → MFCCs
```

1. The signal is divided into overlapping frames (windows)
2. FFT is applied to each frame to get the frequency spectrum
3. The power spectrum is mapped through a bank of triangular filters spaced on the **Mel scale** (a perceptually motivated frequency scale where lower frequencies have finer resolution)
4. A logarithm is applied (mimicking human loudness perception)
5. A Discrete Cosine Transform (DCT) decorrelates the log-mel energies into a compact set of coefficients

**Configuration:** 20 MFCC coefficients per frame, plus their standard deviations and first-order deltas = 60 features total.

**Why it is used here:**
MFCCs are the **gold standard** in audio classification because they capture the spectral envelope — the overall shape of the frequency spectrum — which encodes the acoustic characteristics of the sound source. In PCG analysis:
- **Normal hearts**: Produce clean, predictable spectral envelopes with sharp S1/S2 peaks
- **Murmurs**: Produce irregular, broadband spectral envelopes with energy between S1 and S2
- **Valve defects**: Produce altered harmonic patterns visible in the MFCC representation

**Why MFCCs (vs. raw spectrogram, linear filterbank, or mel-spectrogram):**

| Feature          | Dimensionality | Why Not Chosen                                                        |
| ---------------- | -------------- | --------------------------------------------------------------------- |
| Raw Spectrogram  | Very high      | Too many dimensions (thousands per frame); requires deep learning     |
| Linear Filterbank| High           | Equal frequency resolution doesn't match how we perceive low vs high frequencies |
| Mel-Spectrogram  | High           | Better than linear, but still high-dimensional without DCT decorrelation |
| **MFCC**         | **Low (20)**   | **Selected** — compact, decorrelated, perceptually meaningful, proven in audio ML |

**Purpose it serves:**
Provides the most information-dense spectral representation possible in just 20 numbers per frame. The mel scaling emphasizes the lower frequencies (25–200 Hz) where heart sounds have the most discriminative content, while the DCT ensures the coefficients are uncorrelated — ideal for classical ML classifiers like SVM.

---

#### 15.2.3 Discrete Wavelet Transform (DWT)

**What it is:**
DWT decomposes a signal into multiple levels of approximation (low-frequency) and detail (high-frequency) coefficients using a mother wavelet. At each level, the signal is passed through complementary low-pass and high-pass filters, then downsampled by 2.

**Configuration:** Daubechies-4 (db4) wavelet, 4 decomposition levels → 5 coefficient arrays (1 approximation + 4 detail levels).

```
Original Signal
    │
    ├── Level 1 Detail (d1): 500–1000 Hz content
    ├── Level 2 Detail (d2): 250–500 Hz content
    ├── Level 3 Detail (d3): 125–250 Hz content
    ├── Level 4 Detail (d4): 62.5–125 Hz content
    └── Level 4 Approx (a4): 0–62.5 Hz content
```

For each of the 5 arrays, 5 statistics are computed: mean, std, energy, skewness, kurtosis → **25 features**.

**Why it is used here:**
Heart sounds are **non-stationary** — their frequency content changes rapidly over time (S1 occurs, then silence, then S2, then silence). FFT-based methods assume stationarity and average over the entire signal, losing temporal information. DWT captures **both time and frequency** simultaneously:

- **S1 and S2 valve closure sounds** are sharp transients best captured at higher detail levels (d3, d4) corresponding to 62.5–250 Hz
- **Murmurs** are sustained, turbulent sounds with energy spread across detail levels d2–d4
- **Normal inter-sound silence** has low energy across all levels
- **Abnormal extra sounds** (S3, S4 gallops) appear as unexpected transients in specific levels

**Why Daubechies-4 (db4) wavelet (vs. Haar, Symlet, Coiflet, or Morlet):**

| Wavelet    | Characteristics                     | Why Not Chosen                                                      |
| ---------- | ----------------------------------- | ------------------------------------------------------------------- |
| Haar (db1) | Simplest, step function             | Too crude — cannot capture the smooth shape of S1/S2 sounds          |
| db2, db3   | Short support, moderate smoothness  | Slightly too short for the typical S1/S2 duration at 2000 Hz        |
| **db4**    | **Good balance of length and smoothness** | **Selected** — support length matches S1/S2 duration; smooth enough to capture murmur morphology |
| db8+       | Very smooth, long support           | Over-smoothing — loses sharp transient edges of valve closure sounds |
| Symlet-4   | Near-symmetric version of db4       | Similar performance but less commonly used in PCG literature         |
| Morlet     | Continuous wavelet (CWT)            | CWT produces 2D output — too high-dimensional for classical ML      |

**Purpose it serves:**
Captures the **time-localized frequency content** that distinguishes normal from abnormal heart sounds. A murmur between S1 and S2 produces elevated energy at detail levels d3–d4 during the systolic interval — something FFT completely misses because it averages over the entire recording.

---

#### 15.2.4 Chroma Short-Time Fourier Transform (Chroma STFT)

**What it is:**
Chroma features project the signal's spectral energy onto 12 pitch classes (C, C#, D, ..., B), capturing the harmonic structure of the sound. Originally designed for music analysis, they represent the energy distribution across the 12 semitones of the musical octave.

**Why it is used here:**
While heart sounds are not musical, they do have **resonant frequencies** determined by:
- Chamber sizes and wall thickness
- Valve structure and closure mechanics
- Blood flow turbulence patterns

These resonant frequencies create harmonic patterns that chroma features capture. In pathological conditions:
- **Mitral regurgitation**: Produces a specific harmonic pattern due to retrograde flow
- **Aortic stenosis**: Creates a high-frequency jet with characteristic harmonic series
- **Enlarged chambers**: Shift resonant frequencies lower, changing the chroma distribution

**Purpose it serves:**
Adds a complementary harmonic perspective that other features miss. While MFCCs capture the spectral envelope shape and DWT captures transients, chroma captures the pitch/harmonic structure — providing additional discriminative information for the ensemble classifier.

---

#### 15.2.5 Signal Envelope Analysis (Hilbert-based)

**What it is:**
Extracts the harmonic component of the signal using `librosa.effects.harmonic()` (which separates harmonic from percussive components), then computes the amplitude envelope (the slowly-varying outline of the waveform peaks).

**Why it is used here:**
The amplitude envelope of a PCG signal reveals the **energy contour** over the cardiac cycle:
- **Normal**: Clean S1 peak → low energy → S2 peak → low energy (regular pattern)
- **Murmur**: Elevated energy *between* S1 and S2 (crescendo-decrescendo or plateau pattern)
- **S3/S4 gallop**: Additional energy peaks in diastole

Envelope statistics (mean, std, max, min) quantify whether the energy distribution follows a normal or pathological pattern.

**Purpose it serves:**
Captures the **macro-level energy pattern** of the cardiac cycle, complementing the micro-level analysis of MFCCs and DWT. A systolic murmur elevates the envelope mean and reduces the std (more sustained energy), which is a strong discriminative signal.

---

### 15.3 Machine Learning Classification Algorithms

These algorithms learn the mapping from the 138-dimensional feature vector to the Normal/Abnormal classification.

---

#### 15.3.1 Support Vector Machine (SVM) with RBF Kernel

**What it is:**
SVM finds the optimal hyperplane that maximally separates the two classes in a high-dimensional feature space. The RBF (Radial Basis Function) kernel maps the original features into an infinite-dimensional space where linearly inseparable data becomes separable.

**Configuration:**
```
SVC(C=10, kernel='rbf', gamma='scale', class_weight='balanced', probability=True)
```

- `C=10`: High regularization penalty → model strongly penalizes misclassifications, creating a tighter decision boundary
- `kernel='rbf'`: Maps features to infinite-dimensional space using Gaussian similarity
- `gamma='scale'`: Automatically sets the RBF width based on feature variance (1 / (n_features × X.var()))
- `class_weight='balanced'`: Automatically adjusts weights inversely proportional to class frequency, compensating for dataset imbalance
- `probability=True`: Enables Platt scaling to output probability estimates (needed for soft voting)

**Why it is used here:**
SVM with RBF kernel is the most widely validated classifier for PCG heart sound classification in the research literature. Its advantages for this task:

1. **Effective in high dimensions**: With 138 features and potentially limited training samples (hundreds to low thousands), SVM excels where other methods overfit. The margin maximization objective provides strong regularization.

2. **Handles non-linear boundaries**: Normal and Abnormal heart sounds are not linearly separable in feature space — murmurs can have similar mean energy to normal sounds but different spectral characteristics. The RBF kernel creates complex, non-linear decision boundaries.

3. **Robust to noise**: The margin-based objective ignores points far from the boundary (non-support vectors), making it robust to noisy or mislabeled samples.

4. **Works well with scaled features**: After StandardScaler normalization, all features have the same scale, which is exactly what the RBF kernel's distance computation requires.

**Why SVM (vs. Logistic Regression, k-NN, or Naive Bayes):**

| Classifier         | Why Not Chosen (as sole model)                                                |
| ------------------ | ----------------------------------------------------------------------------- |
| Logistic Regression| Assumes linear separability — too simple for non-linear PCG feature space     |
| k-NN               | Suffers from curse of dimensionality with 138 features; slow inference        |
| Naive Bayes        | Assumes feature independence — violated by correlated MFCC and spectral features |
| **SVM (RBF)**      | **Selected** — handles high dimensions, non-linearity, and limited data well  |

**Purpose it serves:**
Provides a strong, margin-maximizing classifier that excels at finding the optimal decision boundary between Normal and Abnormal heart sounds in the 138-dimensional feature space. Its strength lies in generalization — performing well on unseen data, not just training data.

---

#### 15.3.2 Random Forest Classifier

**What it is:**
Random Forest builds an ensemble of many decision trees, each trained on a random subset of data (bagging) and a random subset of features. Final prediction is the majority vote across all trees.

**Configuration:**
```
RandomForestClassifier(n_estimators=150, max_depth=20, class_weight='balanced', n_jobs=-1)
```

- `n_estimators=150`: 150 independent decision trees
- `max_depth=20`: Trees grow up to 20 levels deep (balances expressiveness vs. overfitting)
- `class_weight='balanced'`: Adjusts for class imbalance
- `n_jobs=-1`: Uses all CPU cores for parallel training

**Why it is used here:**
Random Forest brings complementary strengths that SVM lacks:

1. **Feature importance**: RF naturally ranks which features are most discriminative — critical for understanding which signal characteristics (time-domain, MFCC, wavelet) matter most for classification.

2. **Handles feature interactions**: Decision trees naturally capture interactions between features (e.g., "if MFCC-3 is high AND wavelet energy at level 4 is low → Abnormal") that SVM's distance-based approach may miss.

3. **Robustness to irrelevant features**: With 138 features from 6 different domains, some features may be redundant or noisy. RF's random feature selection at each split naturally ignores irrelevant features.

4. **No feature scaling required**: Unlike SVM, RF is invariant to feature scale (though we scale anyway for pipeline consistency).

5. **Low variance through bagging**: Each tree may overfit, but averaging 150 trees cancels out individual overfitting, producing stable predictions.

**Purpose it serves:**
Acts as a "different perspective" on the data compared to SVM. Where SVM finds a single optimal boundary, RF builds many simple rules and aggregates them. In ensemble voting, RF's vote helps when SVM is uncertain — its decision tree logic may capture feature interaction patterns that SVM's distance-based approach misses.

---

#### 15.3.3 Gradient Boosting Classifier

**What it is:**
Gradient Boosting builds decision trees **sequentially** — each new tree is trained to correct the errors of the previous ensemble. Trees are added one at a time, with each tree fitting the residual errors (gradient of the loss function) of the current ensemble.

**Configuration:**
```
GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1)
```

- `n_estimators=100`: 100 sequential boosting rounds
- `max_depth=5`: Shallow trees (weak learners) — each tree captures a simple pattern
- `learning_rate=0.1`: Each tree's contribution is scaled down by 0.1, requiring more trees but reducing overfitting (shrinkage regularization)

**Why it is used here:**
Gradient Boosting brings a third distinct learning strategy:

1. **Focus on hard examples**: While RF treats all samples equally, GB focuses more on samples that previous trees got wrong. Borderline heart sounds (mild murmurs, noisy recordings) that SVM and RF struggle with receive extra attention from GB.

2. **Additive modeling**: The final prediction is a weighted sum of many weak learners, each capturing a different aspect of the data. This is particularly effective for the heterogeneous feature space (time + frequency + MFCC + wavelet + chroma + envelope) where different features dominate for different types of abnormalities.

3. **Controlled complexity**: With `max_depth=5` (shallow trees) and `learning_rate=0.1` (small steps), GB avoids overfitting while still capturing complex patterns that require many features to describe.

4. **Sequential error correction**: Each tree explicitly targets the mistakes of the previous ensemble, systematically eliminating both false positives and false negatives.

**Why Gradient Boosting (vs. AdaBoost, XGBoost, or LightGBM):**

| Method          | Why Not Chosen                                                                    |
| --------------- | --------------------------------------------------------------------------------- |
| AdaBoost        | Less flexible — uses exponential loss, sensitive to outliers in PCG data           |
| **Gradient Boosting** | **Selected** — uses gradient descent on any differentiable loss, more robust |
| XGBoost         | More complex, adds regularization but marginal gain for this dataset size          |
| LightGBM        | Designed for very large datasets (millions); overhead not justified for PCG scale  |

**Purpose it serves:**
Specializes in correctly classifying the "difficult" samples — borderline heart sounds where Normal and Abnormal characteristics overlap. Its sequential error-correction mechanism makes it the strongest single classifier for maximizing recall (catching all Abnormal cases).

---

#### 15.3.4 Ensemble Soft Voting Classifier

**What it is:**
The VotingClassifier combines predictions from multiple independent classifiers. In **soft voting**, each classifier outputs a probability distribution, and the final prediction is the class with the highest **averaged probability** across all classifiers.

**Configuration:**
```python
VotingClassifier(
    estimators=[('svm', best_svm), ('rf', best_rf), ('gb', best_gb)],
    voting='soft'
)
```

**How soft voting works for each sample:**

```
Input Feature Vector (138 dimensions)
        │
        ├──→ SVM:  P(Normal)=0.85, P(Abnormal)=0.15
        │
        ├──→ RF:   P(Normal)=0.70, P(Abnormal)=0.30
        │
        └──→ GB:   P(Normal)=0.90, P(Abnormal)=0.10
                   ──────────────────────────────────
        Average:   P(Normal)=0.817, P(Abnormal)=0.183
                                          │
                   Final Prediction: Normal (0.817 > 0.183)
                   Confidence: 81.7%
```

**Why ensemble voting is used here (vs. single best model):**

1. **Diversity of decision strategies**: Each classifier learns the data differently:
   - **SVM**: Finds the maximum-margin boundary (geometric approach)
   - **RF**: Aggregates many random decision rules (statistical approach)
   - **GB**: Sequentially corrects errors (optimization approach)

   When one model is uncertain, others often provide high confidence — their errors are **uncorrelated**.

2. **Reduced variance**: A single model's prediction can fluctuate with small changes in training data. Averaging three models' probabilities is more stable, reducing overfitting.

3. **Better calibrated confidence**: Soft voting produces more meaningful probability estimates than any single model, because extreme probabilities from one model are moderated by the others.

4. **State-of-the-art in PCG research**: Ensemble methods consistently outperform single classifiers in heart sound classification competitions (PhysioNet/CinC Challenge 2016).

**Why soft voting (vs. hard voting or stacking):**

| Strategy      | How it Works                                    | Why Not Chosen                                                  |
| ------------- | ----------------------------------------------- | --------------------------------------------------------------- |
| Hard Voting   | Majority vote of class labels                   | Loses confidence information; a 51% vs 99% prediction both count as 1 vote |
| **Soft Voting**| **Average of probability distributions**       | **Selected** — uses full probability information; confident models have more influence |
| Stacking      | Meta-learner trained on base model outputs      | Risk of overfitting with only 3 base models; adds complexity without guaranteed benefit |

**Purpose it serves:**
Combines three fundamentally different learning strategies into a single robust classifier that:
- Is more accurate than any individual model
- Produces well-calibrated confidence scores (critical for clinical decision support)
- Is resistant to overfitting through diversity
- Handles the heterogeneous feature space where different models excel on different feature subsets

---

### 15.4 Feature Scaling Algorithm

#### 15.4.1 StandardScaler (Z-Score Feature Normalization)

**What it is:**
Per-feature z-score normalization applied to the feature matrix. For each of the 138 features independently:

```
feature_scaled = (feature - μ_feature) / σ_feature
```

where μ and σ are computed from the **training set only** (then applied to both train and test sets).

**Why it is used here:**
The 138 features have vastly different scales:
- Energy: values in millions (∑x²)
- MFCC coefficients: values in [-50, 50]
- Zero-crossing rate: values in [0, 1]
- Spectral centroid: values in [0, 1000] Hz

**Without scaling**, SVM's RBF kernel computes Euclidean distances, which would be dominated by high-magnitude features (energy) while ignoring informative low-magnitude features (ZCR, MFCC). The model would essentially classify based on signal energy alone.

**Purpose it serves:**
Ensures every feature contributes equally to the classifier's decision, regardless of its original measurement scale. Critical for SVM (distance-based) and helpful for Gradient Boosting (split thresholds), though Random Forest is technically scale-invariant.

---

### 15.5 Evaluation & Validation Algorithms

---

#### 15.5.1 Stratified K-Fold Cross-Validation

**What it is:**
The dataset is divided into K equal-sized folds (K=5), preserving the class distribution (Normal/Abnormal ratio) in each fold. The model is trained on K-1 folds and tested on the remaining fold, rotating K times. Each sample is used for testing exactly once.

```
Fold 1: [Test]  [Train] [Train] [Train] [Train]  → Accuracy₁, Sensitivity₁
Fold 2: [Train] [Test]  [Train] [Train] [Train]  → Accuracy₂, Sensitivity₂
Fold 3: [Train] [Train] [Test]  [Train] [Train]  → Accuracy₃, Sensitivity₃
Fold 4: [Train] [Train] [Train] [Test]  [Train]  → Accuracy₄, Sensitivity₄
Fold 5: [Train] [Train] [Train] [Train] [Test]   → Accuracy₅, Sensitivity₅
                                                     ─────────────────────────
                                                     Mean ± Std (reported)
```

**Why it is used here:**
A single train/test split is unreliable — performance depends on which samples end up in the test set. Cross-validation provides:

1. **Unbiased performance estimate**: Every sample is tested exactly once, eliminating selection bias
2. **Variance estimate**: The std across folds reveals how stable the model is across different data subsets
3. **Academic requirement**: Cross-validation is the standard evaluation protocol in biomedical ML research; single-split results are not accepted in peer-reviewed publications

**Why stratified (vs. regular K-Fold):**
PCG datasets often have class imbalance (more Normal than Abnormal). Without stratification, some folds could have very few or no Abnormal samples, producing misleadingly high accuracy. Stratification guarantees the Normal/Abnormal ratio is preserved in every fold.

**Purpose it serves:**
Provides a statistically rigorous estimate of how the model will perform on completely unseen data — the key metric for clinical deployment decisions.

---

#### 15.5.2 Confusion Matrix & Derived Metrics

**What they are and why each matters for PCG classification:**

```
                    Predicted Normal    Predicted Abnormal
                  ┌─────────────────┬─────────────────────┐
Actual Normal     │   True Negative  │   False Positive    │
                  │       (TN)       │       (FP)          │
                  │   Correctly      │   Healthy patient   │
                  │   identified     │   flagged as sick   │
                  │   as healthy     │   (unnecessary      │
                  │                  │    follow-up)       │
                  ├─────────────────┼─────────────────────┤
Actual Abnormal   │  False Negative  │   True Positive     │
                  │       (FN)       │       (TP)          │
                  │   Sick patient   │   Correctly         │
                  │   missed by      │   identified        │
                  │   system         │   as abnormal       │
                  │   ⚠ DANGEROUS    │                     │
                  └─────────────────┴─────────────────────┘
```

**Accuracy = (TP + TN) / (TP + TN + FP + FN)**

- What it measures: Overall correct classification rate
- Limitation: Misleading with imbalanced data. If 90% of recordings are Normal, a model that always predicts Normal achieves 90% accuracy while catching zero Abnormal cases.
- Purpose: Provides a quick general performance indicator.

**Precision = TP / (TP + FP)**

- What it measures: "Of all patients flagged as Abnormal, how many truly have a cardiac issue?"
- Clinical meaning: High precision means fewer unnecessary referrals/echocardiograms for healthy patients.
- Purpose: Reduces false alarms and unnecessary healthcare costs.

**Recall (Sensitivity) = TP / (TP + FN)**

- What it measures: "Of all patients who actually have cardiac abnormalities, how many did the system catch?"
- Clinical meaning: **The most critical metric in medical screening.** A missed Abnormal case (false negative) could mean an undiagnosed heart condition — potentially life-threatening.
- Purpose: Ensures the system catches as many Abnormal cases as possible. In medical applications, high recall is prioritized over high precision.

**F1-Score = 2 × (Precision × Recall) / (Precision + Recall)**

- What it measures: The harmonic mean of Precision and Recall, balancing both concerns.
- Why harmonic mean: Unlike arithmetic mean, the harmonic mean penalizes extreme imbalance — if either Precision or Recall is very low, F1 drops significantly.
- Purpose: Provides a single number that balances the trade-off between catching all Abnormal cases (Recall) and not over-flagging Normal cases (Precision). Used as the **primary model selection criterion** in PulseVision.

**Why F1-Score is used for model selection (vs. Accuracy):**
In the PhysioNet dataset, if there are 2,000 Normal and 800 Abnormal recordings:
- A "predict-all-Normal" dummy achieves 71.4% accuracy but 0% Recall and 0% F1.
- A model with 65% accuracy but 90% Recall has F1 ≈ 0.72 — much more clinically useful.
- F1-Score correctly identifies the second model as superior.

---

### 15.6 Algorithm Summary Table

| Algorithm                   | Pipeline Stage          | Type                        | Key Purpose                                                                    |
| --------------------------- | ----------------------- | --------------------------- | ------------------------------------------------------------------------------ |
| Butterworth Bandpass Filter | Preprocessing           | Signal Processing (IIR)     | Isolate 20–400 Hz heart sound bandwidth; remove noise without distortion       |
| Z-Score Normalization       | Preprocessing           | Statistical Scaling         | Make signal amplitude scale-invariant across different recordings               |
| FFT / STFT                 | Feature Extraction      | Spectral Analysis           | Reveal frequency content (centroid, bandwidth, flatness, contrast)             |
| MFCC                       | Feature Extraction      | Cepstral Analysis           | Compact spectral envelope encoding on perceptually-weighted mel scale          |
| DWT (Daubechies-4)         | Feature Extraction      | Time-Frequency Analysis     | Capture transient events (S1/S2) with simultaneous time and frequency info     |
| Chroma STFT                | Feature Extraction      | Harmonic Analysis           | Capture harmonic/resonant frequency patterns of heart chambers and valves      |
| Envelope Analysis          | Feature Extraction      | Amplitude Contour           | Quantify the macro-level energy pattern across the cardiac cycle               |
| StandardScaler             | Model Training          | Feature Scaling             | Equalize feature magnitudes for distance-based classifiers (SVM)               |
| SVM (RBF Kernel)           | Classification          | Maximum Margin Classifier   | Find optimal non-linear decision boundary; strong with limited data            |
| Random Forest              | Classification          | Bagged Ensemble of Trees    | Capture feature interactions; provide feature importance; robust to noise      |
| Gradient Boosting          | Classification          | Sequential Boosting         | Focus on hard-to-classify samples; minimize residual classification errors     |
| Soft Voting Ensemble       | Classification          | Meta-Ensemble               | Combine diverse classifiers for higher accuracy and better-calibrated probabilities |
| Stratified K-Fold CV       | Evaluation              | Cross-Validation            | Unbiased, variance-aware performance estimation for academic reporting         |
| Confusion Matrix / F1      | Evaluation              | Classification Metrics      | Clinical-grade evaluation balancing false negatives (dangerous) and false positives |

---

*© 2026 PulseVision Research. Classification of Heart Sound Signals Using Machine Learning.*

