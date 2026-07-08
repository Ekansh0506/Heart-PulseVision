import streamlit as st
import os
import json
import numpy as np
import librosa
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from data_loader import load_data
from preprocess import preprocess_signal
from features import extract_features
from train import train_model
from evaluate import evaluate_model

st.set_page_config(page_title="Heart Sound Classifier", layout="wide")

st.title("🫀 PCG Heart Sound Classification")
st.markdown("""
This application classifies heart sound (PCG) recordings into **Normal** or **Abnormal** categories using an **Ensemble ML Model** (SVM + Random Forest + Gradient Boosting).
""")

st.sidebar.header("Settings")
if os.path.exists("config.json"):
    with open("config.json", "r") as f:
        cfg = json.load(f)
else:
    cfg = {"sample_rate": 2000, "lowcut": 20.0, "highcut": 400.0, "data_root": "data"}

metrics_path = "model_metrics.json"

st.header("1. Model Training")
model_path = "heart_sound_model.joblib"

num_samples = st.sidebar.selectbox("Training Samples", [100, 200, 500, 1000, "All"], index=0)

if st.button(f"🚀 Train Model ({num_samples} samples)"):
    max_samples = None if num_samples == "All" else num_samples
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    status_text.text("Step 1/4: Loading data...")
    progress_bar.progress(10)
    signals, labels, sr = load_data(
        data_root=cfg["data_root"], 
        sample_rate=cfg["sample_rate"],
        max_samples=max_samples
    )
    
    status_text.text("Step 2/4: Preprocessing signals...")
    progress_bar.progress(25)
    processed_signals = [preprocess_signal(sig, sr, lowcut=cfg["lowcut"], highcut=cfg["highcut"]) for sig in signals]
    
    status_text.text("Step 3/4: Extracting features (MFCCs, Wavelets, Spectral...)...")
    progress_bar.progress(40)
    X = [extract_features(sig, sr) for sig in processed_signals]
    y = labels
    
    status_text.text("Step 4/4: Training Ensemble Model (SVM + RF + GB with GridSearchCV)...")
    progress_bar.progress(60)
    
    model, X_test, y_test = train_model(X, y)
    
    progress_bar.progress(90)
    status_text.text("Evaluating model...")
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "num_samples": len(signals),
        "num_features": len(X[0]) if X else 0
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f)
    
    joblib.dump(model, model_path)
    progress_bar.progress(100)
    status_text.text("Training completed!")
    st.success(f"✅ Model trained on {len(signals)} samples with {len(X[0])} features!")

st.header("📊 Model Performance")
if os.path.exists(metrics_path):
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    col2.metric("Precision", f"{metrics['precision']*100:.2f}%")
    col3.metric("Recall", f"{metrics['recall']*100:.2f}%")
    col4.metric("F1-Score", f"{metrics['f1_score']*100:.2f}%")
    
    st.markdown(f"**Training Info:** {metrics.get('num_samples', 'N/A')} samples, {metrics.get('num_features', 'N/A')} features")
    
    st.subheader("Confusion Matrix")
    cm = np.array(metrics['confusion_matrix'])
    col_cm1, col_cm2 = st.columns([1, 2])
    with col_cm1:
        st.write("```")
        st.write(f"              Predicted")
        st.write(f"            Normal  Abnormal")
        st.write(f"Actual Normal    {cm[0][0]:4d}    {cm[0][1]:4d}")
        st.write(f"     Abnormal    {cm[1][0]:4d}    {cm[1][1]:4d}")
        st.write("```")
else:
    st.info("Train the model to see performance metrics.")

# Prediction Section
st.header("2. Classification")
if os.path.exists(model_path):
    model = joblib.load(model_path)
    uploaded_file = st.file_uploader("Upload a heart sound recording (.wav)", type=["wav"])
    
    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        
        if st.button("Classify"):
            with st.spinner("Analyzing..."):
                # Load and preprocess
                sig, sr = librosa.load(uploaded_file, sr=cfg["sample_rate"])
                processed_sig = preprocess_signal(sig, sr, lowcut=cfg["lowcut"], highcut=cfg["highcut"])
                feats = extract_features(processed_sig, sr)
                
                # Predict
                pred = model.predict([feats])[0]
                prob = model.predict_proba([feats])[0]
                
                label = "Abnormal" if pred == 1 else "Normal"
                color = "red" if pred == 1 else "green"
                
                st.markdown(f"### Result: :{color}[{label}]")
                st.write(f"Confidence: {max(prob)*100:.2f}%")
else:
    st.info("Please train the model first to enable classification.")

# Data Info
st.header("Dataset Overview")
if os.path.exists(cfg["data_root"]):
    subdirs = [d for d in os.listdir(cfg["data_root"]) if os.path.isdir(os.path.join(cfg["data_root"], d))]
    st.write(f"Data root: `{cfg['data_root']}`")
    st.write(f"Folders found: {', '.join(subdirs)}")
else:
    st.error(f"Data directory `{cfg['data_root']}` not found.")
