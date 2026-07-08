
import os
import json
import joblib
import numpy as np
from pcg_heart_sound_ml.data_loader import load_data
from pcg_heart_sound_ml.preprocess import preprocess_signal
from pcg_heart_sound_ml.features import extract_features
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import sys

def evaluate():
    MODEL_PATH = "pcg_heart_sound_ml/heart_sound_model.joblib"
    DATA_ROOT = "pcg_heart_sound_ml/data/training"
    
    if not os.path.exists(MODEL_PATH):
        print(json.dumps({"error": "Model not found"}))
        return

    model = joblib.load(MODEL_PATH)
    
    # Load 300 samples for evaluation
    signals, labels, sr = load_data(data_root=DATA_ROOT, sample_rate=2000, max_samples=300)
    
    X = []
    y = []
    for sig, label in zip(signals, labels):
        try:
            proc = preprocess_signal(sig, sr)
            feats = extract_features(proc, sr)
            X.append(feats)
            y.append(label)
        except:
            continue
            
    y_pred = model.predict(X)
    
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred)
    rec = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)
    
    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1Score": float(f1),
        "confusionMatrix": {
            "trueNormal": int(cm[0][0]) if len(cm) > 1 else int(cm[0][0]),
            "falseAbnormal": int(cm[0][1]) if len(cm) > 1 else 0,
            "falseNormal": int(cm[1][0]) if len(cm) > 1 else 0,
            "trueAbnormal": int(cm[1][1]) if len(cm) > 1 else 0
        }
    }
    sys.stdout.write(json.dumps(metrics) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    evaluate()
