import joblib
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from pcg_heart_sound_ml.preprocess import preprocess_signal
from pcg_heart_sound_ml.features import extract_features
import librosa

def main():
    MODEL_PATH = "pcg_heart_sound_ml/heart_sound_model.joblib"
    DATA_ROOT = "pcg_heart_sound_ml/data"
    
    if not os.path.exists(MODEL_PATH):
        print("Model not found")
        return

    # Manually load some samples since the data_loader has path issues
    X = []
    y = []
    
    count = 0
    max_samples = 50 # Small subset for quick extraction
    
    for root, dirs, files in os.walk(DATA_ROOT):
        if "REFERENCE.csv" in files:
            df = pd.read_csv(os.path.join(root, "REFERENCE.csv"), header=None)
            for _, row in df.iterrows():
                file_id = row[0]
                label = 1 if row[1] == 1 else 0 # 1 is abnormal
                wav_path = os.path.join(root, file_id + ".wav")
                
                if os.path.exists(wav_path):
                    try:
                        sig, sr = librosa.load(wav_path, sr=2000)
                        proc_sig = preprocess_signal(sig, sr)
                        feats = extract_features(proc_sig, sr)
                        X.append(feats)
                        y.append(label)
                        count += 1
                    except:
                        continue
                
                if count >= max_samples:
                    break
        if count >= max_samples:
            break
            
    model = joblib.load(MODEL_PATH)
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
    print(json.dumps(metrics))

if __name__ == "__main__":
    main()
