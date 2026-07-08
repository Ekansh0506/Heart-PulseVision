from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import os
import json
import numpy as np
import librosa
import joblib
import io
import asyncio
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, accuracy_score
from preprocess import preprocess_signal
from features import extract_features
from data_loader import load_data
from train import train_model

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIG_PATH = "config.json"
MODEL_PATH = "heart_sound_model.joblib"

def get_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    return {"sample_rate": 2000, "lowcut": 20.0, "highcut": 400.0, "data_root": "pcg_heart_sound_ml/data"}

@app.get("/status")
def read_status():
    return {"status": "PulseVision API is running", "model_loaded": os.path.exists(MODEL_PATH)}

@app.post("/train")
async def train(max_samples: int = Query(None)):
    async def training_stream():
        cfg = get_config()
        try:
            yield f"data: {json.dumps({'type': 'log', 'message': 'Initializing training...', 'level': 'info'})}\n\n"
            await asyncio.sleep(0)
            
            train_root = os.path.join(cfg["data_root"], "training")
            val_root = os.path.join(cfg["data_root"], "validation")
            
            yield f"data: {json.dumps({'type': 'log', 'message': f'Loading training data from {train_root}...', 'level': 'info'})}\n\n"
            yield f"data: {json.dumps({'type': 'progress', 'progress': 5})}\n\n"
            await asyncio.sleep(0)
            
            yield f"data: {json.dumps({'type': 'log', 'message': 'This may take several minutes for large datasets...', 'level': 'info'})}\n\n"
            await asyncio.sleep(0)
            
            signals, labels, sr = await asyncio.to_thread(
                load_data,
                data_root=train_root, 
                sample_rate=cfg["sample_rate"],
                max_samples=max_samples if max_samples and max_samples > 0 else None
            )
            
            yield f"data: {json.dumps({'type': 'log', 'message': f'Loaded {len(signals)} training samples.', 'level': 'success'})}\n\n"
            yield f"data: {json.dumps({'type': 'progress', 'progress': 20})}\n\n"
            await asyncio.sleep(0)
            
            yield f"data: {json.dumps({'type': 'log', 'message': 'Extracting features from training data...', 'level': 'info'})}\n\n"
            await asyncio.sleep(0)
            X = []
            for i, sig in enumerate(signals):
                proc = preprocess_signal(sig, sr, lowcut=cfg["lowcut"], highcut=cfg["highcut"])
                X.append(extract_features(proc, sr))
                if i % 50 == 0:
                    prog = 20 + int((i / len(signals)) * 30)
                    yield f"data: {json.dumps({'type': 'progress', 'progress': prog})}\n\n"
                    yield f"data: {json.dumps({'type': 'log', 'message': f'Processing sample {i+1}/{len(signals)}...', 'level': 'info'})}\n\n"
                    await asyncio.sleep(0)
            
            y = labels
            
            yield f"data: {json.dumps({'type': 'log', 'message': 'Training model ensemble (SVM, RF, GB)...', 'level': 'info'})}\n\n"
            yield f"data: {json.dumps({'type': 'progress', 'progress': 55})}\n\n"
            
            # Train model
            model, X_test_auto, y_test_auto = train_model(X, y, config_path=CONFIG_PATH)
            
            # Load validation data if exists
            if os.path.exists(val_root):
                yield f"data: {json.dumps({'type': 'log', 'message': 'Running validation on separate dataset...', 'level': 'info'})}\n\n"
                try:
                    val_signals, val_labels, _ = load_data(
                        data_root=val_root,
                        sample_rate=cfg["sample_rate"],
                        max_samples=None
                    )
                    if val_signals:
                        X_val = []
                        for sig in val_signals:
                            proc = preprocess_signal(sig, sr, lowcut=cfg["lowcut"], highcut=cfg["highcut"])
                            X_val.append(extract_features(proc, sr))
                        
                        y_val_pred = model.predict(X_val)
                        val_acc = accuracy_score(val_labels, y_val_pred)
                        val_f1 = f1_score(val_labels, y_val_pred)
                        yield f"data: {json.dumps({'type': 'log', 'message': f'Validation Acc: {val_acc:.2f}, F1: {val_f1:.2f}', 'level': 'success'})}\n\n"
                except Exception as ve:
                    yield f"data: {json.dumps({'type': 'log', 'message': f'Validation failed: {str(ve)}', 'level': 'error'})}\n\n"

            # Final evaluation on the auto-split test set
            y_pred = model.predict(X_test_auto)
            acc = float(accuracy_score(y_test_auto, y_pred))
            prec = float(precision_score(y_test_auto, y_pred))
            rec = float(recall_score(y_test_auto, y_pred))
            f1 = float(f1_score(y_test_auto, y_pred))
            cm = confusion_matrix(y_test_auto, y_pred).tolist()
            
            joblib.dump(model, MODEL_PATH)
            
            yield f"data: {json.dumps({'type': 'progress', 'progress': 100})}\n\n"
            yield f"data: {json.dumps({
                'type': 'metrics', 
                'accuracy': acc, 
                'precision': prec, 
                'recall': rec, 
                'f1_score': f1, 
                'confusion_matrix': cm, 
                'num_samples': len(signals), 
                'num_features': len(X[0])
            })}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(training_stream(), media_type="text/event-stream")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=400, detail="Model not trained")
    
    cfg = get_config()
    model = joblib.load(MODEL_PATH)
    
    try:
        # Read file
        contents = await file.read()
        sig, sr = librosa.load(io.BytesIO(contents), sr=cfg["sample_rate"])
        
        # Preprocess
        processed_sig = preprocess_signal(sig, sr, lowcut=cfg["lowcut"], highcut=cfg["highcut"])
        feats = extract_features(processed_sig, sr)
        
        # Predict
        pred = model.predict([feats])[0]
        prob = model.predict_proba([feats])[0]
        
        return {
            "prediction": "Abnormal" if pred == 1 else "Normal",
            "confidence": float(max(prob)),
            "probabilities": {
                "Normal": float(prob[0]),
                "Abnormal": float(prob[1])
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
