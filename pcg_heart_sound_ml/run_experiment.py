from data_loader import load_data
from preprocess import preprocess_signal
from features import extract_features
from train import train_model
from evaluate import evaluate_model
from cross_validate import cross_validate_model

import json


def main():
    print("========== PCG Heart Sound Classification ==========")

    # Load configuration
    with open("config.json", "r") as f:
        cfg = json.load(f)

    # --------------------------------------------------
    # Step 1: Load data
    # --------------------------------------------------
    print("\n[1] Loading PCG dataset...")
    signals, labels, sr = load_data(
        data_root=cfg.get("data_root", "data"),
        sample_rate=cfg.get("sample_rate", 2000)
    )

    # --------------------------------------------------
    # Step 2: Preprocess signals
    # --------------------------------------------------
    print("[2] Preprocessing signals...")
    processed_signals = [
        preprocess_signal(
            sig,
            sr,
            lowcut=cfg.get("lowcut", 20.0),
            highcut=cfg.get("highcut", 400.0)
        )
        for sig in signals
    ]

    # --------------------------------------------------
    # Step 3: Feature extraction
    # --------------------------------------------------
    print("[3] Extracting features...")
    X = [
        extract_features(sig, sr)
        for sig in processed_signals
    ]
    y = labels

    # --------------------------------------------------
    # Step 4: Cross-validation (PhD requirement)
    # --------------------------------------------------
    print("\n[4] Running cross-validation...")
    cross_validate_model(
        X,
        y,
        folds=cfg.get("cv_folds", 5),
        random_state=cfg.get("random_state", 42)
    )

    # --------------------------------------------------
    # Step 5: Train final model and evaluate
    # --------------------------------------------------
    print("\n[5] Training final model...")
    model, X_test, y_test = train_model(X, y)

    print("\n[6] Evaluating final model...")
    evaluate_model(model, X_test, y_test)

    print("\n========== Experiment Completed ==========")


if __name__ == "__main__":
    main()
