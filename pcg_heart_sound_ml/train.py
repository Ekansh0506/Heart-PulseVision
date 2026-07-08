import json
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, f1_score, make_scorer


def train_model(
    X,
    y,
    config_path="config.json"
):
    X = np.array(X)
    y = np.array(y)

    with open(config_path, "r") as f:
        cfg = json.load(f)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.get("test_size", 0.2),
        random_state=cfg.get("random_state", 42),
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scorer = make_scorer(f1_score)

    print("Training SVM...")
    best_svm = SVC(C=10, gamma='scale', kernel='rbf', class_weight='balanced', probability=True, random_state=42)
    best_svm.fit(X_train_scaled, y_train)
    svm_score = f1_score(y_train, best_svm.predict(X_train_scaled))
    print(f"SVM trained, F1: {svm_score:.4f}")

    print("Training Random Forest...")
    best_rf = RandomForestClassifier(n_estimators=150, max_depth=20, class_weight='balanced', random_state=42, n_jobs=-1)
    best_rf.fit(X_train_scaled, y_train)
    rf_score = f1_score(y_train, best_rf.predict(X_train_scaled))
    print(f"RF trained, F1: {rf_score:.4f}")

    print("Training Gradient Boosting...")
    best_gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    best_gb.fit(X_train_scaled, y_train)
    gb_score = f1_score(y_train, best_gb.predict(X_train_scaled))
    print(f"GB trained, F1: {gb_score:.4f}")

    print("Creating Ensemble Voting Classifier...")
    ensemble = VotingClassifier(
        estimators=[
            ('svm', best_svm),
            ('rf', best_rf),
            ('gb', best_gb)
        ],
        voting='soft'
    )
    ensemble.fit(X_train_scaled, y_train)

    models = {
        'svm': (best_svm, svm_score),
        'rf': (best_rf, rf_score),
        'gb': (best_gb, gb_score),
        'ensemble': (ensemble, None)
    }

    print("\nEvaluating all models on test set:")
    best_model = None
    best_test_f1 = 0
    best_name = ""
    
    for name, (model, cv_score) in models.items():
        y_pred = model.predict(X_test_scaled)
        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred)
        print(f"{name.upper()}: Test Accuracy={test_acc:.4f}, Test F1={test_f1:.4f}")
        
        if test_f1 > best_test_f1:
            best_test_f1 = test_f1
            best_model = model
            best_name = name

    print(f"\nBest model: {best_name.upper()} with F1={best_test_f1:.4f}")

    final_pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", best_model)
    ])

    print("Model training completed")

    return final_pipeline, X_test, y_test
