import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score


def cross_validate_model(
    X,
    y,
    folds=5,
    random_state=42
):
    """
    Perform stratified k-fold cross-validation.

    Parameters
    ----------
    X : list or np.ndarray
        Feature vectors
    y : list or np.ndarray
        Labels (0 = Normal, 1 = Abnormal)
    folds : int
        Number of cross-validation folds
    random_state : int

    Returns
    -------
    None
    """

    X = np.array(X)
    y = np.array(y)

    skf = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_state
    )

    accuracies = []
    sensitivities = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel="rbf",
                class_weight="balanced",
                probability=False,
                random_state=random_state
            ))
        ])

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        sens = recall_score(y_test, y_pred)  # Sensitivity

        accuracies.append(acc)
        sensitivities.append(sens)

        print(
            f"Fold {fold} | "
            f"Accuracy: {acc:.4f}, "
            f"Sensitivity: {sens:.4f}"
        )

    print("\n===== Cross-Validation Summary =====")
    print(
        f"Accuracy     : {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}"
    )
    print(
        f"Sensitivity  : {np.mean(sensitivities):.4f} ± {np.std(sensitivities):.4f}"
    )
