"""
train.py — Model Training Module for forget_me_not

Trains a Logistic Regression classifier and saves it to disk using joblib.
The saved model includes the training index metadata so we can track
which samples were in the forget set.
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from data_utils import generate_dataset, make_splits

MODEL_PATH = "model.pkl"
METADATA_PATH = "model_meta.pkl"


def train_model(X_train, y_train, random_state: int = 42) -> LogisticRegression:
    """Train and return a Logistic Regression classifier."""
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        solver="lbfgs",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, label: str = "Model") -> float:
    """Print evaluation metrics and return accuracy."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  Accuracy : {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Class 0", "Class 1"]))
    return acc


def save_model(model, forget_indices, X_forget, y_forget):
    """Persist the model and forget-set metadata to disk."""
    joblib.dump(model, MODEL_PATH)
    joblib.dump(
        {"forget_indices": forget_indices, "X_forget": X_forget, "y_forget": y_forget},
        METADATA_PATH,
    )
    print(f"\n✅ Model saved       → {MODEL_PATH}")
    print(f"✅ Metadata saved    → {METADATA_PATH}")


def load_model():
    """Load the saved model and metadata. Returns (model, meta_dict)."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No model found at '{MODEL_PATH}'. Run 'python cli.py train' first."
        )
    model = joblib.load(MODEL_PATH)
    meta = joblib.load(METADATA_PATH)
    return model, meta


if __name__ == "__main__":
    print("🧠 Training model on full dataset (including forget set)...\n")
    X, y = generate_dataset()
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(X, y)

    # Combine retain + forget for initial training
    X_train_full = np.vstack([X_train, X_forget])
    y_train_full = np.concatenate([y_train, y_forget])
    forget_indices = np.arange(len(X_train), len(X_train_full))

    model = train_model(X_train_full, y_train_full)
    evaluate_model(model, X_test, y_test, label="Original Model (with forget set)")
    save_model(model, forget_indices, X_forget, y_forget)
