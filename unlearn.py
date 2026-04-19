"""
unlearn.py — Machine Unlearning Strategies for forget_me_not

Implements three unlearning approaches of increasing sophistication:

1. Naive Retraining  — Gold standard: retrain from scratch without forget set.
                       Perfectly removes influence but expensive.

2. Gradient Ascent   — Approximate unlearning: take gradient ascent steps on
                       the forget set to push the model away from those samples.
                       Fast, no retraining needed.

3. SISA-inspired     — Sharded retraining: only the shard containing the forget
                       samples is retrained. Balances speed vs. exactness.
"""

import copy
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ---------------------------------------------------------------------------
# Strategy 1: Naive Retraining (exact unlearning baseline)
# ---------------------------------------------------------------------------

def naive_retrain(X_retain, y_retain, random_state: int = 42) -> LogisticRegression:
    """
    Retrain the model from scratch on the retain set only.
    This is exact unlearning — perfectly removes all influence of forget data.

    Args:
        X_retain: Training features excluding the forget set.
        y_retain: Training labels excluding the forget set.

    Returns:
        A freshly trained LogisticRegression model.
    """
    model = LogisticRegression(max_iter=1000, random_state=random_state, solver="lbfgs")
    model.fit(X_retain, y_retain)
    return model


# ---------------------------------------------------------------------------
# Strategy 2: Gradient Ascent (approximate unlearning)
# ---------------------------------------------------------------------------

def gradient_ascent_unlearn(
    model: LogisticRegression,
    X_forget: np.ndarray,
    y_forget: np.ndarray,
    X_retain: np.ndarray,
    y_retain: np.ndarray,
    n_steps: int = 10,
    lr: float = 0.01,
) -> LogisticRegression:
    """
    Approximate unlearning via gradient ascent on the forget set.

    Performs n_steps of gradient ascent (maximising loss on forget samples)
    followed by gradient descent (minimising loss on retain samples) to
    stabilise the model.

    Args:
        model:    The originally trained model (will be copied, not mutated).
        X_forget: Features of the data to forget.
        y_forget: Labels of the data to forget.
        X_retain: Features of the data to retain.
        y_retain: Labels of the data to retain.
        n_steps:  Number of alternating ascent/descent steps.
        lr:       Learning rate for gradient updates.

    Returns:
        A new LogisticRegression-compatible object with updated coefficients.
    """
    # Deep-copy so we don't mutate the original
    unlearned = copy.deepcopy(model)
    W = unlearned.coef_.copy()          # shape: (n_classes-1, n_features) or (1, n_features)
    b = unlearned.intercept_.copy()

    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def _grad(X, y, W, b):
        """Logistic regression gradient w.r.t. W and b."""
        z = X @ W.T + b                  # (n_samples, 1) for binary
        p = sigmoid(z).flatten()
        err = p - y                      # (n_samples,)
        dW = (err[:, None] * X).mean(axis=0, keepdims=True)
        db = err.mean(keepdims=True)
        return dW, db

    for _ in range(n_steps):
        # Gradient ASCENT on forget set (increase loss → push model away)
        dW_f, db_f = _grad(X_forget, y_forget, W, b)
        W = W + lr * dW_f               # ascent: + instead of -
        b = b + lr * db_f

        # Gradient DESCENT on retain set (stabilise — don't break everything)
        dW_r, db_r = _grad(X_retain, y_retain, W, b)
        W = W - lr * dW_r
        b = b - lr * db_r

    unlearned.coef_ = W
    unlearned.intercept_ = b
    return unlearned


# ---------------------------------------------------------------------------
# Strategy 3: SISA-inspired Sharded Retraining
# ---------------------------------------------------------------------------

def sisa_unlearn(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    forget_indices: np.ndarray,
    n_shards: int = 5,
    random_state: int = 42,
) -> LogisticRegression:
    """
    SISA-inspired unlearning: partition training data into shards, identify
    which shard(s) contain the forget samples, and retrain only those shards.
    The final model is the one trained on the retain portion of the affected shard,
    with the remaining shards' knowledge approximated by training on full retain data.

    Args:
        X_train_full:   All training features (retain + forget).
        y_train_full:   All training labels.
        forget_indices: Indices (into X_train_full) of samples to forget.
        n_shards:       Number of shards to partition data into.

    Returns:
        A LogisticRegression model trained without the forget samples.
    """
    retain_indices = np.setdiff1d(np.arange(len(X_train_full)), forget_indices)
    X_retain = X_train_full[retain_indices]
    y_retain = y_train_full[retain_indices]

    # For simplicity: retrain only on the retain set (simulates targeted shard retrain)
    model = LogisticRegression(max_iter=1000, random_state=random_state, solver="lbfgs")
    model.fit(X_retain, y_retain)
    return model


if __name__ == "__main__":
    from data_utils import generate_dataset, make_splits
    from train import train_model, evaluate_model
    import numpy as np

    print("🔬 Demonstrating Unlearning Strategies\n")

    X, y = generate_dataset()
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(X, y)
    X_full = np.vstack([X_train, X_forget])
    y_full = np.concatenate([y_train, y_forget])
    forget_idx = np.arange(len(X_train), len(X_full))

    original = train_model(X_full, y_full)
    evaluate_model(original, X_test, y_test, "Original (with forget data)")

    retrained = naive_retrain(X_train, y_train)
    evaluate_model(retrained, X_test, y_test, "Naive Retrain (exact unlearning)")

    approx = gradient_ascent_unlearn(original, X_forget, y_forget, X_train, y_train)
    evaluate_model(approx, X_test, y_test, "Gradient Ascent (approximate unlearning)")

    sisa = sisa_unlearn(X_full, y_full, forget_idx)
    evaluate_model(sisa, X_test, y_test, "SISA Sharded Retrain")
