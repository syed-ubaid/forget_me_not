"""
evaluate.py — Unlearning Verification via Membership Inference Attack (MIA)

A Membership Inference Attack tests whether, given a model and a sample,
an adversary can determine if that sample was used in training.

If unlearning was successful, the model should classify forget-set samples
with similar confidence to unseen test samples (i.e., it no longer
"remembers" them).

We use a simple shadow-model / confidence-threshold MIA as a proxy metric.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from typing import Tuple


def _confidence_scores(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    """Return the max predicted probability (confidence) for each sample."""
    probs = model.predict_proba(X)
    return probs.max(axis=1)


def membership_inference_score(
    model: LogisticRegression,
    X_forget: np.ndarray,
    X_test: np.ndarray,
) -> dict:
    """
    Estimate MIA advantage: how confidently the model predicts forget-set samples
    vs. unseen test samples.

    A well-unlearned model should show similar confidence distributions for
    both groups (low MIA advantage).

    Returns a dict with:
      - forget_conf_mean:  avg confidence on forget samples
      - test_conf_mean:    avg confidence on test samples
      - mia_advantage:     |forget_conf_mean - test_conf_mean| (0=perfect unlearning)
      - verdict:           'UNLEARNED' / 'PARTIAL' / 'NOT UNLEARNED'
    """
    forget_conf = _confidence_scores(model, X_forget)
    test_conf = _confidence_scores(model, X_test)

    adv = float(np.abs(forget_conf.mean() - test_conf.mean()))

    if adv < 0.02:
        verdict = "✅ UNLEARNED    (MIA advantage negligible)"
    elif adv < 0.08:
        verdict = "⚠️  PARTIAL      (some residual influence detected)"
    else:
        verdict = "❌ NOT UNLEARNED (forget data still influences model)"

    return {
        "forget_conf_mean": round(float(forget_conf.mean()), 4),
        "test_conf_mean":   round(float(test_conf.mean()), 4),
        "mia_advantage":    round(adv, 4),
        "verdict":          verdict,
    }


def compare_models(
    original: LogisticRegression,
    unlearned: LogisticRegression,
    X_forget: np.ndarray,
    X_test: np.ndarray,
    label: str = "Unlearned Model",
) -> None:
    """Print a side-by-side MIA comparison between original and unlearned model."""
    orig_result = membership_inference_score(original, X_forget, X_test)
    unl_result = membership_inference_score(unlearned, X_forget, X_test)

    print(f"\n{'='*60}")
    print(f"  MIA Verification: Original vs. {label}")
    print(f"{'='*60}")
    print(f"{'Metric':<28} {'Original':>14} {'Unlearned':>14}")
    print(f"{'-'*58}")
    print(f"{'Forget set confidence':<28} {orig_result['forget_conf_mean']:>14.4f} {unl_result['forget_conf_mean']:>14.4f}")
    print(f"{'Test set confidence':<28} {orig_result['test_conf_mean']:>14.4f} {unl_result['test_conf_mean']:>14.4f}")
    print(f"{'MIA Advantage (lower=better)':<28} {orig_result['mia_advantage']:>14.4f} {unl_result['mia_advantage']:>14.4f}")
    print(f"\n  Original  → {orig_result['verdict']}")
    print(f"  Unlearned → {unl_result['verdict']}")


if __name__ == "__main__":
    import numpy as np
    from data_utils import generate_dataset, make_splits
    from train import train_model
    from unlearn import naive_retrain, gradient_ascent_unlearn

    X, y = generate_dataset()
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(X, y)
    X_full = np.vstack([X_train, X_forget])
    y_full = np.concatenate([y_train, y_forget])

    original = train_model(X_full, y_full)
    retrained = naive_retrain(X_train, y_train)
    approx = gradient_ascent_unlearn(original, X_forget, y_forget, X_train, y_train)

    compare_models(original, retrained, X_forget, X_test, "Naive Retrain")
    compare_models(original, approx, X_forget, X_test, "Gradient Ascent")
