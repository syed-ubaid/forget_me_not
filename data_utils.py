"""
data_utils.py — Dataset utilities for forget_me_not
Handles synthetic data generation and train/forget/test splits.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def generate_dataset(n_samples: int = 500, n_features: int = 10,
                     random_state: int = 42):
    """
    Generate a synthetic binary classification dataset.

    Returns:
        X (ndarray), y (ndarray)
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        random_state=random_state,
    )
    return X, y


def make_splits(X, y, forget_size: int = 50, test_size: float = 0.2,
                random_state: int = 42):
    """
    Split data into train, forget, and test sets.

    The 'forget' set is a subset of the training data whose influence
    we want to remove from the model.

    Returns:
        X_train, X_forget, X_test, y_train, y_forget, y_test,
        forget_indices (indices in X_train)
    """
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    rng = np.random.RandomState(random_state)
    forget_indices = rng.choice(len(X_train_full), size=forget_size, replace=False)
    retain_indices = np.setdiff1d(np.arange(len(X_train_full)), forget_indices)

    X_forget = X_train_full[forget_indices]
    y_forget = y_train_full[forget_indices]
    X_train = X_train_full[retain_indices]
    y_train = y_train_full[retain_indices]

    return X_train, X_forget, X_test, y_train, y_forget, y_test


if __name__ == "__main__":
    X, y = generate_dataset()
    X_train, X_forget, X_test, y_train, y_forget, y_test = make_splits(X, y)
    print(f"Train   : {X_train.shape[0]} samples")
    print(f"Forget  : {X_forget.shape[0]} samples  ← to be unlearned")
    print(f"Test    : {X_test.shape[0]} samples")
