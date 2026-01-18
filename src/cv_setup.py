"""
Cross-Validation Setup for Kaggle Playground Series S6E1
Ensures consistent folds across all experiments
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from typing import List, Tuple, Callable
import pickle
import os


# Global random state for reproducibility
RANDOM_STATE = 42
N_SPLITS = 5


def create_folds(
    train_df: pd.DataFrame,
    target_col: str = 'exam_score',
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create consistent cross-validation folds.

    All models MUST use identical folds for fair comparison
    and proper stacking/ensembling.
    """
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(kfold.split(train_df))
    return folds


def save_folds(folds: List[Tuple[np.ndarray, np.ndarray]], filepath: str = 'models/folds.pkl'):
    """Save folds to disk for reproducibility."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(folds, f)
    print(f"Saved folds to {filepath}")


def load_folds(filepath: str = 'models/folds.pkl') -> List[Tuple[np.ndarray, np.ndarray]]:
    """Load saved folds."""
    with open(filepath, 'rb') as f:
        folds = pickle.load(f)
    return folds


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Squared Error."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def cross_validate(
    model_fn: Callable,
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    fit_params: dict = None
) -> Tuple[np.ndarray, float, float, List]:
    """
    Perform cross-validation with any model.

    Args:
        model_fn: Function that returns a fresh model instance
        X: Feature DataFrame
        y: Target Series
        folds: List of (train_idx, val_idx) tuples
        feature_cols: List of feature column names to use
        fit_params: Additional parameters for model.fit()

    Returns:
        oof_predictions: Out-of-fold predictions
        cv_mean: Mean CV RMSE
        cv_std: Std of CV RMSE
        models: List of trained models
    """
    if fit_params is None:
        fit_params = {}

    oof_predictions = np.zeros(len(X))
    cv_scores = []
    models = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        X_train_fold = X.iloc[train_idx][feature_cols]
        X_val_fold = X.iloc[val_idx][feature_cols]
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        # Create fresh model instance
        model = model_fn()

        # Fit model
        model.fit(X_train_fold, y_train_fold, **fit_params)

        # Predict on validation fold
        val_pred = model.predict(X_val_fold)
        oof_predictions[val_idx] = val_pred

        # Calculate fold score
        fold_rmse = calculate_rmse(y_val_fold.values, val_pred)
        cv_scores.append(fold_rmse)

        print(f"  Fold {fold_idx + 1}: RMSE = {fold_rmse:.5f}")

        models.append(model)

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)

    print(f"\n  CV Mean RMSE: {cv_mean:.5f} (+/- {cv_std:.5f})")

    return oof_predictions, cv_mean, cv_std, models


def cross_validate_with_early_stopping(
    model_fn: Callable,
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    model_type: str = 'xgboost'
) -> Tuple[np.ndarray, float, float, List]:
    """
    Cross-validation with early stopping for gradient boosting models.

    Args:
        model_fn: Function that returns a fresh model instance
        model_type: 'xgboost', 'lightgbm', or 'catboost'
    """
    oof_predictions = np.zeros(len(X))
    cv_scores = []
    models = []
    best_iterations = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        X_train_fold = X.iloc[train_idx][feature_cols]
        X_val_fold = X.iloc[val_idx][feature_cols]
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        model = model_fn()

        if model_type == 'xgboost':
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                verbose=False
            )
            best_iter = model.best_iteration
        elif model_type == 'lightgbm':
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
            )
            best_iter = model.best_iteration_
        elif model_type == 'catboost':
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=(X_val_fold, y_val_fold),
                verbose=False
            )
            best_iter = model.best_iteration_
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        best_iterations.append(best_iter)

        val_pred = model.predict(X_val_fold)
        oof_predictions[val_idx] = val_pred

        fold_rmse = calculate_rmse(y_val_fold.values, val_pred)
        cv_scores.append(fold_rmse)

        print(f"  Fold {fold_idx + 1}: RMSE = {fold_rmse:.5f}, Best iter = {best_iter}")

        models.append(model)

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    avg_best_iter = int(np.mean(best_iterations))

    print(f"\n  CV Mean RMSE: {cv_mean:.5f} (+/- {cv_std:.5f})")
    print(f"  Avg Best Iteration: {avg_best_iter}")

    return oof_predictions, cv_mean, cv_std, models


def check_overfitting(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    feature_cols: List[str]
) -> Tuple[float, float, float]:
    """
    Check train-val gap as overfitting indicator.

    Returns:
        train_rmse, val_rmse, gap
    """
    train_pred = model.predict(X_train[feature_cols])
    val_pred = model.predict(X_val[feature_cols])

    train_rmse = calculate_rmse(y_train.values, train_pred)
    val_rmse = calculate_rmse(y_val.values, val_pred)
    gap = val_rmse - train_rmse

    return train_rmse, val_rmse, gap


if __name__ == '__main__':
    # Test CV setup
    import sys
    sys.path.insert(0, '/home/ubuntu/projects/Predicting-Student-Test-Scores/src')

    from preprocessing import load_data

    train, _, _ = load_data('/home/ubuntu/projects/Predicting-Student-Test-Scores')

    folds = create_folds(train)

    print(f"Number of folds: {len(folds)}")
    for i, (train_idx, val_idx) in enumerate(folds):
        print(f"Fold {i+1}: Train size = {len(train_idx)}, Val size = {len(val_idx)}")

    # Save folds for later use
    save_folds(folds, '/home/ubuntu/projects/Predicting-Student-Test-Scores/models/folds.pkl')
