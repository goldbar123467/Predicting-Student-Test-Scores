"""
Ensemble Strategy for Kaggle Playground Series S6E1
Implements stacking, blending, and weight optimization
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Dict, Any, Callable
import pickle
import os

from cv_setup import calculate_rmse


def generate_oof_predictions(
    model_fn: Callable,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    model_type: str = 'sklearn',
    model_name: str = 'model'
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Generate out-of-fold predictions for stacking.

    Args:
        model_fn: Function that returns a fresh model instance
        X: Training features
        y: Target variable
        X_test: Test features
        folds: List of (train_idx, val_idx) tuples
        feature_cols: Feature column names
        model_type: 'sklearn', 'xgboost', 'lightgbm', or 'catboost'
        model_name: Name for logging

    Returns:
        oof_predictions: OOF predictions for training data
        test_predictions: Averaged test predictions
        cv_rmse: Cross-validation RMSE
    """
    import xgboost as xgb
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    n_train = len(X)
    n_test = len(X_test)
    n_folds = len(folds)

    oof_predictions = np.zeros(n_train)
    test_predictions = np.zeros((n_test, n_folds))
    cv_scores = []

    print(f"\nGenerating OOF predictions for {model_name}...")

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        X_train_fold = X.iloc[train_idx][feature_cols]
        X_val_fold = X.iloc[val_idx][feature_cols]
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]
        X_test_features = X_test[feature_cols]

        model = model_fn()

        # Fit based on model type
        if model_type == 'xgboost':
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                verbose=False
            )
        elif model_type == 'lightgbm':
            callbacks = [
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=0)
            ]
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                callbacks=callbacks
            )
        elif model_type == 'catboost':
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=(X_val_fold, y_val_fold),
                verbose=False
            )
        else:  # sklearn models
            model.fit(X_train_fold, y_train_fold)

        # Predict
        val_pred = model.predict(X_val_fold)
        oof_predictions[val_idx] = val_pred

        test_pred = model.predict(X_test_features)
        test_predictions[:, fold_idx] = test_pred

        # Score
        fold_rmse = calculate_rmse(y_val_fold.values, val_pred)
        cv_scores.append(fold_rmse)
        print(f"  Fold {fold_idx + 1}: RMSE = {fold_rmse:.5f}")

    cv_rmse = np.mean(cv_scores)
    print(f"  CV Mean RMSE: {cv_rmse:.5f} (+/- {np.std(cv_scores):.5f})")

    # Average test predictions across folds
    test_predictions_mean = test_predictions.mean(axis=1)

    return oof_predictions, test_predictions_mean, cv_rmse


def generate_oof_with_seeds(
    model_fn_base: Callable,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    model_type: str,
    model_name: str,
    seeds: List[int] = [42, 123, 456]
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Generate OOF predictions with multiple seeds for diversity.

    Returns averaged predictions across all seeds.
    """
    all_oof = []
    all_test = []
    all_scores = []

    for seed in seeds:
        # Create model function with specific seed
        def model_fn_with_seed(s=seed):
            model = model_fn_base()
            if hasattr(model, 'random_state'):
                model.random_state = s
            elif hasattr(model, 'random_seed'):
                model.random_seed = s
            return model

        oof, test_pred, cv_rmse = generate_oof_predictions(
            model_fn_with_seed,
            X, y, X_test, folds, feature_cols,
            model_type, f"{model_name}_seed{seed}"
        )
        all_oof.append(oof)
        all_test.append(test_pred)
        all_scores.append(cv_rmse)

    # Average across seeds
    oof_mean = np.mean(all_oof, axis=0)
    test_mean = np.mean(all_test, axis=0)
    cv_mean = np.mean(all_scores)

    print(f"\n{model_name} Multi-seed CV RMSE: {cv_mean:.5f}")

    return oof_mean, test_mean, cv_mean


def optimize_blend_weights(
    oof_matrix: np.ndarray,
    y_true: np.ndarray,
    method: str = 'scipy'
) -> np.ndarray:
    """
    Optimize blending weights to minimize RMSE.

    Args:
        oof_matrix: Matrix of OOF predictions (n_samples, n_models)
        y_true: True target values
        method: 'scipy' for scipy.optimize, 'hill' for hill climbing

    Returns:
        Optimal weights (normalized to sum to 1)
    """
    n_models = oof_matrix.shape[1]

    def rmse_objective(weights):
        # Normalize weights
        weights = np.abs(weights)
        weights = weights / weights.sum()
        # Weighted prediction
        weighted_pred = np.average(oof_matrix, axis=1, weights=weights)
        return calculate_rmse(y_true, weighted_pred)

    if method == 'scipy':
        # Initial guess: equal weights
        initial_weights = np.ones(n_models) / n_models

        # Optimize
        result = minimize(
            rmse_objective,
            initial_weights,
            method='Nelder-Mead',
            options={'maxiter': 10000}
        )

        optimal_weights = np.abs(result.x)
        optimal_weights = optimal_weights / optimal_weights.sum()

    elif method == 'hill':
        # Hill climbing approach
        best_weights = np.ones(n_models) / n_models
        best_rmse = rmse_objective(best_weights)

        for _ in range(1000):
            # Perturb weights
            new_weights = best_weights + np.random.randn(n_models) * 0.01
            new_weights = np.abs(new_weights)
            new_weights = new_weights / new_weights.sum()

            new_rmse = rmse_objective(new_weights)
            if new_rmse < best_rmse:
                best_weights = new_weights
                best_rmse = new_rmse

        optimal_weights = best_weights

    else:
        raise ValueError(f"Unknown method: {method}")

    return optimal_weights


def stack_with_ridge(
    oof_matrix: np.ndarray,
    y_train: np.ndarray,
    test_matrix: np.ndarray,
    alpha: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Stack OOF predictions using Ridge regression.

    Args:
        oof_matrix: OOF predictions (n_train, n_models)
        y_train: True target values
        test_matrix: Test predictions (n_test, n_models)
        alpha: Ridge regularization strength

    Returns:
        stacked_oof: Stacked OOF predictions
        stacked_test: Stacked test predictions
        cv_rmse: CV RMSE of stacked model
    """
    from sklearn.model_selection import KFold

    n_train = len(oof_matrix)
    stacked_oof = np.zeros(n_train)

    # Use same fold structure for meta-learner
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    scaler = StandardScaler()
    oof_scaled = scaler.fit_transform(oof_matrix)
    test_scaled = scaler.transform(test_matrix)

    test_preds = []

    for train_idx, val_idx in kfold.split(oof_scaled):
        X_train_meta = oof_scaled[train_idx]
        X_val_meta = oof_scaled[val_idx]
        y_train_meta = y_train[train_idx]
        y_val_meta = y_train[val_idx]

        meta_model = Ridge(alpha=alpha, random_state=42)
        meta_model.fit(X_train_meta, y_train_meta)

        val_pred = meta_model.predict(X_val_meta)
        stacked_oof[val_idx] = val_pred

        fold_rmse = calculate_rmse(y_val_meta, val_pred)
        cv_scores.append(fold_rmse)

        test_preds.append(meta_model.predict(test_scaled))

    cv_rmse = np.mean(cv_scores)
    stacked_test = np.mean(test_preds, axis=0)

    print(f"\nStacked Model CV RMSE: {cv_rmse:.5f} (+/- {np.std(cv_scores):.5f})")

    return stacked_oof, stacked_test, cv_rmse


def create_ensemble_predictions(
    oof_dict: Dict[str, np.ndarray],
    test_dict: Dict[str, np.ndarray],
    y_train: np.ndarray,
    method: str = 'stack'
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, float]]:
    """
    Create final ensemble predictions.

    Args:
        oof_dict: Dictionary of model_name -> OOF predictions
        test_dict: Dictionary of model_name -> test predictions
        y_train: True target values
        method: 'stack', 'blend', or 'average'

    Returns:
        final_oof: Final OOF predictions
        final_test: Final test predictions
        cv_rmse: Final CV RMSE
        weights: Model weights (for blend method)
    """
    model_names = list(oof_dict.keys())
    n_models = len(model_names)

    # Create matrices
    oof_matrix = np.column_stack([oof_dict[name] for name in model_names])
    test_matrix = np.column_stack([test_dict[name] for name in model_names])

    if method == 'stack':
        final_oof, final_test, cv_rmse = stack_with_ridge(
            oof_matrix, y_train, test_matrix
        )
        weights = {name: 1/n_models for name in model_names}  # Equal for reporting

    elif method == 'blend':
        optimal_weights = optimize_blend_weights(oof_matrix, y_train)
        weights = {name: w for name, w in zip(model_names, optimal_weights)}

        final_oof = np.average(oof_matrix, axis=1, weights=optimal_weights)
        final_test = np.average(test_matrix, axis=1, weights=optimal_weights)
        cv_rmse = calculate_rmse(y_train, final_oof)

        print(f"\nBlended Model CV RMSE: {cv_rmse:.5f}")
        print("Optimal weights:")
        for name, w in weights.items():
            print(f"  {name}: {w:.4f}")

    elif method == 'average':
        final_oof = oof_matrix.mean(axis=1)
        final_test = test_matrix.mean(axis=1)
        cv_rmse = calculate_rmse(y_train, final_oof)
        weights = {name: 1/n_models for name in model_names}

        print(f"\nSimple Average CV RMSE: {cv_rmse:.5f}")

    else:
        raise ValueError(f"Unknown method: {method}")

    return final_oof, final_test, cv_rmse, weights


def save_oof_predictions(oof_dict: Dict[str, np.ndarray], output_dir: str = 'oof'):
    """Save OOF predictions to disk."""
    os.makedirs(output_dir, exist_ok=True)
    for name, oof in oof_dict.items():
        np.save(f'{output_dir}/{name}_oof.npy', oof)
    print(f"Saved OOF predictions to {output_dir}")


def load_oof_predictions(model_names: List[str], oof_dir: str = 'oof') -> Dict[str, np.ndarray]:
    """Load OOF predictions from disk."""
    oof_dict = {}
    for name in model_names:
        oof_dict[name] = np.load(f'{oof_dir}/{name}_oof.npy')
    return oof_dict


if __name__ == '__main__':
    # Example usage
    print("Ensemble module loaded successfully")
    print("Available functions:")
    print("  - generate_oof_predictions()")
    print("  - optimize_blend_weights()")
    print("  - stack_with_ridge()")
    print("  - create_ensemble_predictions()")
