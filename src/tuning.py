"""
Optuna Hyperparameter Tuning for Kaggle Playground Series S6E1
"""

import optuna
from optuna.samplers import TPESampler
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from typing import Dict, Any, List, Tuple, Callable
import warnings
import json
import os

from cv_setup import calculate_rmse

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)


def create_xgb_objective(
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str]
) -> Callable:
    """Create Optuna objective function for XGBoost."""

    def objective(trial):
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'n_estimators': 5000,
            'early_stopping_rounds': 100,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0
        }

        cv_scores = []

        for train_idx, val_idx in folds:
            X_train_fold = X.iloc[train_idx][feature_cols]
            X_val_fold = X.iloc[val_idx][feature_cols]
            y_train_fold = y.iloc[train_idx]
            y_val_fold = y.iloc[val_idx]

            model = xgb.XGBRegressor(**params)
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                verbose=False
            )

            val_pred = model.predict(X_val_fold)
            cv_scores.append(calculate_rmse(y_val_fold.values, val_pred))

        return np.mean(cv_scores)

    return objective


def create_lgb_objective(
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str]
) -> Callable:
    """Create Optuna objective function for LightGBM."""

    def objective(trial):
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 127),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
            'bagging_freq': 5,
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'n_estimators': 5000,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }

        cv_scores = []

        for train_idx, val_idx in folds:
            X_train_fold = X.iloc[train_idx][feature_cols]
            X_val_fold = X.iloc[val_idx][feature_cols]
            y_train_fold = y.iloc[train_idx]
            y_val_fold = y.iloc[val_idx]

            callbacks = [
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=0)
            ]

            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                callbacks=callbacks
            )

            val_pred = model.predict(X_val_fold)
            cv_scores.append(calculate_rmse(y_val_fold.values, val_pred))

        return np.mean(cv_scores)

    return objective


def create_cat_objective(
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    cat_features: List[int] = None
) -> Callable:
    """Create Optuna objective function for CatBoost."""

    def objective(trial):
        params = {
            'loss_function': 'RMSE',
            'iterations': 5000,
            'depth': trial.suggest_int('depth', 4, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1.0, 10.0, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'random_strength': trial.suggest_float('random_strength', 0.0, 1.0),
            'border_count': trial.suggest_int('border_count', 32, 255),
            'random_seed': 42,
            'early_stopping_rounds': 100,
            'verbose': False,
            'thread_count': -1
        }

        if cat_features:
            params['cat_features'] = cat_features

        cv_scores = []

        for train_idx, val_idx in folds:
            X_train_fold = X.iloc[train_idx][feature_cols]
            X_val_fold = X.iloc[val_idx][feature_cols]
            y_train_fold = y.iloc[train_idx]
            y_val_fold = y.iloc[val_idx]

            model = CatBoostRegressor(**params)
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=(X_val_fold, y_val_fold),
                verbose=False
            )

            val_pred = model.predict(X_val_fold)
            cv_scores.append(calculate_rmse(y_val_fold.values, val_pred))

        return np.mean(cv_scores)

    return objective


def tune_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    n_trials: int = 50,
    study_name: str = 'xgboost_study'
) -> Dict[str, Any]:
    """
    Tune XGBoost hyperparameters with Optuna.

    Returns:
        Dictionary with best parameters
    """
    print(f"\n{'='*50}")
    print("Tuning XGBoost...")
    print(f"{'='*50}")

    objective = create_xgb_objective(X, y, folds, feature_cols)

    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler,
        study_name=study_name
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest XGBoost CV RMSE: {study.best_value:.5f}")
    print(f"Best parameters: {study.best_params}")

    return study.best_params


def tune_lightgbm(
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    n_trials: int = 50,
    study_name: str = 'lightgbm_study'
) -> Dict[str, Any]:
    """
    Tune LightGBM hyperparameters with Optuna.

    Returns:
        Dictionary with best parameters
    """
    print(f"\n{'='*50}")
    print("Tuning LightGBM...")
    print(f"{'='*50}")

    objective = create_lgb_objective(X, y, folds, feature_cols)

    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler,
        study_name=study_name
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest LightGBM CV RMSE: {study.best_value:.5f}")
    print(f"Best parameters: {study.best_params}")

    return study.best_params


def tune_catboost(
    X: pd.DataFrame,
    y: pd.Series,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    feature_cols: List[str],
    cat_features: List[int] = None,
    n_trials: int = 30,
    study_name: str = 'catboost_study'
) -> Dict[str, Any]:
    """
    Tune CatBoost hyperparameters with Optuna.

    Returns:
        Dictionary with best parameters
    """
    print(f"\n{'='*50}")
    print("Tuning CatBoost...")
    print(f"{'='*50}")

    objective = create_cat_objective(X, y, folds, feature_cols, cat_features)

    sampler = TPESampler(seed=42)
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler,
        study_name=study_name
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest CatBoost CV RMSE: {study.best_value:.5f}")
    print(f"Best parameters: {study.best_params}")

    return study.best_params


def save_best_params(params: Dict[str, Any], model_name: str, output_dir: str = 'models'):
    """Save best parameters to JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = f'{output_dir}/{model_name}_best_params.json'
    with open(filepath, 'w') as f:
        json.dump(params, f, indent=2)
    print(f"Saved best params to {filepath}")


def load_best_params(model_name: str, output_dir: str = 'models') -> Dict[str, Any]:
    """Load best parameters from JSON file."""
    filepath = f'{output_dir}/{model_name}_best_params.json'
    with open(filepath, 'r') as f:
        params = json.load(f)
    return params


if __name__ == '__main__':
    import sys
    sys.path.insert(0, '/home/ubuntu/projects/Predicting-Student-Test-Scores/src')

    from preprocessing import load_data, preprocess_data, get_feature_columns
    from cv_setup import create_folds

    # Load and preprocess data
    data_dir = '/home/ubuntu/projects/Predicting-Student-Test-Scores'
    train, test, _ = load_data(data_dir)
    folds = create_folds(train)

    X_train, X_test, y_train = preprocess_data(train, test, folds)
    feature_cols = get_feature_columns()

    # Tune models (reduced trials for testing)
    xgb_params = tune_xgboost(X_train, y_train, folds, feature_cols, n_trials=10)
    save_best_params(xgb_params, 'xgboost', f'{data_dir}/models')

    lgb_params = tune_lightgbm(X_train, y_train, folds, feature_cols, n_trials=10)
    save_best_params(lgb_params, 'lightgbm', f'{data_dir}/models')

    cat_params = tune_catboost(X_train, y_train, folds, feature_cols, n_trials=10)
    save_best_params(cat_params, 'catboost', f'{data_dir}/models')
