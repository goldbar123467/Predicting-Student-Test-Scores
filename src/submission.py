"""
Main Pipeline: Generate Final Predictions for Kaggle Playground Series S6E1
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import os
import sys
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import load_data, preprocess_data, get_feature_columns
from cv_setup import create_folds, calculate_rmse, save_folds
from ensemble import (
    generate_oof_predictions,
    create_ensemble_predictions,
    save_oof_predictions
)

# Configuration
DATA_DIR = '/home/ubuntu/projects/Predicting-Student-Test-Scores'
RANDOM_STATE = 42
N_FOLDS = 5

# Tuned hyperparameters (defaults - can be replaced with tuned values)
XGB_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'n_estimators': 5000,
    'early_stopping_rounds': 100,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbosity': 0
}

LGB_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'max_depth': 6,
    'learning_rate': 0.05,
    'num_leaves': 31,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'lambda_l1': 0.1,
    'lambda_l2': 1.0,
    'n_estimators': 5000,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'verbose': -1
}

CAT_PARAMS = {
    'loss_function': 'RMSE',
    'iterations': 5000,
    'depth': 6,
    'learning_rate': 0.05,
    'l2_leaf_reg': 3,
    'random_seed': RANDOM_STATE,
    'early_stopping_rounds': 100,
    'verbose': False,
    'thread_count': -1
}


def get_xgb_model():
    return xgb.XGBRegressor(**XGB_PARAMS)


def get_lgb_model():
    return lgb.LGBMRegressor(**LGB_PARAMS)


def get_cat_model():
    return CatBoostRegressor(**CAT_PARAMS)


def postprocess_predictions(predictions: np.ndarray, min_val: float = 19.6, max_val: float = 100.0) -> np.ndarray:
    """Clip predictions to valid range."""
    return np.clip(predictions, min_val, max_val)


def validate_predictions(predictions: np.ndarray, y_train: np.ndarray):
    """Compare prediction distribution to training target distribution."""
    print("\n" + "="*50)
    print("Prediction Distribution Validation")
    print("="*50)
    print(f"Train mean: {y_train.mean():.2f}, Pred mean: {predictions.mean():.2f}")
    print(f"Train std:  {y_train.std():.2f}, Pred std:  {predictions.std():.2f}")
    print(f"Train min:  {y_train.min():.2f}, Pred min:  {predictions.min():.2f}")
    print(f"Train max:  {y_train.max():.2f}, Pred max:  {predictions.max():.2f}")


def create_submission(test_ids: np.ndarray, predictions: np.ndarray, filename: str):
    """Create submission file."""
    submission = pd.DataFrame({
        'id': test_ids,
        'exam_score': predictions
    })
    filepath = f'{DATA_DIR}/submissions/{filename}'
    submission.to_csv(filepath, index=False)
    print(f"\nSubmission saved to: {filepath}")
    print(f"Submission shape: {submission.shape}")
    print(submission.head())
    return filepath


def run_pipeline(tune: bool = False, n_tune_trials: int = 20):
    """
    Run the complete prediction pipeline.

    Args:
        tune: Whether to run hyperparameter tuning
        n_tune_trials: Number of Optuna trials per model
    """
    print("\n" + "="*60)
    print("KAGGLE PLAYGROUND SERIES S6E1: STUDENT TEST SCORES")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Create output directories
    os.makedirs(f'{DATA_DIR}/models', exist_ok=True)
    os.makedirs(f'{DATA_DIR}/oof', exist_ok=True)
    os.makedirs(f'{DATA_DIR}/submissions', exist_ok=True)

    # 1. Load Data
    print("\n" + "-"*40)
    print("Phase 1: Loading Data")
    print("-"*40)
    train, test, sample_sub = load_data(DATA_DIR)
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")

    # Store test IDs for submission
    test_ids = test['id'].values

    # 2. Create CV Folds
    print("\n" + "-"*40)
    print("Phase 2: Creating CV Folds")
    print("-"*40)
    folds = create_folds(train)
    save_folds(folds, f'{DATA_DIR}/models/folds.pkl')
    print(f"Created {len(folds)} folds")

    # 3. Preprocess Data
    print("\n" + "-"*40)
    print("Phase 3: Preprocessing Data")
    print("-"*40)
    X_train, X_test, y_train = preprocess_data(train, test, folds)
    feature_cols = get_feature_columns()
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"Features: {len(feature_cols)}")

    # 4. Optional: Hyperparameter Tuning
    if tune:
        print("\n" + "-"*40)
        print("Phase 4: Hyperparameter Tuning")
        print("-"*40)
        from tuning import tune_xgboost, tune_lightgbm, tune_catboost, save_best_params

        xgb_best = tune_xgboost(X_train, y_train, folds, feature_cols, n_trials=n_tune_trials)
        save_best_params(xgb_best, 'xgboost', f'{DATA_DIR}/models')
        XGB_PARAMS.update(xgb_best)

        lgb_best = tune_lightgbm(X_train, y_train, folds, feature_cols, n_trials=n_tune_trials)
        save_best_params(lgb_best, 'lightgbm', f'{DATA_DIR}/models')
        LGB_PARAMS.update(lgb_best)

        cat_best = tune_catboost(X_train, y_train, folds, feature_cols, n_trials=n_tune_trials)
        save_best_params(cat_best, 'catboost', f'{DATA_DIR}/models')
        CAT_PARAMS.update(cat_best)

    # 5. Generate OOF Predictions
    print("\n" + "-"*40)
    print("Phase 5: Generating OOF Predictions")
    print("-"*40)

    oof_dict = {}
    test_dict = {}

    # XGBoost
    oof_xgb, test_xgb, rmse_xgb = generate_oof_predictions(
        get_xgb_model, X_train, y_train, X_test, folds, feature_cols,
        model_type='xgboost', model_name='XGBoost'
    )
    oof_dict['xgboost'] = oof_xgb
    test_dict['xgboost'] = test_xgb

    # LightGBM
    oof_lgb, test_lgb, rmse_lgb = generate_oof_predictions(
        get_lgb_model, X_train, y_train, X_test, folds, feature_cols,
        model_type='lightgbm', model_name='LightGBM'
    )
    oof_dict['lightgbm'] = oof_lgb
    test_dict['lightgbm'] = test_lgb

    # CatBoost
    oof_cat, test_cat, rmse_cat = generate_oof_predictions(
        get_cat_model, X_train, y_train, X_test, folds, feature_cols,
        model_type='catboost', model_name='CatBoost'
    )
    oof_dict['catboost'] = oof_cat
    test_dict['catboost'] = test_cat

    # Save OOF predictions
    save_oof_predictions(oof_dict, f'{DATA_DIR}/oof')
    for name, test_pred in test_dict.items():
        np.save(f'{DATA_DIR}/oof/{name}_test.npy', test_pred)

    # 6. Create Ensemble
    print("\n" + "-"*40)
    print("Phase 6: Creating Ensemble")
    print("-"*40)

    # Method 1: Stacking
    stacked_oof, stacked_test, stacked_rmse, _ = create_ensemble_predictions(
        oof_dict, test_dict, y_train.values, method='stack'
    )

    # Method 2: Optimized Blending
    blended_oof, blended_test, blended_rmse, blend_weights = create_ensemble_predictions(
        oof_dict, test_dict, y_train.values, method='blend'
    )

    # Method 3: Simple Average
    avg_oof, avg_test, avg_rmse, _ = create_ensemble_predictions(
        oof_dict, test_dict, y_train.values, method='average'
    )

    # 7. Select Best Ensemble
    print("\n" + "-"*40)
    print("Phase 7: Ensemble Comparison")
    print("-"*40)
    print(f"XGBoost CV RMSE:    {rmse_xgb:.5f}")
    print(f"LightGBM CV RMSE:   {rmse_lgb:.5f}")
    print(f"CatBoost CV RMSE:   {rmse_cat:.5f}")
    print(f"Stacked CV RMSE:    {stacked_rmse:.5f}")
    print(f"Blended CV RMSE:    {blended_rmse:.5f}")
    print(f"Average CV RMSE:    {avg_rmse:.5f}")

    # Select best
    methods = {
        'stacked': (stacked_test, stacked_rmse),
        'blended': (blended_test, blended_rmse),
        'average': (avg_test, avg_rmse)
    }
    best_method = min(methods.keys(), key=lambda k: methods[k][1])
    best_predictions, best_rmse = methods[best_method]

    print(f"\nBest method: {best_method} (CV RMSE: {best_rmse:.5f})")

    # 8. Post-processing
    print("\n" + "-"*40)
    print("Phase 8: Post-processing")
    print("-"*40)
    final_predictions = postprocess_predictions(best_predictions)
    validate_predictions(final_predictions, y_train.values)

    # 9. Create Submissions
    print("\n" + "-"*40)
    print("Phase 9: Creating Submissions")
    print("-"*40)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M')

    # Primary submission (best ensemble)
    create_submission(
        test_ids, final_predictions,
        f'submission_{best_method}_{timestamp}.csv'
    )

    # Backup submission (second best or different method)
    backup_method = 'stacked' if best_method != 'stacked' else 'blended'
    backup_predictions = postprocess_predictions(methods[backup_method][0])
    create_submission(
        test_ids, backup_predictions,
        f'submission_{backup_method}_{timestamp}.csv'
    )

    # Also save individual model predictions
    for name, test_pred in test_dict.items():
        clipped_pred = postprocess_predictions(test_pred)
        create_submission(test_ids, clipped_pred, f'submission_{name}_{timestamp}.csv')

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nBest CV RMSE: {best_rmse:.5f}")
    print(f"Submissions saved to: {DATA_DIR}/submissions/")

    return best_rmse, best_predictions


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate Kaggle submission')
    parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning')
    parser.add_argument('--trials', type=int, default=20, help='Number of Optuna trials')
    args = parser.parse_args()

    run_pipeline(tune=args.tune, n_tune_trials=args.trials)
