"""
LightGBM model configuration for Student Test Scores prediction.
"""

import lightgbm as lgb
from typing import Dict, Any, Optional


LGB_DEFAULT_PARAMS = {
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
    'random_state': 42,
    'n_jobs': -1,
    'verbose': -1
}


def get_lightgbm_model(
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42
) -> lgb.LGBMRegressor:
    """
    Create LightGBM regressor with specified or default parameters.

    Args:
        params: Custom parameters (merged with defaults)
        random_state: Random state for reproducibility

    Returns:
        Configured LGBMRegressor instance
    """
    model_params = LGB_DEFAULT_PARAMS.copy()

    if params:
        model_params.update(params)

    model_params['random_state'] = random_state

    return lgb.LGBMRegressor(**model_params)


def get_lightgbm_params_for_tuning() -> Dict[str, Any]:
    """Return parameter space for Optuna tuning."""
    return {
        'max_depth': ('int', 3, 12),
        'learning_rate': ('float_log', 0.01, 0.3),
        'num_leaves': ('int', 15, 127),
        'feature_fraction': ('float', 0.5, 1.0),
        'bagging_fraction': ('float', 0.5, 1.0),
        'lambda_l1': ('float_log', 1e-8, 10.0),
        'lambda_l2': ('float_log', 1e-8, 10.0),
        'min_child_samples': ('int', 5, 100),
    }


def get_lgb_callbacks(early_stopping_rounds: int = 100):
    """Return LightGBM callbacks for training."""
    return [
        lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
        lgb.log_evaluation(period=0)  # Suppress logging
    ]


if __name__ == '__main__':
    # Test model creation
    model = get_lightgbm_model()
    print(f"LightGBM model created: {model}")
    print(f"Parameters: {model.get_params()}")
