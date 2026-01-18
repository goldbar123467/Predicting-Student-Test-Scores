"""
XGBoost model configuration for Student Test Scores prediction.
"""

import xgboost as xgb
from typing import Dict, Any, Optional


XGB_DEFAULT_PARAMS = {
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
    'random_state': 42,
    'n_jobs': -1,
    'verbosity': 0
}


def get_xgboost_model(
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42
) -> xgb.XGBRegressor:
    """
    Create XGBoost regressor with specified or default parameters.

    Args:
        params: Custom parameters (merged with defaults)
        random_state: Random state for reproducibility

    Returns:
        Configured XGBRegressor instance
    """
    model_params = XGB_DEFAULT_PARAMS.copy()

    if params:
        model_params.update(params)

    model_params['random_state'] = random_state

    return xgb.XGBRegressor(**model_params)


def get_xgboost_params_for_tuning() -> Dict[str, Any]:
    """Return parameter space for Optuna tuning."""
    return {
        'max_depth': ('int', 3, 10),
        'learning_rate': ('float_log', 0.01, 0.3),
        'subsample': ('float', 0.6, 1.0),
        'colsample_bytree': ('float', 0.5, 1.0),
        'reg_alpha': ('float_log', 1e-8, 10.0),
        'reg_lambda': ('float_log', 1e-8, 10.0),
        'min_child_weight': ('int', 1, 10),
    }


if __name__ == '__main__':
    # Test model creation
    model = get_xgboost_model()
    print(f"XGBoost model created: {model}")
    print(f"Parameters: {model.get_params()}")
