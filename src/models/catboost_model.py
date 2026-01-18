"""
CatBoost model configuration for Student Test Scores prediction.
"""

from catboost import CatBoostRegressor
from typing import Dict, Any, Optional, List


CAT_DEFAULT_PARAMS = {
    'loss_function': 'RMSE',
    'iterations': 5000,
    'depth': 6,
    'learning_rate': 0.05,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'early_stopping_rounds': 100,
    'verbose': False,
    'thread_count': -1
}


def get_catboost_model(
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    cat_features: Optional[List[str]] = None
) -> CatBoostRegressor:
    """
    Create CatBoost regressor with specified or default parameters.

    Args:
        params: Custom parameters (merged with defaults)
        random_state: Random state for reproducibility
        cat_features: List of categorical feature names

    Returns:
        Configured CatBoostRegressor instance
    """
    model_params = CAT_DEFAULT_PARAMS.copy()

    if params:
        model_params.update(params)

    model_params['random_seed'] = random_state

    if cat_features:
        model_params['cat_features'] = cat_features

    return CatBoostRegressor(**model_params)


def get_catboost_params_for_tuning() -> Dict[str, Any]:
    """Return parameter space for Optuna tuning."""
    return {
        'depth': ('int', 4, 10),
        'learning_rate': ('float_log', 0.01, 0.3),
        'l2_leaf_reg': ('float_log', 1.0, 10.0),
        'bagging_temperature': ('float', 0.0, 1.0),
        'random_strength': ('float', 0.0, 1.0),
        'border_count': ('int', 32, 255),
    }


if __name__ == '__main__':
    # Test model creation
    model = get_catboost_model()
    print(f"CatBoost model created: {model}")
