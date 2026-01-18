"""
Base models for the Student Test Scores prediction pipeline.
"""

from .xgboost_model import get_xgboost_model, XGB_DEFAULT_PARAMS
from .lightgbm_model import get_lightgbm_model, LGB_DEFAULT_PARAMS
from .catboost_model import get_catboost_model, CAT_DEFAULT_PARAMS
from .ridge_model import get_ridge_model

__all__ = [
    'get_xgboost_model', 'XGB_DEFAULT_PARAMS',
    'get_lightgbm_model', 'LGB_DEFAULT_PARAMS',
    'get_catboost_model', 'CAT_DEFAULT_PARAMS',
    'get_ridge_model'
]
