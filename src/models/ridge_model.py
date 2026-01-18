"""
Ridge Regression model configuration for Student Test Scores prediction.
Used as both baseline and stacking meta-learner.
"""

from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from typing import Optional, List


def get_ridge_model(alpha: float = 1.0) -> Pipeline:
    """
    Create Ridge regression model with StandardScaler.

    Note: Ridge requires standardized features for proper regularization.

    Args:
        alpha: Regularization strength

    Returns:
        Pipeline with StandardScaler and Ridge regressor
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=alpha, random_state=42))
    ])


def get_ridge_cv_model(alphas: Optional[List[float]] = None) -> Pipeline:
    """
    Create RidgeCV model with StandardScaler for automatic alpha selection.

    Args:
        alphas: List of alpha values to try (default: [0.1, 1.0, 10.0, 100.0])

    Returns:
        Pipeline with StandardScaler and RidgeCV regressor
    """
    if alphas is None:
        alphas = [0.01, 0.1, 1.0, 10.0, 100.0]

    return Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', RidgeCV(alphas=alphas))
    ])


def get_stacking_meta_model(alpha: float = 1.0) -> Pipeline:
    """
    Create Ridge model for use as stacking meta-learner.

    The meta-learner receives OOF predictions as features,
    which should be standardized for proper regularization.

    Args:
        alpha: Regularization strength (tune based on diversity of base models)

    Returns:
        Pipeline for stacking
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=alpha, random_state=42))
    ])


if __name__ == '__main__':
    # Test model creation
    model = get_ridge_model()
    print(f"Ridge model created: {model}")

    model_cv = get_ridge_cv_model()
    print(f"RidgeCV model created: {model_cv}")
