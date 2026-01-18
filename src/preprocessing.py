"""
Feature Engineering for Kaggle Playground Series S6E1: Student Test Scores
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from typing import Tuple, List, Optional


def load_data(data_dir: str = '.') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and sample submission data."""
    train = pd.read_csv(f'{data_dir}/train.csv')
    test = pd.read_csv(f'{data_dir}/test.csv')
    sample_sub = pd.read_csv(f'{data_dir}/sample_submission.csv')
    return train, test, sample_sub


def encode_ordinal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode ordinal features with clear monotonic ordering."""
    df = df.copy()

    # Sleep quality: poor=0, average=1, good=2
    sleep_quality_map = {'poor': 0, 'average': 1, 'good': 2}
    df['sleep_quality_encoded'] = df['sleep_quality'].map(sleep_quality_map)

    # Facility rating: low=0, medium=1, high=2
    facility_rating_map = {'low': 0, 'medium': 1, 'high': 2}
    df['facility_rating_encoded'] = df['facility_rating'].map(facility_rating_map)

    return df


def create_binned_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create binned versions of continuous features."""
    df = df.copy()

    # Study hours bins: [0,2), [2,4), [4,6), [6,8]
    df['study_hours_bin'] = pd.cut(
        df['study_hours'],
        bins=[-np.inf, 2, 4, 6, np.inf],
        labels=[0, 1, 2, 3]
    ).astype(int)

    # Class attendance bins: [0,50), [50,70), [70,90), [90,100]
    df['attendance_bin'] = pd.cut(
        df['class_attendance'],
        bins=[-np.inf, 50, 70, 90, np.inf],
        labels=[0, 1, 2, 3]
    ).astype(int)

    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features between predictors."""
    df = df.copy()

    # Study hours * attendance interaction (two dominant predictors)
    df['study_x_attendance'] = df['study_hours'] * df['class_attendance']

    # Sleep quality * hours interaction
    df['sleep_quality_hours'] = df['sleep_hours'] * df['sleep_quality_encoded']

    # Study effort composite: study_hours * attendance normalized
    df['study_effort'] = (df['study_hours'] / 8) * (df['class_attendance'] / 100)

    return df


def create_composite_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary composite flags for high-impact combinations."""
    df = df.copy()

    # High effort student: high study hours, high attendance, good sleep
    df['high_effort'] = (
        (df['study_hours'] > 5) &
        (df['class_attendance'] > 80) &
        (df['sleep_quality'] == 'good')
    ).astype(int)

    # Optimal sleep: 7-9 hours
    df['optimal_sleep'] = (
        (df['sleep_hours'] >= 7) &
        (df['sleep_hours'] <= 9)
    ).astype(int)

    # Good learning environment: good sleep quality + high facility rating
    df['good_environment'] = (
        (df['sleep_quality'] == 'good') &
        (df['facility_rating'] == 'high')
    ).astype(int)

    return df


def target_encode_oof(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    column: str,
    target: str,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    smoothing: float = 10.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Out-of-fold target encoding to prevent leakage.

    Uses smoothing: encoded = (n * mean_target + global_mean * smoothing) / (n + smoothing)
    """
    train_encoded = np.zeros(len(train_df))
    global_mean = train_df[target].mean()

    # OOF encoding for train
    for train_idx, val_idx in folds:
        fold_train = train_df.iloc[train_idx]

        # Calculate category statistics from training fold only
        category_stats = fold_train.groupby(column)[target].agg(['mean', 'count'])

        # Apply smoothing
        smoothed_means = (
            category_stats['count'] * category_stats['mean'] + smoothing * global_mean
        ) / (category_stats['count'] + smoothing)

        # Map to validation fold
        train_encoded[val_idx] = train_df.iloc[val_idx][column].map(smoothed_means).fillna(global_mean)

    # Full data encoding for test
    category_stats = train_df.groupby(column)[target].agg(['mean', 'count'])
    smoothed_means = (
        category_stats['count'] * category_stats['mean'] + smoothing * global_mean
    ) / (category_stats['count'] + smoothing)
    test_encoded = test_df[column].map(smoothed_means).fillna(global_mean)

    return train_encoded, test_encoded.values


def preprocess_data(
    train: pd.DataFrame,
    test: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    target_col: str = 'exam_score'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Full preprocessing pipeline.

    Returns:
        X_train: Processed training features
        X_test: Processed test features
        y_train: Target variable
    """
    # Preserve IDs
    train_ids = train['id'].values
    test_ids = test['id'].values
    y_train = train[target_col].copy()

    # Combine for consistent encoding
    train_processed = train.copy()
    test_processed = test.copy()

    # 1. Ordinal encoding
    train_processed = encode_ordinal_features(train_processed)
    test_processed = encode_ordinal_features(test_processed)

    # 2. Binned features
    train_processed = create_binned_features(train_processed)
    test_processed = create_binned_features(test_processed)

    # 3. Interaction features
    train_processed = create_interaction_features(train_processed)
    test_processed = create_interaction_features(test_processed)

    # 4. Composite flags
    train_processed = create_composite_flags(train_processed)
    test_processed = create_composite_flags(test_processed)

    # 5. Target encoding for categorical features (OOF)
    train_study_method, test_study_method = target_encode_oof(
        train_processed, test_processed, 'study_method', target_col, folds
    )
    train_processed['study_method_encoded'] = train_study_method
    test_processed['study_method_encoded'] = test_study_method

    train_course, test_course = target_encode_oof(
        train_processed, test_processed, 'course', target_col, folds
    )
    train_processed['course_encoded'] = train_course
    test_processed['course_encoded'] = test_course

    # 6. Select final features
    feature_cols = [
        # Original numerical
        'study_hours', 'class_attendance', 'sleep_hours', 'age',
        # Ordinal encoded
        'sleep_quality_encoded', 'facility_rating_encoded',
        # Binned features
        'study_hours_bin', 'attendance_bin',
        # Interactions
        'study_x_attendance', 'sleep_quality_hours', 'study_effort',
        # Composite flags
        'high_effort', 'optimal_sleep', 'good_environment',
        # Target encoded
        'study_method_encoded', 'course_encoded'
    ]

    X_train = train_processed[feature_cols].copy()
    X_test = test_processed[feature_cols].copy()

    # Store IDs for later
    X_train['id'] = train_ids
    X_test['id'] = test_ids

    return X_train, X_test, y_train


def get_feature_columns() -> List[str]:
    """Return list of feature column names (excluding id)."""
    return [
        'study_hours', 'class_attendance', 'sleep_hours', 'age',
        'sleep_quality_encoded', 'facility_rating_encoded',
        'study_hours_bin', 'attendance_bin',
        'study_x_attendance', 'sleep_quality_hours', 'study_effort',
        'high_effort', 'optimal_sleep', 'good_environment',
        'study_method_encoded', 'course_encoded'
    ]


def get_categorical_features_for_catboost() -> List[str]:
    """Return list of categorical feature names for CatBoost."""
    return ['study_hours_bin', 'attendance_bin', 'high_effort', 'optimal_sleep', 'good_environment']


if __name__ == '__main__':
    # Test the preprocessing pipeline
    from cv_setup import create_folds

    train, test, _ = load_data()
    folds = create_folds(train, 'exam_score')

    X_train, X_test, y_train = preprocess_data(train, test, folds)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"\nFeatures: {get_feature_columns()}")
    print(f"\nSample of X_train:\n{X_train.head()}")
