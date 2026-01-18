# Build Plan: Kaggle Playground Series S6E1 - Predicting Student Test Scores

## Competition Overview
- **Goal**: Predict `exam_score` (continuous, 19.6-100)
- **Metric**: RMSE (Root Mean Squared Error)
- **Data**: 630K train, 270K test records (synthetically generated)
- **Deadline**: January 31, 2026

---

## Phase 1: Data Preprocessing & Feature Engineering

### 1.1 Load and Validate Data
```python
# Files
train.csv  # 630,000 records, 13 columns
test.csv   # 270,000 records, 12 columns (no exam_score)
sample_submission.csv  # id, exam_score format
```

### 1.2 Feature Encoding Strategy

| Feature | Type | Encoding | Rationale |
|---------|------|----------|-----------|
| age | numerical | as-is | Low correlation (0.01), keep simple |
| study_hours | numerical | as-is + bins | **Dominant predictor (r=0.76)** |
| class_attendance | numerical | as-is + bins | Strong predictor (r=0.36) |
| sleep_hours | numerical | as-is | Moderate predictor (r=0.17) |
| sleep_quality | ordinal | 0,1,2 | Clear monotonic (poor→average→good) |
| facility_rating | ordinal | 0,1,2 | Clear monotonic (low→medium→high) |
| study_method | nominal | target encode | High impact (11.6 pt spread) |
| course | nominal | target encode or DROP | Minimal impact (1.3 pt spread) |
| exam_difficulty | nominal | one-hot or DROP | Minimal impact |
| gender | nominal | DROP | Minimal impact (0.6 pt spread) |
| internet_access | binary | DROP | No impact |

### 1.3 Engineered Features

```python
# Binned features
study_hours_bin = pd.cut(study_hours, bins=[0,2,4,6,8], labels=[0,1,2,3])
attendance_bin = pd.cut(class_attendance, bins=[0,50,70,90,100], labels=[0,1,2,3])

# Composite flags
high_effort = (study_hours > 5) & (class_attendance > 80) & (sleep_quality == 'good')
optimal_sleep = (sleep_hours >= 7) & (sleep_hours <= 9)

# Interaction features
study_x_attendance = study_hours * class_attendance
sleep_quality_hours = sleep_hours * sleep_quality_encoded

# Groupby aggregations
mean_score_by_method = train.groupby('study_method')['exam_score'].transform('mean')
mean_score_by_course = train.groupby('course')['exam_score'].transform('mean')
```

---

## Phase 2: Cross-Validation Setup

### 2.1 CV Strategy
- **Method**: 5-Fold KFold with shuffle
- **Random State**: 42 (fixed across all experiments)
- **Critical**: ALL models use IDENTICAL folds

```python
from sklearn.model_selection import KFold

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kfold.split(X_train, y_train))
# Store folds for reuse across all experiments
```

### 2.2 Evaluation
- Primary metric: RMSE
- Track: CV mean, CV std, train-val gap (overfitting indicator)

---

## Phase 3: Base Models

### 3.1 Baseline: Linear Regression
- Expected R² ~ 0.78, RMSE ~ 8.9
- Purpose: Sanity check, understand linear component

### 3.2 XGBoost
```python
xgb_params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 6,  # tune: 3-10
    'learning_rate': 0.05,  # tune: 0.01-0.3
    'subsample': 0.8,  # tune: 0.6-1.0
    'colsample_bytree': 0.8,  # tune: 0.5-1.0
    'reg_alpha': 0.1,  # tune: 0-10 (log scale)
    'reg_lambda': 1.0,  # tune: 0-10 (log scale)
    'n_estimators': 10000,
    'early_stopping_rounds': 100,
    'random_state': 42
}
```

### 3.3 LightGBM
```python
lgb_params = {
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
    'n_estimators': 10000,
    'early_stopping_rounds': 100,
    'random_state': 42,
    'verbose': -1
}
```

### 3.4 CatBoost
```python
cat_params = {
    'loss_function': 'RMSE',
    'iterations': 10000,
    'depth': 6,
    'learning_rate': 0.05,
    'l2_leaf_reg': 3,
    'random_seed': 42,
    'early_stopping_rounds': 100,
    'cat_features': ['study_method', 'course', 'sleep_quality', 'facility_rating']
}
```

### 3.5 Ridge Regression
```python
from sklearn.linear_model import RidgeCV
ridge = RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5)
# Requires: StandardScaler, one-hot encoding
```

### 3.6 (Optional) TabNet
```python
from pytorch_tabular import TabularModel
# Add for diversity in ensemble
```

---

## Phase 4: Hyperparameter Tuning

### 4.1 Optuna Configuration
```python
import optuna

def objective(trial):
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }
    # Train with CV, return mean RMSE
    return cv_rmse

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50)
```

### 4.2 Tuning Priority
1. XGBoost: 50 trials
2. LightGBM: 50 trials
3. CatBoost: 30 trials (good defaults)

---

## Phase 5: Ensemble Strategy

### 5.1 Generate OOF Predictions
```python
# For each model, generate out-of-fold predictions
oof_xgb = np.zeros(len(train))
oof_lgb = np.zeros(len(train))
oof_cat = np.zeros(len(train))
oof_ridge = np.zeros(len(train))

for fold_idx, (train_idx, val_idx) in enumerate(folds):
    # Train each model
    # Store validation predictions in oof arrays
```

### 5.2 Stacking Architecture
```
Level 1: XGBoost, LightGBM, CatBoost, Ridge (4 base models)
         + Multiple seeds for diversity (4 models × 3 seeds = 12)

Level 2: Ridge regression on OOF predictions
         Input: 12 OOF prediction columns
         Output: Stacked prediction

Level 3: (Optional) Weighted average of Level 2 outputs
```

### 5.3 Weight Optimization
```python
from scipy.optimize import minimize

def rmse_objective(weights, oof_preds, y_true):
    weighted_pred = np.average(oof_preds, axis=1, weights=weights)
    return np.sqrt(np.mean((y_true - weighted_pred) ** 2))

# Hill-climbing or scipy.optimize
result = minimize(rmse_objective, x0=initial_weights, args=(oof_matrix, y_train))
optimal_weights = result.x / result.x.sum()  # normalize
```

---

## Phase 6: Post-Processing

### 6.1 Prediction Clipping
```python
# Clip to observed range
predictions = np.clip(predictions, 19.6, 100.0)
```

### 6.2 Distribution Validation
```python
# Compare prediction distribution to train target
print(f"Train mean: {y_train.mean():.2f}, Pred mean: {predictions.mean():.2f}")
print(f"Train std: {y_train.std():.2f}, Pred std: {predictions.std():.2f}")
```

---

## Phase 7: Submission

### 7.1 Generate Test Predictions
```python
# Use full training set for final models
# Apply same preprocessing pipeline
# Generate weighted ensemble prediction
# Apply post-processing
```

### 7.2 Create Submission File
```python
submission = pd.DataFrame({
    'id': test['id'],
    'exam_score': final_predictions
})
submission.to_csv('submission.csv', index=False)
```

### 7.3 Submission Strategy
- **Submission 1**: Best CV model/ensemble (safe choice)
- **Submission 2**: Slightly different ensemble (diversity)

---

## Expected Performance

| Model | Expected CV RMSE |
|-------|------------------|
| Linear Baseline | ~8.9 |
| XGBoost (tuned) | ~7.5-8.0 |
| LightGBM (tuned) | ~7.5-8.0 |
| CatBoost (tuned) | ~7.5-8.0 |
| Stacked Ensemble | ~7.2-7.5 |

---

## File Structure

```
Predicting-Student-Test-Scores/
├── train.csv
├── test.csv
├── sample_submission.csv
├── build.md                    # This file
├── src/
│   ├── preprocessing.py        # Feature engineering
│   ├── cv_setup.py            # Cross-validation utilities
│   ├── models/
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   ├── catboost_model.py
│   │   └── ridge_model.py
│   ├── tuning.py              # Optuna hyperparameter search
│   ├── ensemble.py            # Stacking and blending
│   └── submission.py          # Generate final predictions
├── notebooks/
│   └── eda.ipynb              # Exploratory analysis
├── models/                     # Saved model artifacts
├── oof/                        # Out-of-fold predictions
└── submissions/                # Submission files
```

---

## Execution Order

1. `preprocessing.py` - Create features, encode categoricals
2. `cv_setup.py` - Establish 5-fold splits
3. Train baseline (Ridge) - Verify pipeline works
4. `tuning.py` - Optuna for XGBoost, LightGBM
5. Train all base models with optimal params
6. `ensemble.py` - Generate OOF, stack, optimize weights
7. `submission.py` - Generate test predictions
8. Submit and track CV-LB correlation

---

## Key Research Insights Applied

1. **study_hours is dominant** (r=0.76) - Focus feature engineering here
2. **Synthetic data artifacts** - Simple models may work well
3. **No distribution drift** - CV will correlate with test
4. **Trust CV, not LB** - Select submissions based on CV
5. **Ensemble diversity matters** - Use multiple seeds, algorithms
6. **30 RAG memories stored** for future reference

---

## Notes

- Linear regression achieves R²=0.78, suggesting strong linear component
- Target encoding requires OOF implementation to avoid leakage
- CatBoost handles categoricals natively - no encoding needed
- Early stopping with 100 rounds is sufficient
- Post-processing (clipping) provides small but consistent gains
