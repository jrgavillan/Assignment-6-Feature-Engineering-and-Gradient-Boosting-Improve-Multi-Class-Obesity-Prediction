# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 11:18:58 2025

@author: jrgav
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 11:03:00 2025

@author: jrgav
"""

import pandas as pd
import numpy as np
import sklearn
print(sklearn.__version__)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier

# 1. LOAD DATA

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# assume target column is 'NObeyesdad' and there is an id column
target_col = 'NObeyesdad'      # change if different
id_col = 'id'                  # change or drop if not present

# 2. BASIC CLEANING / PREPROCESSING


# Separate features & target
y = train[target_col]
X = train.drop(columns=[target_col])

# Optional: drop id from features if present
if id_col in X.columns:
    X = X.drop(columns=[id_col])
    test_features = test.drop(columns=[id_col])
else:
    test_features = test.copy()

# Handle categorical variables: one-hot encode
X = pd.get_dummies(X, drop_first=True)
test_features = pd.get_dummies(test_features, drop_first=True)

# Align columns between train and test (important!)
X, test_features = X.align(test_features, join='left', axis=1, fill_value=0)

# Train/validation split for local model comparison
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. FEATURE ENGINEERING + GB TUNING

if 'FCVC' in X_train.columns and 'FAF' in X_train.columns:
    X_train['food_vs_activity'] = X_train['FCVC'] / (X_train['FAF'] + 1e-3)
    X_valid['food_vs_activity'] = X_valid['FCVC'] / (X_valid['FAF'] + 1e-3)
    X['food_vs_activity']       = X['FCVC'] / (X['FAF'] + 1e-3)
    test_features['food_vs_activity'] = (
        test_features['FCVC'] / (test_features['FAF'] + 1e-3)
    )

def evaluate_model(model, X_train, y_train, X_valid, y_valid, name="Model"):
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    print(f"\n==== {name} ====")
    print("Accuracy:", (preds == y_valid).mean())
    print("Classification report:\n", classification_report(y_valid, preds))
    print("Confusion matrix:\n", confusion_matrix(y_valid, preds))
    return model

def cv_score(model, X, y, name="model"):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv, n_jobs=-1)
    print(f"{name} CV Accuracy: {scores.mean():.3f} ({scores.std():.3f})")
    return scores

# 5. MODELS

# Decision Tree 
dt_model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=None,
    random_state=42
)
dt_model = evaluate_model(dt_model, X_train, y_train, X_valid, y_valid, "Decision Tree")

dt_model = evaluate_model(dt_model, X_train, y_train, X_valid, y_valid, "Decision Tree")

# Regularized Regression (Multinomial Logistic Regression with L2)
log_reg = LogisticRegression(
    multi_class='multinomial',
    penalty='l2',
    C=1.0,
    solver='lbfgs',
    max_iter=2000
)
log_reg = evaluate_model(log_reg, X_train, y_train, X_valid, y_valid, "Logistic Regression (L2)")
cv_score(log_reg, X, y, "Logistic Regression (L2)")

# 4. BAGGING
bag_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=42),
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

# Bagging (Trees)
bag_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=42),
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)
bag_model = evaluate_model(bag_model, X_train, y_train, X_valid, y_valid, "Bagging (Trees)")

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
rf_model = evaluate_model(rf_model, X_train, y_train, X_valid, y_valid, "Random Forest")

# Gradient Boosting with Hyperparameter Tuning 
gb_param_grid = {
    'n_estimators': [150, 200, 300],
    'learning_rate': [0.05, 0.1],
    'max_depth': [2, 3],
    'min_samples_leaf': [1, 5, 10]
}

gb_base = GradientBoostingClassifier(random_state=42)

gb_grid = GridSearchCV(
    gb_base,
    gb_param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1
)

print("\nRunning Gradient Boosting grid search...")
gb_grid.fit(X_train, y_train)

print("Best GB Parameters:", gb_grid.best_params_)
print("Best GB CV Accuracy:", gb_grid.best_score_)

gb_model = gb_grid.best_estimator_
gb_model = evaluate_model(gb_model, X_train, y_train, X_valid, y_valid, "Gradient Boosting (Tuned)")

# 6. CROSS-VALIDATION ON FULL DATA


cv_score(dt_model,  X, y, "Decision Tree")
cv_score(bag_model, X, y, "Bagging")
cv_score(rf_model,  X, y, "Random Forest")
cv_score(gb_model,  X, y, "Gradient Boosting")

# 7. TRAIN ON FULL DATA & CREATE SUBMISSIONS


# Best model for main submission
best_model = gb_model
best_model.fit(X, y)
test_preds = best_model.predict(test_features)

# Main submission file
submission = pd.DataFrame({
    id_col: test[id_col],
    target_col: test_preds
})
submission.to_csv("submission_obesity_risk.csv", index=False)
print("Saved submission_obesity_risk.csv")

# Train all models on full data
dt_model.fit(X, y)
bag_model.fit(X, y)
rf_model.fit(X, y)
gb_model.fit(X, y)

# Predictions for each model
dt_preds  = dt_model.predict(test_features)
bag_preds = bag_model.predict(test_features)
rf_preds  = rf_model.predict(test_features)
gb_preds  = gb_model.predict(test_features)

# Save per-model submissions
submission_dt = pd.DataFrame({id_col: test[id_col], target_col: dt_preds})
submission_dt.to_csv("submission_decision_tree.csv", index=False)

submission_bag = pd.DataFrame({id_col: test[id_col], target_col: bag_preds})
submission_bag.to_csv("submission_bagging.csv", index=False)

submission_rf = pd.DataFrame({id_col: test[id_col], target_col: rf_preds})
submission_rf.to_csv("submission_random_forest.csv", index=False)

submission_gb = pd.DataFrame({id_col: test[id_col], target_col: gb_preds})
submission_gb.to_csv("submission_gradient_boosting.csv", index=False)

print("Saved all four submission files.")
