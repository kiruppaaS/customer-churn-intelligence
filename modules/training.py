import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from xgboost import XGBClassifier
from modules.preprocessing import build_preprocessor

def train_models(df: pd.DataFrame, target_col: str, models_dir="models"):
    data = df.copy()
    y = data[target_col].astype(int)
    X = data.drop(columns=[target_col])

    # Identifiers should not teach the model customer identity.
    id_like = [c for c in X.columns if c.lower() in
               {"customerid", "customer_id", "id", "rowid"}]
    X = X.drop(columns=id_like, errors="ignore")
    if X.empty:
        raise ValueError("No feature columns remain after excluding ID columns.")
    if y.nunique() != 2:
        raise ValueError("Target must contain both classes: 0 (non-churn) and 1 (churn).")

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    preprocessor = build_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        objective="binary:logistic", eval_metric="logloss",
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train_t, y_train)
    xgb.fit(X_train_t, y_train)

    rf_prob = rf.predict_proba(X_test_t)[:, 1]
    xgb_prob = xgb.predict_proba(X_test_t)[:, 1]
    ensemble_prob = (rf_prob + xgb_prob) / 2
    pred = (ensemble_prob >= 0.5).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, ensemble_prob) if y_test.nunique() == 2 else float("nan"),
        "Confusion matrix": confusion_matrix(y_test, pred).tolist(),
        "Classification report": classification_report(y_test, pred, zero_division=0)
    }

    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(rf, os.path.join(models_dir, "random_forest.pkl"))
    joblib.dump(xgb, os.path.join(models_dir, "xgboost.pkl"))
    joblib.dump({
        "preprocessor": preprocessor,
        "feature_columns": X.columns.tolist(),
        "id_columns": id_like,
        "target_col": target_col
    }, os.path.join(models_dir, "preprocessing.pkl"))

    return metrics, X, y, X_test, y_test, rf, xgb, preprocessor
