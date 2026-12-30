import numpy as np
import pandas as pd

def predict_probabilities(X: pd.DataFrame, rf, xgb, preprocessor):
    Xt = preprocessor.transform(X)
    rf_prob = rf.predict_proba(Xt)[:, 1]
    xgb_prob = xgb.predict_proba(Xt)[:, 1]
    ensemble_prob = (rf_prob + xgb_prob) / 2
    return rf_prob, xgb_prob, ensemble_prob

def predict_new_customer(form_values, artifacts, rf, xgb):
    feature_cols = artifacts["feature_columns"]
    row = pd.DataFrame([{c: form_values.get(c, None) for c in feature_cols}])
    return predict_probabilities(row, rf, xgb, artifacts["preprocessor"])[2][0], row
