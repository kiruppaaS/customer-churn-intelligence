import numpy as np
import pandas as pd

def explain_customer(row: pd.DataFrame, preprocessor, rf_model, max_features=10):
    """
    Returns transformed feature importance as a global/approximate explanation.
    SHAP is attempted first. If unavailable or unsupported, RF importance is used.
    For a rigorous per-customer SHAP explanation, use shap.TreeExplainer on the
    fitted tree model and verify class-1 output for your SHAP version.
    """
    transformed = preprocessor.transform(row)
    try:
        import shap
        explainer = shap.TreeExplainer(rf_model)
        values = explainer.shap_values(transformed)
        if isinstance(values, list):
            vals = np.asarray(values[-1])[0]
        else:
            vals = np.asarray(values)
            if vals.ndim == 3:
                vals = vals[0, :, 1]
            elif vals.ndim == 2:
                vals = vals[0]
        names = preprocessor.get_feature_names_out()
        out = pd.DataFrame({"Feature": names, "Contribution": vals})
        out["Absolute_Contribution"] = out["Contribution"].abs()
        return out.sort_values("Absolute_Contribution", ascending=False).head(max_features), "SHAP"
    except Exception:
        names = preprocessor.get_feature_names_out()
        importance = getattr(rf_model, "feature_importances_", None)
        if importance is None:
            return pd.DataFrame(columns=["Feature", "Contribution", "Absolute_Contribution"]), "Unavailable"
        out = pd.DataFrame({"Feature": names, "Contribution": importance})
        out["Absolute_Contribution"] = out["Contribution"].abs()
        return out.sort_values("Absolute_Contribution", ascending=False).head(max_features), "Random Forest feature importance (fallback)"
