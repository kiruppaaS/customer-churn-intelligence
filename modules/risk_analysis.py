import pandas as pd

def risk_category(probability: float, high=0.80, medium=0.40):
    if probability >= high:
        return "High"
    if probability >= medium:
        return "Medium"
    return "Low"

def add_risk_labels(df: pd.DataFrame, probabilities, high=0.80, medium=0.40):
    result = df.copy()
    result["Churn_Probability"] = probabilities
    result["Risk_Level"] = [risk_category(p, high, medium) for p in probabilities]
    result["Predicted_Churn"] = (result["Churn_Probability"] >= 0.5).astype(int)
    return result
