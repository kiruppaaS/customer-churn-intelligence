import pandas as pd

def get_churn_summary(df: pd.DataFrame, target_col: str):
    y = df[target_col]
    counts = y.value_counts(dropna=False)
    return {
        "total": int(len(df)),
        "churn": int((y == 1).sum()),
        "non_churn": int((y == 0).sum()),
        "missing_target": int(y.isna().sum()),
        "churn_pct": float((y == 1).mean() * 100) if len(y) else 0.0,
        "counts": counts
    }

def normalize_target(series: pd.Series) -> pd.Series:
    """Convert common churn labels to 0/1. 1 means churn, 0 means retained."""
    mapping = {
        "1": 1, "yes": 1, "true": 1, "churn": 1, "churned": 1, "exited": 1,
        "0": 0, "no": 0, "false": 0, "no churn": 0, "not churn": 0,
        "retained": 0, "active": 0, "stay": 0
    }
    def convert(v):
        if pd.isna(v):
            return pd.NA
        s = str(v).strip().lower()
        if s in mapping:
            return mapping[s]
        try:
            n = float(s)
            if n in (0.0, 1.0):
                return int(n)
        except ValueError:
            pass
        return pd.NA
    return series.map(convert).astype("Int64")
