import io
import pandas as pd

def dataframe_to_csv_bytes(df: pd.DataFrame):
    return df.to_csv(index=False).encode("utf-8")

def customer_summary_text(customer_id, probability, risk, recommendations):
    lines = [
        f"Customer: {customer_id}",
        f"Churn probability: {probability:.1%}",
        f"Risk level: {risk}",
        "",
        "Recommended actions:"
    ]
    lines.extend([f"- {r}" for r in recommendations])
    return "\n".join(lines)
