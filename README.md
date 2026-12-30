# ChurnIQ — Customer Churn Intelligence

A Streamlit academic decision-support prototype for customer churn analysis. It preserves the supplied Random Forest + XGBoost equal-probability ensemble and adds a bright dashboard, customer 360 workflow, bulk scoring, retention prioritisation, explainability view, PDF reporting and evaluation workspace.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# If activation is blocked, use .venv\Scripts\python.exe -m pip install -r requirements.txt
python -m pip install -r requirements.txt
streamlit run app.py
```

## Use
1. Upload a historical labelled CSV/XLSX dataset.
2. Select the churn target column (1 = churn, 0 = retained; common text labels are supported).
3. Click **Train / Refresh ML Models**.
4. Explore Overview, Customer 360°, Bulk Prediction, Retention Center, Explainable AI and Model Evaluation.

## Notes
- Existing model architecture is retained: Random Forest and XGBoost probabilities are averaged equally.
- Model artifacts are created locally during training and are ignored by Git. On Streamlit Cloud, train after deployment or provide a suitable model-artifact persistence strategy.
- The SHAP helper may use a Random Forest feature-importance fallback; the UI labels the method rather than claiming a SHAP explanation when unavailable.
- PDF reports are generated with ReportLab.
- The application is an academic prototype, not a production banking system.
