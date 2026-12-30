import os, io
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, precision_recall_curve
from modules.upload import read_uploaded_dataset
from modules.preprocessing import clean_dataframe
from modules.analysis import get_churn_summary, normalize_target
from modules.training import train_models
from modules.prediction import predict_probabilities
from modules.risk_analysis import add_risk_labels, risk_category
from modules.explainability import explain_customer
from modules.recommendation import generate_recommendations
from reports.customer_report import dataframe_to_csv_bytes

st.set_page_config(page_title="ChurnIQ | Customer Intelligence", page_icon="💠", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { --ink:#172554; --muted:#64748b; --blue:#2563eb; --cyan:#06b6d4; --purple:#7c3aed; }
.stApp {background:linear-gradient(135deg,#f7fbff 0%,#f5f3ff 48%,#effaff 100%); color:#172554;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#172554,#312e81);}
[data-testid="stSidebar"] * {color:#fff !important;}
.block-container {padding-top:1.5rem; max-width:1500px;}
.hero {padding:1.5rem 1.7rem;border-radius:24px;background:linear-gradient(115deg,#2563eb,#7c3aed 58%,#06b6d4);color:white;margin-bottom:1.2rem;box-shadow:0 12px 32px #4338ca25;}
.hero h1 {color:white;margin:0;font-size:2.05rem;}.hero p {color:#eaf2ff;margin:.35rem 0 0;}
div[data-testid="stMetric"] {background:white;border:1px solid #e6edff;padding:15px 17px;border-radius:17px;box-shadow:0 5px 18px #3341550b;}
.stButton>button, .stDownloadButton>button {border:0;border-radius:12px;background:linear-gradient(100deg,#2563eb,#7c3aed);color:white;font-weight:650;padding:.55rem 1rem;}
.stButton>button:hover,.stDownloadButton>button:hover {color:white;filter:brightness(1.08);}
[data-testid="stForm"] {background:white;padding:1rem;border:1px solid #e5eaff;border-radius:16px;}
[data-testid="stDataFrame"] {border-radius:14px;overflow:hidden;}
h2,h3 {color:#1e3a8a;}
.small-muted {color:#64748b;font-size:.9rem;}
</style>
<div class="hero"><h1>💠 ChurnIQ — Customer Intelligence</h1><p>Predict earlier · Understand risk · Retain smarter</p></div>
""", unsafe_allow_html=True)
MODEL_DIR="models"; os.makedirs(MODEL_DIR,exist_ok=True)

with st.sidebar:
    st.markdown("## 💠 ChurnIQ")
    st.caption("AI-powered customer retention workspace")
    page=st.radio("WORKSPACE",["Overview","Dataset Studio","Customer 360°","Bulk Prediction","Retention Center","Explainable AI","Model Evaluation"])
    st.divider(); st.markdown("**Workflow**")
    st.caption("1. Upload labelled data\n2. Train / load models\n3. Explore customer risk\n4. Export reports")

uploaded=st.file_uploader("Upload historical customer data (CSV / XLSX)",type=["csv","xlsx","xls"],help="A labelled dataset is needed for training. Target values should represent churn and retained customers.")
if uploaded:
    try:
        st.session_state["uploaded_df"]=clean_dataframe(read_uploaded_dataset(uploaded))
        st.success(f"Loaded {len(st.session_state['uploaded_df']):,} rows and {len(st.session_state['uploaded_df'].columns)} columns.")
    except Exception as e: st.error(f"Could not read dataset: {e}")

df=st.session_state.get("uploaded_df")
if df is None:
    st.info("Upload a historical labelled customer dataset to get started. Models can then be trained and used across all workspace pages.")
    st.markdown("**Expected target examples:** `Exited`, `Churn`, `Churn_Status`, with labels `1/0`, `Yes/No`, or `Churn/Retained`.")
    st.stop()
possible=[c for c in df.columns if c.lower() in {"exited","churn","churned","churn_status","attrition","target"}]
default=possible[0] if possible else df.columns[-1]
target=st.selectbox("Churn target column",df.columns,index=df.columns.get_loc(default))
y_norm=normalize_target(df[target]); mask=y_norm.notna(); labelled=df.loc[mask].copy(); labelled[target]=y_norm.loc[mask].astype(int)
if labelled.empty or labelled[target].nunique()!=2:
    st.error("Target column must contain both churn and retained classes. Please select or encode a valid target."); st.stop()

c1,c2,c3=st.columns([1.1,1,1])
with c1:
    if st.button("⚡ Train / Refresh ML Models",use_container_width=True):
        with st.spinner("Training Random Forest + XGBoost ensemble..."):
            try:
                metrics,*_=train_models(labelled,target,MODEL_DIR); st.session_state["metrics"]=metrics; st.success("Models trained and saved.")
            except Exception as e: st.error(f"Training failed: {e}")
with c2: st.metric("Dataset rows",f"{len(df):,}")
with c3: st.metric("Features",f"{len(df.columns)-1:,}")

def load_models():
    paths=[os.path.join(MODEL_DIR,x) for x in ["random_forest.pkl","xgboost.pkl","preprocessing.pkl"]]
    if all(os.path.exists(p) for p in paths): return joblib.load(paths[0]),joblib.load(paths[1]),joblib.load(paths[2])
    return None,None,None
rf,xgb,artifacts=load_models(); ready=rf is not None
feature_cols=artifacts["feature_columns"] if ready else []

def score(frame):
    X=frame.reindex(columns=feature_cols)
    _,_,p=predict_probabilities(X,rf,xgb,artifacts["preprocessor"])
    return X,p

def pdf_bytes(title,customer,prob,risk,recs,explanation=None):
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    b=io.BytesIO(); doc=SimpleDocTemplate(b,pagesize=letter); s=getSampleStyleSheet(); story=[Paragraph(title,s["Title"]),Spacer(1,12),Paragraph(f"Customer: {customer}",s["Normal"]),Paragraph(f"Estimated churn probability: {prob:.1%}",s["Normal"]),Paragraph(f"Risk category: {risk}",s["Normal"]),Spacer(1,12),Paragraph("Suggested retention actions",s["Heading2"])]
    for r in recs: story.append(Paragraph("• "+r,s["BodyText"]))
    if explanation is not None and not explanation.empty:
        story += [Spacer(1,12),Paragraph("Model explanation (top factors)",s["Heading2"]),Table([list(explanation.columns)]+explanation.head(8).astype(str).values.tolist())]
    doc.build(story); return b.getvalue()

def show_customer_result(row,prob,label):
    risk=risk_category(prob); recs=generate_recommendations(row)
    a,b,c=st.columns(3); a.metric("Churn probability",f"{prob:.1%}"); b.metric("Risk category",risk); c.metric("Prediction","Likely to churn" if prob>=.5 else "Likely to stay")
    st.progress(float(np.clip(prob,0,1)))
    explanation,method=explain_customer(row,artifacts["preprocessor"],rf)
    st.caption(f"Explanation method: {method}. SHAP is used when supported; otherwise the module's Random Forest importance fallback is shown.")
    st.markdown("#### Recommended next actions")
    for rec in recs: st.write("✨ "+rec)
    st.download_button("📄 Download customer PDF",pdf_bytes("Customer Churn Risk Report",label,prob,risk,recs,explanation),file_name="customer_churn_report.pdf",mime="application/pdf")

if page=="Overview":
    summary=get_churn_summary(labelled,target); st.markdown("### Your customer portfolio at a glance")
    cols=st.columns(4); cols[0].metric("Total customers",f"{summary['total']:,}"); cols[1].metric("Churned",f"{summary['churn']:,}"); cols[2].metric("Retained",f"{summary['non_churn']:,}"); cols[3].metric("Churn rate",f"{summary['churn_pct']:.1f}%")
    left,right=st.columns([1.05,1])
    with left:
        pie=pd.DataFrame({"Status":["Churn","Retained"],"Customers":[summary['churn'],summary['non_churn']]})
        st.plotly_chart(px.pie(pie,names="Status",values="Customers",hole=.62,color="Status",color_discrete_map={"Churn":"#f43f5e","Retained":"#06b6d4"},title="Customer status mix"),use_container_width=True)
    with right:
        st.plotly_chart(px.histogram(labelled,x=target,color=target,title="Target class distribution",color_discrete_sequence=["#6366f1"]),use_container_width=True)
    st.markdown("### Data quality snapshot")
    quality=pd.DataFrame({"Field":df.columns,"Missing":df.isna().sum().values,"Unique values":df.nunique(dropna=True).values})
    st.dataframe(quality,use_container_width=True,hide_index=True)
    if not ready: st.warning("Models are not trained yet. Click Train / Refresh ML Models above to unlock prediction workspaces.")
elif page=="Dataset Studio":
    st.markdown("### Dataset Studio")
    st.dataframe(df.head(30),use_container_width=True)
    q=pd.DataFrame({"Column":df.columns,"Data type":df.dtypes.astype(str).values,"Missing":df.isna().sum().values,"Missing %":(df.isna().mean()*100).round(2).values,"Unique":df.nunique().values})
    st.markdown("#### Data quality report"); st.dataframe(q,use_container_width=True,hide_index=True)
    st.download_button("Download cleaned dataset",data=df.to_csv(index=False).encode(),file_name="cleaned_customer_dataset.csv",mime="text/csv")
elif page=="Customer 360°":
    st.markdown("### Individual customer intelligence")
    if not ready: st.warning("Train models first.")
    else:
        with st.form("customer360"):
            vals={}; a,b=st.columns(2)
            for i,col in enumerate(feature_cols):
                s=labelled[col]
                with (a if i%2==0 else b):
                    if pd.api.types.is_numeric_dtype(s): vals[col]=st.number_input(col,value=float(pd.to_numeric(s,errors="coerce").median()) if pd.notna(pd.to_numeric(s,errors="coerce").median()) else 0.0)
                    else:
                        opts=s.dropna().astype(str).unique().tolist(); vals[col]=st.selectbox(col,opts or [""])
            go=st.form_submit_button("Analyse this customer",type="primary")
        if go:
            row=pd.DataFrame([vals]); _,probs=score(row); show_customer_result(row,float(probs[0]),"New customer")
elif page=="Bulk Prediction":
    st.markdown("### Bulk customer scoring")
    if not ready: st.warning("Train models first.")
    else:
        bulk=st.file_uploader("Upload customer feature file (CSV / XLSX)",type=["csv","xlsx"],key="bulkfile")
        if bulk:
            batch=clean_dataframe(read_uploaded_dataset(bulk)); missing=[c for c in feature_cols if c not in batch.columns]
            if missing: st.error("Missing model features: "+", ".join(missing))
            else:
                X,p=score(batch); result=add_risk_labels(batch,p); st.dataframe(result.sort_values("Churn_Probability",ascending=False),use_container_width=True)
                st.download_button("Download all predictions (CSV)",data=dataframe_to_csv_bytes(result),file_name="bulk_churn_predictions.csv",mime="text/csv")
                st.plotly_chart(px.histogram(result,x="Risk_Level",color="Risk_Level",title="Risk segment distribution",color_discrete_map={"High":"#f43f5e","Medium":"#f59e0b","Low":"#10b981"}),use_container_width=True)
elif page=="Retention Center":
    st.markdown("### Retention action center")
    if not ready: st.warning("Train models first.")
    else:
        active=labelled[labelled[target]==0].copy(); X=active.drop(columns=[target]).reindex(columns=feature_cols); _,_,p=predict_probabilities(X,rf,xgb,artifacts["preprocessor"]); result=add_risk_labels(active,p)
        high=result[result.Risk_Level=="High"]; medium=result[result.Risk_Level=="Medium"]; low=result[result.Risk_Level=="Low"]
        a,b,c=st.columns(3); a.metric("High priority",len(high)); b.metric("Medium priority",len(medium)); c.metric("Low priority",len(low))
        st.caption("Risk scores are model estimates for rows labelled retained in the historical dataset; they are not guarantees of future behaviour.")
        result=result.sort_values("Churn_Probability",ascending=False); st.dataframe(result,use_container_width=True)
        selected=st.selectbox("Choose a customer",result.index,key="retcust")
        row=X.loc[[selected]]; recs=generate_recommendations(row)
        st.markdown("#### Suggested retention playbook")
        for r in recs: st.write("💡 "+r)
        st.download_button("Export retention priority list",data=dataframe_to_csv_bytes(result),file_name="retention_priority.csv",mime="text/csv")
elif page=="Explainable AI":
    st.markdown("### Understand the model's reasoning")
    if not ready: st.warning("Train models first.")
    else:
        candidates=labelled.drop(columns=[target]).reindex(columns=feature_cols); idx=st.selectbox("Select customer row",candidates.index,key="shaprow"); row=candidates.loc[[idx]]
        explanation,method=explain_customer(row,artifacts["preprocessor"],rf,max_features=15)
        st.info(f"Explanation source: {method}. The current helper may fall back to global Random Forest feature importance when SHAP output is unavailable.")
        if not explanation.empty:
            st.plotly_chart(px.bar(explanation.sort_values("Absolute_Contribution"),x="Absolute_Contribution",y="Feature",orientation="h",title="Top influencing features",color="Absolute_Contribution",color_continuous_scale="Tealgrn"),use_container_width=True)
            st.dataframe(explanation,use_container_width=True,hide_index=True)
        _,p=score(row); st.metric("Ensemble churn probability",f"{float(p[0]):.1%}")
elif page=="Model Evaluation":
    st.markdown("### Ensemble model performance")
    metrics=st.session_state.get("metrics")
    if metrics:
        cols=st.columns(5)
        for col,name in zip(cols,["Accuracy","Precision","Recall","F1-score","ROC-AUC"]): col.metric(name,f"{metrics[name]:.3f}" if pd.notna(metrics[name]) else "N/A")
        cm=np.array(metrics["Confusion matrix"]); st.plotly_chart(px.imshow(cm,text_auto=True,x=["Predicted retained","Predicted churn"],y=["Actual retained","Actual churn"],color_continuous_scale="Blues",title="Confusion matrix"),use_container_width=True)
        st.markdown("#### Classification report"); st.code(metrics["Classification report"])
    else: st.info("Train / refresh models to display the latest held-out evaluation metrics.")

st.divider(); st.caption("ChurnIQ is an academic decision-support prototype. Validate model quality, fairness, consent and business rules before operational use.")
