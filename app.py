import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt
import os

# Set page config
st.set_page_config(page_title="Loan Approval Predictor", layout="wide", page_icon="🏦")

# Load artifacts with auto-train fallback
@st.cache_resource
def load_artifacts():
    required_files = ["model.pkl", "scaler.pkl", "features.pkl", "encoders.pkl"]
    if not all(os.path.exists(f) for f in required_files):
        with st.spinner("Training model for the first time..."):
            import model as train_script
            df_train = train_script.load_data()
            X_train, y_train = train_script.preprocess_data(df_train)
            train_script.train_model(X_train, y_train)

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("features.pkl", "rb") as f:
        features = pickle.load(f)
    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, scaler, features, encoders

# Try loading artifacts
try:
    model, scaler, features, encoders = load_artifacts()
except Exception as e:
    st.error(f"Error initializing model artifacts: {e}")
    st.stop()

# Load sample data for global explainability
@st.cache_data
def load_sample_data():
    df = pd.read_csv("data/loan_train.csv")
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    if 'Loan_ID' in df.columns:
        df = df.drop(columns=['Loan_ID'])
        
    target_col = 'Loan_Status'
    if target_col in df.columns:
        df = df.drop(columns=[target_col])
        
    for col in ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Credit_History', 'Property_Area']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    for col in ['LoanAmount', 'Loan_Amount_Term']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
            
    for col in df.select_dtypes(include=['object']).columns:
        if col in encoders:
            df[col] = df[col].astype(str)
            df[col] = encoders[col].transform(df[col])
            
    # Reorder columns to match feature list
    df = df[features]
    return df

st.title("🏦 Loan Approval Prediction with Explainable AI")
st.markdown("Predict whether a loan will be approved and understand **why** the model made that decision.")

st.sidebar.header("Applicant Information")

# Create input fields based on feature list dynamically
input_data = {}
for feature in features:
    if feature in encoders:
        # Categorical
        options = encoders[feature].classes_
        input_data[feature] = st.sidebar.selectbox(f"{feature}", options)
    else:
        # Numerical
        if 'Amount' in feature:
            input_data[feature] = st.sidebar.number_input(f"{feature}", value=150.0, step=10.0)
        elif feature == 'ApplicantIncome' or feature == 'CoapplicantIncome':
            input_data[feature] = st.sidebar.number_input(f"{feature}", value=5000.0, step=500.0)
        else:
            input_data[feature] = st.sidebar.number_input(f"{feature}", value=1.0, step=1.0)

if st.sidebar.button("Predict Loan Approval", type="primary"):
    # Preprocess input
    input_df = pd.DataFrame([input_data])
    
    # Encode categorical
    for col in encoders:
        if col in input_df.columns:
            input_df[col] = encoders[col].transform(input_df[col].astype(str))
            
    # Ensure correct order
    input_df = input_df[features]
    
    # Scale
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0]
    
    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(f"🎉 **Approved!** (Confidence: {proba[1]:.2%})")
    else:
        st.error(f"❌ **Rejected!** (Confidence: {proba[0]:.2%})")
        
    st.divider()
    
    # Explainability Section
    st.subheader("🧠 Explainability (XAI) Dashboard")
    
    st.markdown("### Local Explanation: Why was this specific decision made?")
    st.markdown("The SHAP waterfall plot shows how each feature contributed to pushing the prediction higher (towards approval) or lower (towards rejection) compared to the average baseline.")
    
    # Compute SHAP values
    sample_data = load_sample_data()
    # Tree explainer is better for XGBoost
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(input_scaled)
    
    # Waterfall plot
    fig_waterfall, ax_waterfall = plt.subplots(figsize=(10, 6))
    
    # Format SHAP values for waterfall plot correctly
    # SHAP TreeExplainer on XGBoost often returns values without the expected base_values shape in newer versions
    # We create an Explanation object manually if needed, or simply use the built in.
    try:
        # shap.plots.waterfall expects an Explanation object
        exp = shap.Explanation(values=shap_values[0], 
                             base_values=explainer.expected_value, 
                             data=input_df.iloc[0], 
                             feature_names=features)
        shap.plots.waterfall(exp, show=False)
        st.pyplot(fig_waterfall)
    except Exception as e:
        st.warning(f"Could not generate waterfall plot due to: {e}. Generating bar plot instead.")
        shap.plots.bar(exp, show=False)
        st.pyplot(fig_waterfall)
    
    st.divider()
    
    st.markdown("### Global Explanation: Overall Model Insights")
    st.markdown("This summary plot shows the most important features that influence the model's decisions globally across many applicants.")
    
    # Global SHAP
    df_background = sample_data.sample(min(200, len(sample_data)), random_state=42)
    shap_values_global = explainer.shap_values(scaler.transform(df_background))
    
    fig_summary, ax_summary = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values_global, df_background, feature_names=features, show=False)
    st.pyplot(fig_summary)
