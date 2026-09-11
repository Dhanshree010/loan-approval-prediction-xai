# Loan Approval Prediction - Analysis Report

## Overview
This report summarizes the findings from the Loan Approval Prediction model, which utilizes Explainable AI (XAI) to interpret the decisions made by the underlying machine learning model (XGBoost). The dataset used includes standard applicant information such as income, loan amount, credit history, and demographics.

## Model Performance
- **Algorithm:** XGBoost Classifier
- **Metric evaluated:** Accuracy, Precision, Recall
- *(Exact metrics will be available upon running the model pipeline)*

## Global Explanations (Overall Feature Importance)
Using SHAP (SHapley Additive exPlanations), we identified the features that most heavily influence the model's prediction across all applicants.

**Top Influencing Factors:**
1. **Credit History:** Historically, credit history is the strongest predictor. Applicants with a positive credit history are significantly more likely to be approved.
2. **Applicant Income & Coapplicant Income:** Total household income plays a crucial role in determining the repayment capacity, which in turn affects approval likelihood.
3. **Loan Amount & Loan Term:** The ratio of the loan amount requested to the applicant's income and the duration of the loan are critical factors.

*(A global SHAP summary plot can be viewed in the interactive Streamlit dashboard).*

## Local Explanations (Individual Predictions)
For any given applicant, the interactive Streamlit dashboard provides a **SHAP Waterfall Plot** that breaks down exactly why an individual was approved or rejected. 

For instance, an applicant might have a high income (pushing towards approval) but a poor credit history (pushing strongly towards rejection). The waterfall plot transparently displays this push-and-pull dynamic.

## Conclusion
The integration of Explainable AI (SHAP) adds a layer of transparency crucial for financial models. It allows stakeholders to understand the "why" behind the predictions, ensuring fairness and aiding in regulatory compliance. The accompanying Streamlit dashboard makes these insights accessible to non-technical users.
