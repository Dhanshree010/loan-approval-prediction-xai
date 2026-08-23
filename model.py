import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import pickle
import os

DATA_URL = "https://raw.githubusercontent.com/dphi-official/Datasets/master/Loan_Data/loan_train.csv"
DATA_PATH = "data/loan_train.csv"

def load_data():
    if not os.path.exists(DATA_PATH):
        print("Downloading dataset...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)
    return df

def preprocess_data(df):
    # Drop identifier column if exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    if 'Loan_ID' in df.columns:
        df = df.drop(columns=['Loan_ID'])
        
    # Handle Missing Values
    # Categorical columns
    cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Credit_History', 'Property_Area']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    # Numerical columns
    num_cols = ['LoanAmount', 'Loan_Amount_Term']
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
            
    # Target encoding
    target_col = 'Loan_Status'
    if target_col in df.columns:
        # Assuming Y/N or 1/0
        if df[target_col].dtype == 'object':
            df[target_col] = df[target_col].map({'Y': 1, 'N': 0, '1': 1, '0': 0})
    
    # Fill remaining object NaNs
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna('Unknown')
    
    # Initialize dictionary to save LabelEncoders
    encoders = {}
    
    # Feature encoding
    for col in df.select_dtypes(include=['object']).columns:
        if col != target_col:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Save encoders for inference
    with open("encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
        
    return X, y

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train XGBoost
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train_scaled, y_train)
    
    accuracy = model.score(X_test_scaled, y_test)
    print(f"Model Accuracy on Test Set: {accuracy:.4f}")
    
    # Save model, scaler and feature names
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("features.pkl", "wb") as f:
        pickle.dump(list(X.columns), f)
        
    print("Model, scaler, encoders, and feature names saved.")
    
    return model, scaler

if __name__ == "__main__":
    df = load_data()
    print(f"Dataset Shape: {df.shape}")
    print(df.head())
    X, y = preprocess_data(df)
    train_model(X, y)
