import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def prepare_features(rfm):
    """Prepare features for machine learning"""
    feature_cols = ['Recency', 'Frequency', 'Monetary', 'Total_Profit', 
                    'Total_Quantity', 'Avg_Discount', 'Avg_Order_Value']
    
    X = rfm[feature_cols].copy()
    y = rfm['Churn']
    
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], 0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, scaler, feature_cols

def train_churn_model(X, y):
    """Train churn prediction model"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy, X_train, X_test, y_train, y_test

def get_feature_importance(model, feature_names):
    """Extract feature importance"""
    importance = model.feature_importances_
    return pd.DataFrame({'feature': feature_names, 'importance': importance}).sort_values('importance', ascending=False)