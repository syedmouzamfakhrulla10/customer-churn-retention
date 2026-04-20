import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from src.data_preprocessing import load_and_preprocess_data, create_customer_segments
from src.churn_model import prepare_features, train_churn_model, get_feature_importance
from src.visualization import plot_churn_distribution, plot_rfm_analysis, plot_churn_insights
import joblib
import os

def main():
    print("="*60)
    print("CUSTOMER CHURN & RETENTION ANALYSIS")
    print("="*60)
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Load and preprocess data
    print("\n📂 Loading and preprocessing data...")
    rfm, raw_data = load_and_preprocess_data('data/superstore.csv')
    rfm = create_customer_segments(rfm)
    
    print(f"✅ Loaded {len(rfm)} customers")
    print(f"📊 Overall churn rate: {rfm['Churn'].mean()*100:.2f}%")
    
    # Exploratory Analysis
    print("\n🔍 Performing Exploratory Analysis...")
    print("\n--- Customer Segments ---")
    print(rfm['Segment'].value_counts())
    
    print("\n--- Churn by Segment ---")
    print(rfm.groupby('Segment')['Churn'].mean().sort_values(ascending=False))
    
    print("\n--- Churn by Region ---")
    print(rfm.groupby('Region')['Churn'].mean().sort_values(ascending=False))
    
    # Prepare for modeling
    print("\n🤖 Preparing features for Machine Learning...")
    X, y, scaler, feature_names = prepare_features(rfm)
    
    # Train model
    print("\n🚀 Training Churn Prediction Model...")
    best_model, accuracy, X_train, X_test, y_train, y_test = train_churn_model(X, y)
    
    print(f"\n📈 Model Accuracy: {accuracy*100:.2f}%")
    
    # Feature importance
    print("\n📊 Feature Importance:")
    importance_df = get_feature_importance(best_model, feature_names)
    print(importance_df)
    
    # Save model
    joblib.dump(best_model, 'models/churn_classifier.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    print("\n💾 Model saved to 'models/churn_classifier.pkl'")
    
    # Generate visualizations
    print("\n📊 Generating visualizations...")
    plot_churn_distribution(rfm)
    plot_rfm_analysis(rfm)
    plot_churn_insights(rfm)
    
    print("\n" + "="*60)
    print("✅ Analysis Complete!")
    print("="*60)

if __name__ == "__main__":
    main()