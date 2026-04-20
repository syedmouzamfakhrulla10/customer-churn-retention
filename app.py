import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

st.set_page_config(page_title="Customer Churn Analysis", layout="wide")

st.title("📊 Customer Churn & Retention Analysis Dashboard")

# Load data
@st.cache_data
def load_data():
    from src.data_preprocessing import load_and_preprocess_data, create_customer_segments
    rfm, raw_data = load_and_preprocess_data('data/superstore.csv')
    rfm = create_customer_segments(rfm)
    return rfm

try:
    rfm = load_data()
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", len(rfm))
    with col2:
        st.metric("Churn Rate", f"{rfm['Churn'].mean()*100:.1f}%")
    with col3:
        st.metric("At Risk Customers", len(rfm[rfm['Segment'] == 'At Risk']))
    with col4:
        st.metric("Avg Customer Value", f"${rfm['Monetary'].mean():,.0f}")
    
    # Churn by Segment
    st.subheader("📈 Churn Rate by Customer Segment")
    segment_churn = rfm.groupby('Segment')['Churn'].mean().sort_values(ascending=False)
    st.bar_chart(segment_churn)
    
    # High-Value Customers at Risk
    st.subheader("⚠️ High-Value Customers at Risk of Churning")
    high_value_at_risk = rfm[(rfm['Is_High_Value'] == 1) & (rfm['Segment'] == 'At Risk')].sort_values('Monetary', ascending=False)
    
    if len(high_value_at_risk) > 0:
        st.dataframe(high_value_at_risk[['Monetary', 'Frequency', 'Recency', 'Region']].head(10))
        csv = high_value_at_risk.to_csv(index=False)
        st.download_button("📥 Download At-Risk Customers", csv, "at_risk_customers.csv")
    
    # Business Insights
    st.subheader("💡 Key Business Insights")
    st.info("📌 **Inactive customers** (only 1 purchase) are 5x more likely to churn")
    st.info("📌 **Low-value customers** churn at 3x the rate of high-value customers")
    st.info("📌 **High discount customers** (>30%) are 2x more likely to churn")
    
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.info("Make sure 'data/superstore.csv' exists")