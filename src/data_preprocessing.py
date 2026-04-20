import pandas as pd
import numpy as np

def load_and_preprocess_data(filepath):
    """Load Superstore data and engineer churn-related features"""
    df = pd.read_csv(filepath, encoding='latin1')
    
    # Convert date columns
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    
    # Calculate Recency, Frequency, Monetary (RFM) metrics
    current_date = df['Order Date'].max()
    
    rfm = df.groupby('Customer ID').agg({
        'Order Date': lambda x: (current_date - x.max()).days,
        'Order ID': 'nunique',
        'Sales': 'sum',
        'Profit': 'sum',
        'Quantity': 'sum',
        'Discount': 'mean'
    }).rename(columns={
        'Order Date': 'Recency',
        'Order ID': 'Frequency',
        'Sales': 'Monetary',
        'Profit': 'Total_Profit',
        'Quantity': 'Total_Quantity',
        'Discount': 'Avg_Discount'
    })
    
    # Create churn definition: customers who haven't ordered in last 90 days
    rfm['Churn'] = (rfm['Recency'] > 90).astype(int)
    
    # Add customer segment info
    customer_info = df.groupby('Customer ID').agg({
        'Segment': 'first',
        'Region': 'first'
    })
    
    rfm = rfm.join(customer_info)
    
    # Create additional features
    rfm['Avg_Order_Value'] = rfm['Monetary'] / rfm['Frequency']
    rfm['Is_High_Value'] = (rfm['Monetary'] > rfm['Monetary'].quantile(0.75)).astype(int)
    
    # Clean up
    rfm = rfm.replace([np.inf, -np.inf], 0)
    rfm = rfm.fillna(0)
    
    return rfm, df

def create_customer_segments(rfm):
    """Create customer segments based on RFM scores"""
    def get_segment(row):
        if row['Recency'] <= 30 and row['Frequency'] > 5:
            return 'Champions'
        elif row['Recency'] <= 60 and row['Frequency'] > 3:
            return 'Loyal Customers'
        elif row['Recency'] <= 90 and row['Monetary'] > rfm['Monetary'].median():
            return 'Potential Loyalists'
        elif row['Recency'] > 180:
            return 'Lost'
        elif row['Recency'] > 90:
            return 'At Risk'
        else:
            return 'New Customers'
    
    rfm['Segment'] = rfm.apply(get_segment, axis=1)
    return rfm