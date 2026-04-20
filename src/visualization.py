import matplotlib.pyplot as plt
import seaborn as sns

def plot_churn_distribution(rfm):
    """Create churn distribution plots"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Churn pie chart
    churn_counts = rfm['Churn'].value_counts()
    axes[0].pie(churn_counts.values, labels=['Active', 'Churned'], autopct='%1.1f%%')
    axes[0].set_title('Churn Distribution')
    
    # Churn by segment
    segment_churn = rfm.groupby('Segment')['Churn'].mean().sort_values()
    axes[1].barh(segment_churn.index, segment_churn.values)
    axes[1].set_xlabel('Churn Rate')
    axes[1].set_title('Churn Rate by Customer Segment')
    
    plt.tight_layout()
    plt.show()

def plot_rfm_analysis(rfm):
    """Create RFM analysis visualizations"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Recency
    axes[0, 0].hist([rfm[rfm['Churn']==0]['Recency'], rfm[rfm['Churn']==1]['Recency']], 
                    label=['Active', 'Churned'], bins=30, alpha=0.7)
    axes[0, 0].set_xlabel('Days Since Last Purchase')
    axes[0, 0].set_title('Recency by Churn Status')
    axes[0, 0].legend()
    
    # Frequency
    axes[0, 1].boxplot([rfm[rfm['Churn']==0]['Frequency'], rfm[rfm['Churn']==1]['Frequency']],
                       labels=['Active', 'Churned'])
    axes[0, 1].set_ylabel('Number of Purchases')
    axes[0, 1].set_title('Frequency by Churn Status')
    
    # Monetary
    axes[1, 0].boxplot([rfm[rfm['Churn']==0]['Monetary'], rfm[rfm['Churn']==1]['Monetary']],
                       labels=['Active', 'Churned'])
    axes[1, 0].set_ylabel('Total Sales ($)')
    axes[1, 0].set_title('Monetary Value by Churn Status')
    
    # Discount
    axes[1, 1].hist([rfm[rfm['Churn']==0]['Avg_Discount'], rfm[rfm['Churn']==1]['Avg_Discount']],
                    label=['Active', 'Churned'], bins=20, alpha=0.7)
    axes[1, 1].set_xlabel('Average Discount')
    axes[1, 1].set_title('Discount Usage by Churn Status')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()

def plot_churn_insights(rfm):
    """Print business insights"""
    print("\n" + "="*60)
    print("KEY BUSINESS INSIGHTS")
    print("="*60)
    
    # Calculate insights
    inactive = rfm[rfm['Frequency'] == 1]['Churn'].mean()
    active = rfm[rfm['Frequency'] > 5]['Churn'].mean()
    if active > 0:
        print(f"📊 Inactive customers (1 purchase) are {inactive/active:.1f}x more likely to churn")
    
    low_value = rfm[rfm['Monetary'] <= rfm['Monetary'].quantile(0.25)]['Churn'].mean()
    high_value = rfm[rfm['Monetary'] >= rfm['Monetary'].quantile(0.75)]['Churn'].mean()
    if high_value > 0:
        print(f"📊 Low-value customers churn at {low_value/high_value:.1f}x the rate of high-value customers")
    
    high_discount = rfm[rfm['Avg_Discount'] > 0.3]['Churn'].mean()
    low_discount = rfm[rfm['Avg_Discount'] < 0.1]['Churn'].mean()
    if low_discount > 0:
        print(f"📊 High discount customers (>30%) are {high_discount/low_discount:.1f}x more likely to churn")
    
    print(f"\n📊 Overall Churn Rate: {rfm['Churn'].mean()*100:.1f}%")
    print(f"📊 Customers At Risk: {len(rfm[rfm['Segment'] == 'At Risk'])}")