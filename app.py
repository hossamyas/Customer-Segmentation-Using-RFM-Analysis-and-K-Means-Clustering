import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Customer Segmentation (RFM & K-Means)", layout="wide")

st.title("Customer Segmentation Using RFM Analysis & K-Means")
st.markdown("Academic Capstone Project | AI for Business Track | NTI")

@st.cache_data
def load_and_train():
    rfm = pd.read_csv("customer_rfm_segments.csv")
    summary = pd.read_csv("cluster_summary.csv", index_col=0)
    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    rfm_log = np.log1p(features)
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(rfm_scaled)
    return rfm, summary, scaler, kmeans

try:
    rfm_df, summary_df, scaler, model = load_and_train()
    data_loaded = True
except Exception as e:
    st.error(f"Error loading CSV files: {e}")
    data_loaded = False

if data_loaded:
    tab1, tab2, tab3 = st.tabs(["Predict Customer Segment", "Cluster Overview", "Customer Lookup"])

    with tab1:
        st.subheader("Enter Customer RFM Metrics")
        col1, col2, col3 = st.columns(3)
        with col1:
            recency = st.number_input("Recency (Days since last purchase)", min_value=1, max_value=1000, value=30)
        with col2:
            frequency = st.number_input("Frequency (Total invoices)", min_value=1, max_value=500, value=5)
        with col3:
            monetary = st.number_input("Monetary (Total spend in GBP)", min_value=1.0, max_value=500000.0, value=1500.0, step=50.0)

        if st.button("Classify Customer", type="primary"):
            input_data = np.array([[recency, frequency, monetary]])
            input_log = np.log1p(input_data)
            input_scaled = scaler.transform(input_log)
            cluster = int(model.predict(input_scaled)[0])

            st.divider()
            if cluster == 1:
                st.success(f"Assigned Segment: **Cluster {cluster} — High-Value Active Customer**")
                st.info("**Recommended Marketing Action:** Enroll in VIP loyalty programs, offer early access to new products, and provide personalized cross-sell offers.")
            else:
                st.warning(f"Assigned Segment: **Cluster {cluster} — Less Recent / Occasional Customer**")
                st.info("**Recommended Marketing Action:** Target with automated win-back campaigns, time-based reminders, and personalized second-purchase discounts.")

    with tab2:
        st.subheader("Segment Profiles & Business Insights")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Total Clean Customers", f"{len(rfm_df):,}")
        col_b.metric("Optimal Clusters (K)", "2 (Silhouette: 0.43)")
        col_c.metric("Cluster 1 Revenue Share", "85.10%")

        st.dataframe(summary_df, use_container_width=True)

        st.subheader("Customer Distribution per Cluster")
        st.bar_chart(rfm_df["Cluster"].value_counts())

    with tab3:
        st.subheader("Search Existing Customer by ID")
        customer_ids = rfm_df["CustomerID"].tolist()
        selected_id = st.selectbox("Select CustomerID", customer_ids)
        cust_row = rfm_df[rfm_df["CustomerID"] == selected_id]
        st.table(cust_row)
