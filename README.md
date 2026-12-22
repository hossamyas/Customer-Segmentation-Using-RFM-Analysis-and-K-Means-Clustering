# Customer Segmentation Using RFM Analysis and K-Means Clustering
🚀 **Live Interactive App:** [Open Streamlit Application]([https://streamlit.app](https://rfm-kmeans-clustering.streamlit.app/))

**Academic Capstone Project | AI for Business Track | NTI**

An unsupervised machine learning project that segments retail customers based on their purchasing behavior using **RFM (Recency, Frequency, Monetary)** analysis and **K-Means Clustering** on the UCI Online Retail dataset, deployed via an interactive **Streamlit** web application.

---

## 📌 Project Overview

Understanding customer behavior is essential for targeted marketing and customer retention. This project transforms raw transactional data into actionable customer segments by:
1. Cleaning and validating over 540,000 transaction line items.
2. Engineering customer-level RFM metrics.
3. Applying log transformation and standardization to handle skewness.
4. Clustering customers using K-Means and validating the segments statistically.
5. Deploying an interactive Streamlit application for real-time customer segmentation and lookup.

---

## 📊 Dataset

- **Source:** [UCI Machine Learning Repository - Online Retail Dataset](https://archive.ics.uci.edu/static/public/352/online+retail.zip) (Chen, D., 2015)
- **Time Period:** December 1, 2010 – December 9, 2011
- **Raw Dimensions:** 541,909 rows × 8 columns (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`)

---

## 🛠️ Methodology & Pipeline

1. **Data Cleaning & Validation:**
   - Removed 5,268 exact duplicate rows.
   - Removed 135,080 records with missing `CustomerID` (representing 16.46% of valid sales revenue).
   - Filtered out cancellation invoices (starting with `C`) and non-positive `Quantity` or `UnitPrice`.
   - **Final Clean Dataset:** 392,692 valid purchase lines across **4,338 unique customers** and **18,532 invoices**.

2. **Exploratory Data Analysis (EDA):**
   - Identified peak revenue in **November 2011** (£1,156,205.61).
   - Found that **65.58%** of customers are repeat buyers, while **34.42%** are one-time buyers.
   - Discovered high revenue concentration: the **top 10% of customers generate 61.45%** of total revenue.

3. **RFM Feature Engineering:**
   - **Recency:** Days since the customer's last purchase (using snapshot date `2011-12-10`).
   - **Frequency:** Total number of distinct invoices per customer.
   - **Monetary:** Total spend (`Quantity * UnitPrice`) in GBP.

4. **Preprocessing & K-Means Modeling:**
   - Applied `np.log1p` transformation to reduce right skewness, followed by `StandardScaler`.
   - Evaluated `K = 2 to 8` using the Elbow Method and Silhouette Score, selecting **K = 2** as the optimal segmentation (highest Silhouette Score = `0.43`, Davies-Bouldin Index = `0.89`, Calinski-Harabasz Index = `4,367.32`).
   - Visualized clusters in 2D using **PCA** (explaining **93.87%** of total variance) and validated cluster separation using the **Mann-Whitney U test** (p < 0.001 across all RFM features).

---

## 📈 Key Results & Business Recommendations

| Cluster | Segment Profile | Customer Share | Avg Recency | Avg Frequency | Avg Monetary | Revenue Share | Recommended Action |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cluster 0** | Less Recent / Low-Engagement Customers | **61.60%** (2,672) | 134.09 days | 1.67 | £495.59 | **14.90%** | Reactivation campaigns, win-back emails, and personalized discounts. |
| **Cluster 1** | High-Value Active Customers | **38.40%** (1,666) | 25.89 days | 8.44 | £4,539.60 | **85.10%** | VIP loyalty programs, early access, and exclusive retention offers. |

---

## 📁 Repository Structure

```text
├── app.py                                   # Interactive Streamlit web application
├── Customer_Segmentation.ipynb              # Main Jupyter Notebook with full analysis & visualizations
├── requirements.txt                         # Python dependencies
├── customer_rfm_segments.csv                # Exported customer-level RFM scores & cluster labels
├── cluster_summary.csv                      # Exported summary metrics per cluster
├── RFM_KMeans_Detailed_Presentation.pdf     # Presentation slides
├── Dashboard.pbix                           # Power BI interactive dashboard
├── .gitignore                               # Git ignore rules
└── README.md                                # Project documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```

2. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```

4. **Run the Jupyter Notebook (optional):**
   Open `Customer_Segmentation.ipynb` in **Visual Studio Code** or **Jupyter Notebook** and run all cells from top to bottom.
