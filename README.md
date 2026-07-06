# Bank Customer Segmentation using K-Means Clustering

Bank customer segmentation using K-Means Clustering based on transaction behavior, supported by a comprehensive preprocessing pipeline (outlier handling, encoding, scaling, and feature binning) and cluster validation through Principal Component Analysis (PCA).

## Background

Banks often need to understand customer behavior to improve marketing strategies, personalize services, and identify different customer profiles. Although the original dataset was created for fraud detection, this project repurposes it for **unsupervised learning**, clustering customers based on their transaction patterns, demographics, account balances, and login activity without using any target labels.

## Dataset

- **Source:** Bank Transaction Dataset for Fraud Detection (Kaggle)
- **Features Used:** `TransactionAmount`, `CustomerAge`, `TransactionDuration`, `LoginAttempts`, `AccountBalance`, and several categorical features (transaction channel, transaction type, etc.)
- **Note:** Identifier columns (`TransactionID`, `AccountID`, `DeviceID`, `IPAddress`, `MerchantID`, and `TransactionDate`) were removed because they do not contribute to clustering.

---

## Methodology / Pipeline

```text
Raw Data
   │
   ├─► Exploratory Data Analysis (EDA)
   │     ├─ Dataset overview
   │     ├─ Descriptive statistics
   │     ├─ Correlation matrix
   │     ├─ Histograms
   │     └─ Boxplots
   │
   ├─► Data Cleaning
   │     ├─ Missing value handling (~3% removed)
   │     ├─ Duplicate removal
   │     └─ Remove identifier and date columns
   │
   ├─► Data Preprocessing
   │     ├─ Label Encoding (categorical features)
   │     ├─ Outlier removal (primarily TransactionAmount)
   │     ├─ Standard Scaling (numerical features)
   │     └─ Feature binning (TransactionAmount & CustomerAge)
   │
   ├─► Clustering
   │     ├─ Elbow Method → Optimal k = 4
   │     ├─ K-Means Clustering
   │     ├─ PCA for 2D visualization
   │     └─ Silhouette Score evaluation
   │
   └─► Cluster Interpretation
         ├─ Cluster descriptive statistics
         └─ Export clustered dataset
```

---

## Tools & Tech Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Preprocessing:** Scikit-learn (`LabelEncoder`, `StandardScaler`)
- **Machine Learning:** Scikit-learn (`KMeans`, `PCA`)
- **Cluster Evaluation:** Yellowbrick (`KElbowVisualizer`)
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib

---

## Key Results

| Metric | Value |
|------|------:|
| Optimal Number of Clusters | **4** |
| Silhouette Score | **0.499** |
| Distortion Score (k = 4) | 100,045,395.75 |
| Strongest Feature Correlation | CustomerAge ↔ AccountBalance (**r = 0.32**) |

Most numerical features exhibited weak correlations (< 0.05). The only notable relationship was a moderate positive correlation (**r = 0.32**) between **CustomerAge** and **AccountBalance**, suggesting that older customers generally tend to maintain higher account balances.

The K-Means algorithm successfully grouped customers into **four distinct behavioral segments** based on transaction amount, customer age, account balance, and other transactional characteristics. PCA visualization showed reasonably well-separated clusters along the first principal component, supporting the effectiveness of the clustering results on the high-dimensional dataset.

---

## Visualizations

### Correlation Matrix

<img src="images/01_correlation_matrix.png" alt="Correlation Matrix" width="400"/>

### Data Distribution & Outlier Detection

<img src="images/02_histograms_distribution.png" alt="Histograms" width="400"/>

<img src="images/03_boxplot_outlier_detection.png" alt="Boxplots" width="400"/>

### Outlier Handling (TransactionAmount)

<img src="images/04_outlier_distribution_transactionamount.png" alt="Before Outlier Removal" width="400"/>

<img src="images/05_transactionamount_after_outlier_removal.png" alt="After Outlier Removal" width="400"/>

### Elbow Method

<img src="images/06_elbow_method_kmeans.png" alt="Elbow Method" width="400"/>

### Cluster Visualization

<img src="images/07_cluster_visualization_scatter.png" alt="Cluster Scatter Plot" width="400"/>

<img src="images/08_cluster_visualization_pca.png" alt="PCA Projection" width="400"/>

---

## Repository Structure

```text
bank-customer-clustering/
├── README.md
├── notebooks/
│   └── clustering.ipynb
├── images/
│   ├── 01_correlation_matrix.png
│   ├── 02_histograms_distribution.png
│   ├── 03_boxplot_outlier_detection.png
│   ├── 04_outlier_distribution_transactionamount.png
│   ├── 05_transactionamount_after_outlier_removal.png
│   ├── 06_elbow_method_kmeans.png
│   ├── 07_cluster_visualization_scatter.png
│   └── 08_cluster_visualization_pca.png
├── models/
│   ├── model_clustering.joblib
│   └── pca_model.joblib
├── data/
│   └── data_clustering_inverse.csv
└── requirements.txt
```

---

## How to Run

```bash
pip install -r requirements.txt

jupyter notebook notebooks/clustering.ipynb
```

---

## Notes

- This project was completed as part of the **Asah Independent Study Program by Dicoding (MBKM)**.
- Although the original dataset was designed for fraud detection, this project focuses exclusively on **behavior-based customer segmentation** using unsupervised learning techniques.
- The clustering workflow includes comprehensive preprocessing, optimal cluster selection using the Elbow Method, evaluation with the Silhouette Score, and PCA visualization to validate cluster separability.
