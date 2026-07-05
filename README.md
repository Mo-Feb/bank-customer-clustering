# Bank Customer Clustering (Behavior-Based Segmentation)

Segmentasi nasabah bank menggunakan K-Means Clustering berdasarkan perilaku transaksi, dengan pipeline preprocessing lengkap (outlier handling, encoding, scaling, binning) dan validasi dimensionalitas menggunakan PCA.

## Background

Bank ingin memahami pola perilaku nasabahnya untuk kebutuhan segmentasi (bukan untuk deteksi fraud, meskipun dataset asalnya untuk fraud detection). Proyek ini menggunakan pendekatan unsupervised learning untuk mengelompokkan nasabah ke dalam beberapa segmen berdasarkan pola transaksi, usia, saldo, dan aktivitas login mereka, tanpa label target apa pun.

## Dataset

- **Source:** [Bank Transaction Dataset for Fraud Detection](https://www.kaggle.com/datasets/valakhorasani/bank-transaction-dataset-for-fraud-detection) (Kaggle)
- **Fitur yang digunakan:** `TransactionAmount`, `CustomerAge`, `TransactionDuration`, `LoginAttempts`, `AccountBalance`, serta beberapa fitur kategorikal (channel transaksi, tipe transaksi, dll.)
- **Catatan:** Kolom identifier (`TransactionID`, `AccountID`, `DeviceID`, `IPAddress`, `MerchantID`, `TransactionDate`) di-drop karena tidak relevan untuk clustering.

## Methodology / Pipeline

```
Raw Data
   │
   ├─► EDA (head, info, describe, correlation matrix, histogram, boxplot)
   │
   ├─► Data Cleaning
   │     ├─ Null check & dropna (~3% data hilang)
   │     ├─ Duplicate removal
   │     └─ Drop kolom ID / Address / Date
   │
   ├─► Preprocessing
   │     ├─ Label Encoding (fitur kategorikal)
   │     ├─ Outlier handling (drop, fokus di TransactionAmount)
   │     ├─ Standard Scaling (fitur numerik)
   │     └─ Binning TransactionAmount & CustomerAge (+ encode)
   │
   ├─► Clustering
   │     ├─ Elbow Method (KElbowVisualizer) → k = 4
   │     ├─ K-Means Clustering (k=4)
   │     ├─ Validasi dengan PCA (2D projection)
   │     └─ Silhouette Score: 0.499
   │
   └─► Interpretasi Cluster
         ├─ Descriptive stats per cluster (mean, min, max)
         └─ Export data_clustering.csv
```

## Tools & Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Preprocessing:** Scikit-learn (`LabelEncoder`, `StandardScaler`)
- **Clustering:** Scikit-learn (`KMeans`, `PCA`), Yellowbrick (`KElbowVisualizer`)
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib

## Key Results

| Metric | Value |
|---|---|
| Optimal k (Elbow Method) | **4** |
| Silhouette Score | **0.499** |
| Distortion Score at k=4 | 100,045,395.75 |
| Dominant correlation found | CustomerAge ↔ AccountBalance (r = 0.32) |

Korelasi antar fitur numerik secara umum lemah (< 0.05), kecuali antara usia nasabah dan saldo rekening yang menunjukkan korelasi moderat positif **(0.32)** mengindikasikan nasabah yang lebih tua cenderung memiliki saldo lebih besar.

Hasil clustering membagi nasabah ke dalam **4 segmen** berdasarkan kombinasi nilai transaksi, usia, dan saldo. Visualisasi PCA menunjukkan pemisahan cluster yang cukup jelas di sepanjang komponen utama pertama (PCA1), mengonfirmasi validitas hasil K-Means pada data berdimensi tinggi.

## Visualizations

**Correlation Matrix** <br>
<img src="images/01_correlation_matrix.png" alt="correlation matrix" width="400"/>

**Distribution & Outlier Check** <br>
<img src="images/02_histograms_distribution.png" alt="histograms distribution" width="400"/> <br>
<img src="images/03_boxplot_outlier_detection.png" alt="boxplot outlier detection" width="400"/>

**Outlier Handling (TransactionAmount)** <br>
<img src="images/04_outlier_distribution_transactionamount.png" alt="outlier before removal" width="400"/> <br>
<img src="images/05_transactionamount_after_outlier_removal.png" alt="outlier after removal" width="400"/>

**Elbow Method — Optimal k** <br>
<img src="images/06_elbow_method_kmeans.png" alt="elbow method" width="400"/>

**Cluster Visualization** <br>
<img src="images/07_cluster_visualization_scatter.png" alt="cluster scatter plot" width="400"/> <br>
<img src="images/08_cluster_visualization_pca.png" alt="cluster pca projection" width="400"/>

## Repository Structure

```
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
│   ├── model_clustering.h5
│   └── PCA_model_clustering.h5
├── data/
│   └── data_clustering_inverse.csv
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/clustering.ipynb
```

## Notes

- Proyek ini merupakan bagian dari program **Studi Independen Asah by Dicoding (MBKM)**.
- Dataset asli ditujukan untuk fraud detection, namun pada proyek ini digunakan murni untuk eksplorasi pola perilaku nasabah melalui unsupervised clustering.