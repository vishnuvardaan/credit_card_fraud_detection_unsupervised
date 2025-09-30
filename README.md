# Credit Card Fraud Detection using Unsupervised Learning

## 📋 Project Overview

This project implements unsupervised machine learning techniques to detect fraudulent credit card transactions. Unlike traditional supervised approaches that require labeled data, this project uses clustering and anomaly detection algorithms to identify fraud patterns without prior knowledge of fraudulent transactions.

## 🎯 Problem Statement

Credit card fraud detection presents a significant challenge in the financial sector due to:
- **Highly imbalanced dataset**: Only 0.17% of transactions are fraudulent
- **Limited labeled data**: In real-world scenarios, labeled fraud data may not be available
- **Need for real-time detection**: Fraud detection systems must operate in real-time

This project addresses these challenges by applying unsupervised learning algorithms that can detect anomalous patterns indicative of fraudulent behavior.

## 📊 Dataset Information

- **Source**: [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- **Provider**: Machine Learning Group – ULB (Université libre de Bruxelles)
- **Total Samples**: 284,807 transactions
- **Fraudulent Transactions**: 492 (0.17% of total data)
- **Features**: 30 total
  - `Time`: Time elapsed between each transaction and the first transaction
  - `Amount`: Transaction amount
  - `V1` to `V28`: Principal components obtained via PCA (anonymized for privacy)
  - `Class`: Target variable (0 = Normal, 1 = Fraud)

## 🛠️ Technologies Used

- **Python 3.x**
- **Libraries**:
  - `pandas` - Data manipulation and analysis
  - `numpy` - Numerical computations
  - `matplotlib` & `seaborn` - Data visualization
  - `scikit-learn` - Machine learning algorithms and metrics
  - `sklearn.cluster` - Clustering algorithms (K-Means, DBSCAN)
  - `sklearn.ensemble` - Isolation Forest
  - `sklearn.preprocessing` - Data preprocessing
  - `sklearn.decomposition` - PCA for visualization

## 🔧 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd credit_card_fraud_detection_unsupervised
   ```

2. **Install required packages**:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```

3. **Download the dataset**:
   - Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud)
   - Place it in the project root directory

4. **Run the notebook**:
   ```bash
   jupyter notebook CreditCard_Fraud_Clustering.ipynb
   ```

## 🧪 Methodology

### 1. Data Exploration & Preprocessing
- **Exploratory Data Analysis (EDA)**: Analyzed class distribution and dataset characteristics
- **Feature Scaling**: Standardized `Time` and `Amount` features using StandardScaler
- **Feature Selection**: Used all available features (V1-V28, Time_scaled, Amount_scaled)

### 2. Unsupervised Learning Models

#### Model 1: K-Means Clustering
- **Algorithm**: K-Means with k=2 clusters
- **Approach**: 
  - Clusters data into 2 groups
  - Maps the smaller cluster as fraudulent transactions
  - Assumes fraudulent transactions form a distinct cluster
- **Parameters**: `n_clusters=2, random_state=42`

#### Model 2: DBSCAN (Density-Based Spatial Clustering)
- **Algorithm**: DBSCAN for anomaly detection
- **Approach**:
  - Identifies dense regions and marks sparse points as anomalies
  - Treats points labeled as -1 (noise) as fraudulent transactions
- **Parameters**: `eps=2.0, min_samples=5`

#### Model 3: Isolation Forest
- **Algorithm**: Isolation Forest for outlier detection
- **Approach**:
  - Isolates anomalies by randomly selecting features and split values
  - Shorter paths in isolation trees indicate anomalies
  - Maps outliers (-1) as fraudulent transactions
- **Parameters**: `random_state=4`

### 3. Evaluation Metrics
Due to the highly imbalanced nature of the dataset, the following metrics are used:
- **Precision**: True Positives / (True Positives + False Positives)
- **Recall**: True Positives / (True Positives + False Negatives)
- **F1-Score**: Harmonic mean of Precision and Recall
- **ROC-AUC**: Area Under the Receiver Operating Characteristic Curve
- **Classification Report**: Detailed performance metrics

## 📈 Results & Performance Comparison

### Model Performance Summary

Based on the analysis conducted in the notebook, here's the expected performance comparison:

| Algorithm | Approach | Strengths | Limitations |
|-----------|----------|-----------|-------------|
| **K-Means** | Partitioning clustering | - Simple and fast<br>- Good for spherical clusters | - Struggles with imbalanced data<br>- Assumes frauds form distinct clusters |
| **DBSCAN** | Density-based clustering | - Good at finding outliers<br>- No need to specify cluster count<br>- Handles irregular shapes | - Parameter sensitive (eps, min_samples)<br>- May classify too many points as anomalies |
| **Isolation Forest** | Ensemble-based anomaly detection | - **Best ROC-AUC (0.90)**<br>- Designed for anomaly detection<br>- Efficient for high-dimensional data | - Black box model<br>- Less interpretable |

### Key Findings

1. **Class Imbalance Impact**: The severe class imbalance (99.83% normal vs 0.17% fraud) makes accuracy a misleading metric
2. **Best Performer**: Isolation Forest achieved the highest ROC-AUC score of 0.90
3. **Anomaly Detection Advantage**: Methods designed for anomaly detection (DBSCAN, Isolation Forest) outperform traditional clustering (K-Means)
4. **Evaluation Focus**: Precision, Recall, F1-Score, and ROC-AUC provide more meaningful insights than accuracy for this imbalanced dataset

## 📊 Visualization

The project includes several visualizations:
- **Class Distribution**: Bar plot showing the severe imbalance between normal and fraudulent transactions
- **PCA Scatter Plots**: 2D visualization comparing true labels vs predicted clusters
- **Model Comparison**: Visual comparison of clustering results in reduced dimensional space

## 🔍 Key Insights

1. **Unsupervised Feasibility**: Unsupervised methods can detect fraud patterns without labeled training data
2. **Algorithm Selection**: Tree-based anomaly detection (Isolation Forest) performs better than distance-based clustering for this problem
3. **Feature Engineering**: Proper scaling of `Time` and `Amount` features is crucial for model performance
4. **Evaluation Strategy**: Traditional accuracy metrics are inadequate for highly imbalanced datasets

## 🚀 Future Improvements

1. **Hyperparameter Tuning**: Optimize parameters for DBSCAN and Isolation Forest
2. **Feature Engineering**: Create new features from existing ones
3. **Ensemble Methods**: Combine multiple unsupervised algorithms
4. **Semi-supervised Learning**: Incorporate small amounts of labeled data
5. **Real-time Implementation**: Deploy models for real-time fraud detection
6. **Advanced Techniques**: Explore autoencoders and other neural network-based approaches

## 📁 Project Structure

```
credit_card_fraud_detection_unsupervised/
├── CreditCard_Fraud_Clustering.ipynb    # Main analysis notebook
├── creditcard.csv                       # Dataset (download separately)
└── README.md                           # Project documentation
```

## 📝 Usage

1. **Data Loading**: The notebook loads the credit card dataset
2. **Preprocessing**: Scales features and prepares data for clustering
3. **Model Training**: Applies K-Means, DBSCAN, and Isolation Forest
4. **Evaluation**: Compares model performance using appropriate metrics
5. **Visualization**: Creates plots to visualize results and patterns

## 🤝 Contributing

Contributions are welcome! Please feel free to:
- Report bugs or issues
- Suggest new features or improvements
- Submit pull requests

## 📜 License

This project is for educational purposes. Please ensure you comply with the dataset's terms of use from Kaggle.

## 🙏 Acknowledgments

- Dataset provided by Machine Learning Group – ULB via Kaggle
- Scikit-learn library for machine learning algorithms
- Python community for excellent data science libraries

---

*This project demonstrates the application of unsupervised learning techniques for fraud detection in highly imbalanced datasets, showcasing the potential of anomaly detection algorithms in financial security applications.*