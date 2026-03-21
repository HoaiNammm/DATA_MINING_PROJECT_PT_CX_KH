# DATA_MINING_PROJECT_PT_CX_KH — Phân Tích Cảm Xúc Khách Hàng

Bài tập lớn học phần khai phá dữ liệu với đề tài **phân tích cảm xúc khách hàng** (Customer Sentiment Analysis), CNTT, Đại học Đại Nam

Dataset sử dụng cho bài tập lớn này là: Amazon reviews 

Xây dựng một pipeline hoàn chỉnh gồm:

- **Tiền xử lý & Phân tích dữ liệu**: làm sạch dữ liệu, chuyên sâu về text, xử lý thiếu dữ liệu
- **Trích chọn đặc trưng (Feature Engineering)**: TF-IDF, Word2Vec, FastText để đại diện văn bản
- **Khai phá quy tắc kết hợp (Association Rules)**: Apriori để tìm mẫu trong đánh giá
- **Phân cụm (Clustering)**: K-means, HDBSCAN để nhóm khách hàng & ý kiến
- **Phân lớp (Classification)**: Naive Bayes, Logistic Regression, SVM, LSTM để dự đoán cảm xúc
- **Học bán giám sát (Semi-Supervised)**: Label Spreading, Self-Training khi dữ liệu nhãn ít
- **Hồi quy (Regression)**: dự đoán điểm rating/score khách hàng
- **Đánh giá & Báo cáo**: metrics chi tiết, confusion matrix, visualization

Project triển khai theo pipeline **notebook → module hóa trong `src/` → tự động chạy bằng Papermill** để phục vụ cho bài tập lớn & demo quyết định chọn mô hình.

---

## Features

### 1) Tiền Xử Lý & EDA (01_eda.ipynb)
- Load dữ liệu khách hàng từ các nguồn khác nhau (CSV, JSON, …)
- Kiểm tra missing values, kiểu dữ liệu, phân phối
- Làm sạch text: viết thường, xóa dấu câu, xóa stopwords
- Phân tích cảm xúc ban đầu: phân phối rating, tần suất từ khóa
- Visualization: histogram, wordcloud, distribution plots
- Lưu artifacts: cleaned data, EDA report

### 2) Trích Chọn Đặc Trưng (02_preprocess_feature.ipynb)
- Kỹ thuật vectorization:
  - **TF-IDF**: Tạo features từ kinh nghiệm văn bản
  - **Word2Vec / FastText**: Embedding có ngữ cảnh
- Metadata features (độ dài, số từ, số ký tự, …)
- Feature normalization & selection
- Train/test split an toàn (time-based hoặc random)
- Lưu artifacts: feature matrix, scaler/encoder

### 3) Khai Phá Quy Tắc Kết Hợp (03_mining_or_clustering.ipynb)
- **Association Mining (Apriori)**:
  - Tìm quy tắc từ khóa → cảm xúc (confidence, lift)
  - Phân tách positive/negative/neutral sentiments
  - Lưu rules & interpretation
- **Clustering**:
  - K-means: nhóm khách hàng theo ý kiến
  - HDBSCAN: phát hiện cụm tự nhiên + outliers
  - Silhouette analysis, Davies-Bouldin index
  - Lưu clusters + centroids

### 4) Phân Lớp Cảm Xúc (04_modeling.ipynb)
- Baseline models:
  - **Naive Bayes**: nhanh, hiệu quả cho text
  - **Logistic Regression**: đơn giản, interpretable
  - **SVM**: kernel linear/rbf
- Advanced models:
  - **LSTM Neural Network**: kiến trúc PyTorch, embedding layer
  - Cross-validation, hyperparameter tuning
- Đánh giá: Accuracy, Precision/Recall/F1, Confusion Matrix
- Feature importance + LIME explanations (tuỳ chỉnh)
- Lưu artifacts: trained model, metrics, predictions sample

### 5) Học Bán Giám Sát (04b_semi_supervised.ipynb)
- Khi chỉ có **10%–50% dữ liệu được nhãn**:
  - **Label Spreading**: truyền nhãn qua graph k-NN
  - **Self-Training**: tự học từ dự đoán có độ tin cậy cao
- So sánh với supervised learning
- Đánh giá trên dữ liệu test được nhãn
- Lưu artifacts: semi-supervised model, performance curves

### 6) Đánh Giá & Báo Cáo (05_evaluation_report.ipynb)
- Tổng hợp metrics từ tất cả models
- Phân tích kết quả: benchmark, trade-offs
- Visualization comparisons: Accuracy vs. F1, PR curves
- Recommendations cho lựa chọn mô hình thực tế
- Export report (HTML, PDF)

---

## Project Structure

```text
DATA_MINING_PROJECT_PT_CX_KH/
├── data/
│   ├── raw/
│   │   └── [train.csv, test.csv, ...]
│   └── processed/
│       ├── cleaned.parquet
│       ├── features_tfidf.npz
│       ├── features_embedding.npy
│       ├── dataset_for_clf.parquet
│       ├── dataset_for_regression.parquet
│       ├── clf_metrics.json
│       ├── clustering_summary.json
│       ├── association_rules.csv
│       ├── semi_supervised_results.json
│       └── predictions_sample.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocess_feature.ipynb
│   ├── 03_mining_or_clustering.ipynb
│   ├── 04_modeling.ipynb
│   ├── 04b_semi_supervised.ipynb
│   ├── 05_evaluation_report.ipynb
│   ├── test_02.ipynb
│   └── [runs/ - output từ Papermill]
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py          # Load data từ nhiều source
│   │   └── cleanner.py        # Text cleaning & preprocessing
│   ├── features/
│   │   ├── __init__.py
│   │   └── builder.py         # TF-IDF, embedding, feature engineering
│   ├── mining/
│   │   ├── __init__.py
│   │   ├── association.py     # Apriori, quy tắc kết hợp
│   │   ├── anomaly.py         # Detect outliers
│   │   └── clustering.py      # K-means, HDBSCAN
│   ├── models/
│   │   ├── __init__.py
│   │   ├── supervised.py      # Naive Bayes, SVM, Logistic Regression, LSTM
│   │   ├── semi_supervised.py # Label Spreading, Self-Training
│   │   └── forecasting.py     # Regression models
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py         # Accuracy, F1, Confusion Matrix, …
│   │   └── report.py          # Generate report & visualization
│   └── visualization/
│       ├── __init__.py
│       └── plots.py           # Matplotlib, Seaborn plots & Plotly
│
├── configs/
│   └── params.yaml            # Hyperparameters & config tổng hợp
│
├── scripts/
│   |__ run_papermill.py             # Chạy toàn bộ pipeline
│  
│
├── reports/
│   ├── Chapter_02_Phuong_phap_va_trien_khai.md
│   └── FIGURES_ANALYSIS.md
│
├── requirements.txt
├── README.md
└── README_COMPLETE.md
```

---

## Installation

```bash
# Clone repo hoặc tải project
cd DATA_MINING_PROJECT_PT_CX_KH

# Tạo Python virtual environment (tuỳ chọn nhưng khuyến khích)
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# Cài đặt dependencies
pip install -r requirements.txt

# (Tuỳ chọn) Tải NLTK data cho stopwords
python -c "import nltk; nltk.download('stopwords')"
```

---

## Data Preparation

### 1. Đặt file dữ liệu thô vào:

```bash
data/raw/
├── train.csv            # File training chính (review, rating, …)
├── test.csv             # File test (không có nhãn hoặc có nhãn)
└── [other sources]      # JSON, DB export, …
```

**Định dạng mong đợi** (ít nhất):
```csv
id, review_text, rating, customer_id, date
1, "Sản phẩm rất tốt!", 5, cust_001, 2024-01-01
2, "Không hài lòng với chất lượng", 2, cust_002, 2024-01-02
```

### 2. File được tạo tự động vào `data/processed/` sau khi chạy pipeline:

```bash
data/processed/
├── cleaned.parquet              # Dữ liệu đã làm sạch
├── features_tfidf.npz           # TF-IDF matrix (sparse)
├── features_embedding.npy       # Embedding vectors (dense)
├── dataset_for_clf.parquet      # Train/test cho classification
├── dataset_for_regression.parquet
├── clf_metrics.json             # Classification metrics
├── clustering_summary.json
├── association_rules.csv
├── semi_supervised_results.json
└── predictions_sample.csv
```

---

## Run Pipeline

### Chạy Toàn Bộ (Recommended)

```bash
python scripts/run_papermill.py
```

Kết quả sinh ra notebooks chạy trong `notebooks/runs/` + artifacts trong `data/processed/`.


---

## Changing Parameters

Tất cả tham số có thể thay đổi được trực tiếp trong file **`scripts/run_papermill.py`**. Dưới đây là danh sách các tham số theo từng giai đoạn:

### 1) EDA - Exploratory Data Analysis (01_eda.ipynb)

```python
parameters=dict(
    DATA_PATH="data/raw/train.csv",           # Path to training data
    TEST_PATH="data/raw/test.csv",            # Path to test data
    OUTPUT_DIR="outputs",                     # Output directory
    FIGURES_DIR="outputs/figures",            # Figures output directory
    RANDOM_SEED=42,                           # Random seed
    SAMPLE_SIZE=50000,                        # Sample size (None = full data)
)
```

### 2) Preprocessing & Feature Engineering (02_preprocess_feature.ipynb)

```python
parameters=dict(
    TRAIN_DATA_PATH="data/processed/train_cleaned.csv",  # Cleaned training data
    TEST_DATA_PATH="data/processed/test_cleaned.csv",    # Cleaned test data
    MAX_FEATURES=1000,                        # Max features for TF-IDF
    NGRAM_RANGE=[1, 2],                       # N-gram range
    MIN_DF=2,                                 # Minimum document frequency
    MAX_DF=0.90,                              # Maximum document frequency
    RANDOM_SEED=42,                           # Random seed
    PLOT_TFIDF=True,                          # Plot TF-IDF results
    PLOT_WORDCLOUD=True,                      # Plot wordcloud
    TFIDF_CONFIGS=[],                         # TF-IDF configs (empty = use MAX_FEATURES)
)
```

### 3) Association Rules Mining & Clustering (03_mining_or_clustering.ipynb)

```python
parameters=dict(
    TFIDF_DATA_PATH="data/processed/X_train_tfidf.npy",        # TF-IDF matrix
    FEATURES_PATH="data/processed/feature_names.npy",          # Feature names
    # -------- Apriori Parameters --------
    MIN_SUPPORT=0.02,                         # Minimum support
    MIN_CONFIDENCE=0.4,                       # Minimum confidence
    MIN_LIFT=1.2,                             # Minimum lift
    SUPPORT_RANGE=[0.02, 0.05, 0.08],         # Support values to test
    CONFIDENCE_RANGE=[0.4, 0.6, 0.8],         # Confidence values to test
    SWEEP_ASSOCIATION=True,                   # Enable association sweep
    # -------- Clustering Parameters --------
    N_CLUSTERS_KMEANS=5,                      # Number of K-means clusters
    K_RANGE=[2, 3, 4, 5, 6, 7, 8],            # K values to test
    SWEEP_K=True,                             # Enable k sweep
    MIN_CLUSTER_SIZE=50,                      # Min cluster size for HDBSCAN
    RANDOM_SEED=42,                           # Random seed
    PLOT_CLUSTERING=True,                     # Plot clustering results
    PLOT_ASSOCIATION_RULES=True,              # Plot association rules
)
```

### 4) Supervised Classification (04_modeling.ipynb)

```python
parameters=dict(
    X_TRAIN_PATH="data/processed/X_train_tfidf.npy",   # Training features
    X_TEST_PATH="data/processed/X_test_tfidf.npy",     # Test features
    Y_TRAIN_PATH="data/processed/y_train.npy",         # Training labels
    Y_TEST_PATH="data/processed/y_test.npy",           # Test labels
    TEST_SIZE=0.2,                            # Test size ratio
    RANDOM_SEED=42,                           # Random seed
    # -------- Plotting Options --------
    PLOT_CONFUSION_MATRIX=True,               # Plot confusion matrix
    PLOT_LEARNING_CURVES=True,                # Plot learning curves
    PLOT_ROC_CURVES=True,                     # Plot ROC curves
    # -------- Hyperparameter Tuning --------
    NB_ALPHAS=[0.1, 0.5, 1.0, 2.0],          # Naive Bayes alpha values
    LR_C_VALUES=[0.01, 0.1, 1.0, 10.0],      # Logistic Regression C values
    SVM_C_VALUES=[0.1, 1.0, 10.0],           # SVM C values
    SWEEP_SAMPLE=20000,                       # Sample size for hyperparameter sweep
)
```

### 5) Semi-Supervised Learning (04b_semi_supervised.ipynb)

```python
parameters=dict(
    X_TRAIN_PATH="data/processed/X_train_tfidf.npy",   # Training features
    Y_TRAIN_PATH="data/processed/y_train.npy",         # Training labels
    LABEL_PERCENTAGES=[0.1, 0.2, 0.5, 0.8],           # Percentages of labeled data to test
    RANDOM_SEED=42,                           # Random seed
    PLOT_PSEUDO_LABELS=True,                  # Plot pseudo labels
    PLOT_LEARNING_CURVES=True,                # Plot learning curves
)
```

### 6) Final Evaluation & Report (05_evaluation_report.ipynb)

```python
parameters=dict(
    RESULTS_DIR="outputs",                    # Results directory
    MODELS_DIR="outputs/models",              # Models directory
    FIGURES_DIR="outputs/figures",            # Figures directory
    PLOT_FINAL_REPORT=True,                   # Generate final report
)
```

---

### Changing Parameters

Các tham số có thể chỉnh trong `scripts/run_papermill.py`:

#### EDA (01_eda.ipynb)
```python
DATA_PATH="data/raw/train.csv"              # Path to training data
TEST_PATH="data/raw/test.csv"               # Path to test data
OUTPUT_DIR="outputs"                        # Output directory
FIGURES_DIR="outputs/figures"               # Figures output directory
RANDOM_SEED=42                              # Random seed
SAMPLE_SIZE=50000                           # Sample size (None = full data)
```

#### Feature Engineering (02_preprocess_feature.ipynb)
```python
TRAIN_DATA_PATH="data/processed/train_cleaned.csv"    # Cleaned training data
TEST_DATA_PATH="data/processed/test_cleaned.csv"      # Cleaned test data
MAX_FEATURES=1000                           # Max features for TF-IDF
NGRAM_RANGE=[1, 2]                          # N-gram range
MIN_DF=2                                    # Minimum document frequency
MAX_DF=0.90                                 # Maximum document frequency
PLOT_TFIDF=True                             # Plot TF-IDF results
PLOT_WORDCLOUD=True                         # Plot wordcloud
```

#### Association Rules & Clustering (03_mining_or_clustering.ipynb)
```python
MIN_SUPPORT=0.02                            # Minimum support
MIN_CONFIDENCE=0.4                          # Minimum confidence
MIN_LIFT=1.2                                # Minimum lift
SUPPORT_RANGE=[0.02, 0.05, 0.08]            # Support values to test
CONFIDENCE_RANGE=[0.4, 0.6, 0.8]            # Confidence values to test
SWEEP_ASSOCIATION=True                      # Enable association sweep
N_CLUSTERS_KMEANS=5                         # Number of K-means clusters
K_RANGE=[2, 3, 4, 5, 6, 7, 8]               # K values to test
SWEEP_K=True                                # Enable k sweep
MIN_CLUSTER_SIZE=50                         # Min cluster size for HDBSCAN
```

#### Classification (04_modeling.ipynb)
```python
TEST_SIZE=0.2                               # Test size ratio
PLOT_CONFUSION_MATRIX=True                  # Plot confusion matrix
PLOT_LEARNING_CURVES=True                   # Plot learning curves
PLOT_ROC_CURVES=True                        # Plot ROC curves
NB_ALPHAS=[0.1, 0.5, 1.0, 2.0]             # Naive Bayes alpha values
LR_C_VALUES=[0.01, 0.1, 1.0, 10.0]         # Logistic Regression C values
SVM_C_VALUES=[0.1, 1.0, 10.0]              # SVM C values
SWEEP_SAMPLE=20000                          # Sample size for hyperparameter sweep
```

#### Semi-Supervised Learning (04b_semi_supervised.ipynb)
```python
LABEL_PERCENTAGES=[0.1, 0.2, 0.5, 0.8]     # Percentages of labeled data to test
PLOT_PSEUDO_LABELS=True                     # Plot pseudo labels
PLOT_LEARNING_CURVES=True                   # Plot learning curves
```

#### Evaluation & Report (05_evaluation_report.ipynb)
```python
RESULTS_DIR="outputs"                       # Results directory
MODELS_DIR="outputs/models"                 # Models directory
FIGURES_DIR="outputs/figures"               # Figures directory
PLOT_FINAL_REPORT=True                      # Generate final report
```

Hoặc sửa trực tiếp trong `scripts/run_papermill.py` và chạy lại:

```bash
python scripts/run_papermill.py
```

---

## Visualization & Results

### 01_eda.ipynb
- Kiểm tra missingness, phân phối, trend
- Wordcloud positive/negative sentiments
- Rating distribution
- Gợi ý về class imbalance & data quality

### 02_preprocess_feature.ipynb
- Feature matrix stats
- TF-IDF top terms
- Embedding visualization (t-SNE/PCA)

### 03_mining_or_clustering.ipynb
- Association rules Top-10
- Cluster composition & centroids
- Silhouette scores, Davies-Bouldin index
- Cluster visualization

### 04_modeling.ipynb
- Classification metrics: Accuracy, Precision, Recall, F1
- Confusion Matrix heatmap
- ROC-AUC curves nếu có
- Feature importance (model-dependent)
- Prediction samples

### 04b_semi_supervised.ipynb
- Learning curve: accuracy vs. labeled fraction
- Comparison semi-supervised vs. supervised
- Label propagation visualization

### 05_evaluation_report.ipynb
- Model comparison dashboard
- Trade-off analysis
- Final recommendations

**Export report:**
```bash
jupyter nbconvert notebooks/runs/05_evaluation_report_run.ipynb --to html
```

---

## Practical Application

Thiết kế bài tập lớn **end-to-end**:

1. **EDA & Preprocessing** → Hiểu dữ liệu, làm sạch text
2. **Feature Engineering** → Đại diện văn bản bằng vectors
3. **Association Mining** → Tìm mẫu quy tắc (Apriori)
4. **Clustering** → Nhóm khách hàng & ý kiến
5. **Classification** → Dự đoán cảm xúc dựa trên text
6. **Semi-Supervised** → Tiết kiệm dữ liệu nhãn
7. **Evaluation** → Chọn mô hình tốt nhất cho business

**Demo cho ra quyết định mô hình** dựa trên:
- Accuracy & F1-score
- Interpretability (Naive Bayes vs. LSTM)
- Computational cost (SVM vs. LSTM)
- Business requirements (precision vs. recall)

---

## Tech Stack

| Công Nghệ | Mục Đích |
|-----------|---------|
| **Python** | Ngôn ngữ chính |
| **Pandas** | Xử lý dữ liệu tabular |
| **NumPy** | Tính toán số học |
| **Scikit-learn** | Classical ML models & preprocessing |
| **PyTorch** | LSTM neural networks |
| **NLTK** | Text tokenization & stopwords |
| **Gensim** | Word2Vec, FastText embeddings |
| **MLxtend** | Apriori, association rules |
| **HDBSCAN** | Density-based clustering |
| **XGBoost** | Gradient boosting (tuỳ chọn) |
| **Matplotlib & Seaborn** | Static data visualization |
| **WordCloud** | Text visualization |
| **Papermill** | Automate notebook execution |
| **PyYAML** | Configuration management |
| **Jupyter** | Interactive notebooks |

---

## Project Workflow

```
01_eda.ipynb
    ↓ (cleaned data)
02_preprocess_feature.ipynb
    ├─ → 03_mining_or_clustering.ipynb (Apriori + K-means/HDBSCAN)
    │
    └─ → 04_modeling.ipynb (Classification: NB, LR, SVM, LSTM)
          ↓
        04b_semi_supervised.ipynb (Label Spreading, Self-Training)
          ↓
        05_evaluation_report.ipynb (Compare & recommend)
```

**Tự động hóa:**
```bash
Papermill chạy tất cả notebooks → sinh ra HTML reports & artifacts
```
---

## Author

**Project Bài Tập Lớn** được thực hiện bởi:
Đinh Hoài Nam
Lưu Thế Hưng
Đỗ Trung Kiên
---

## 📝 Ghi Chú Quan Trọng

- ⚠️ **First run**: Notebook 02 sẽ tính TF-IDF (có thể chậm)
- ⚠️ **Memory**: Không nên sử dụng full dataset để train

## License

MIT — Sử dụng tự do cho mục đích nghiên cứu, học thuật và ứng dụng nội bộ.

---


