# BÁO CÁO ĐỀ TÀI: PHÂN TÍCH CẢM XÚC KHÁCH HÀNG TỪ ĐÁNH GIÁ SẢN PHẨM AMAZON

**Trường**: CNTT - Đại học Đại Nam  
**Ngày hoàn thành**: 15/01/2026

---

# Chương 1: Giới thiệu

## 1.1 Bối cảnh nghiên cứu

Trong bối cảnh thương mại điện tử phát triển mạnh mẽ, việc phân tích ý kiến khách hàng từ các đánh giá trực tuyến trở thành một nhu cầu cấp thiết. Với hàng triệu bài đánh giá được đăng tải mỗi ngày trên các nền tảng như Amazon, việc tự động hóa quá trình phân tích cảm xúc giúp doanh nghiệp:

- Hiểu rõ hơn về phản hồi của khách hàng
- Phát hiện sớm các vấn đề về sản phẩm/dịch vụ
- Đưa ra quyết định kinh doanh dựa trên dữ liệu
- Cải thiện trải nghiệm khách hàng

Khai phá dữ liệu (Data Mining) cung cấp các phương pháp và kỹ thuật hiệu quả để trích xuất thông tin có giá trị từ lượng lớn dữ liệu văn bản phi cấu trúc.

## 1.2 Lý do chọn đề tài

Đề tài được lựa chọn dựa trên các lý do sau:

1. **Tính ứng dụng cao**: Phân tích cảm xúc có ứng dụng rộng rãi trong thương mại điện tử, marketing, và quản lý thương hiệu.

2. **Đa dạng kỹ thuật khai phá**: Cho phép áp dụng nhiều thuật toán khai phá dữ liệu khác nhau (phân lớp, phân cụm, luật kết hợp, học bán giám sát).

3. **Dữ liệu phong phú**: Tập dữ liệu Amazon Reviews cung cấp lượng lớn đánh giá thực tế với nhiều đặc trưng đa dạng.

4. **Thách thức kỹ thuật**: Xử lý ngôn ngữ tự nhiên (NLP) đặt ra nhiều thách thức thú vị về tiền xử lý, biểu diễn văn bản, và mô hình hóa.

## 1.3 Mục tiêu nghiên cứu

### 1.3.1 Mục tiêu tổng quát

Xây dựng hệ thống phân tích cảm xúc toàn diện sử dụng **5 thuật toán khai phá dữ liệu** để phân tích đánh giá sản phẩm Amazon và trích xuất thông tin hữu ích về khách hàng.

### 1.3.2 Mục tiêu cụ thể

| STT | Mục tiêu | Phương pháp |
|-----|----------|-------------|
| 1 | Khai thác luật kết hợp từ đánh giá tích cực/tiêu cực | Thuật toán Apriori |
| 2 | Phân cụm đánh giá theo chủ đề | K-Means, HDBSCAN |
| 3 | Phân lớp cảm xúc (tích cực/tiêu cực) | Naive Bayes, Logistic Regression, SVM |
| 4 | Đánh giá hiệu quả học bán giám sát với dữ liệu có nhãn hạn chế | Label Spreading, Self-Training |
| 5 | Dự đoán điểm rating từ nội dung văn bản | Ridge, SVR, XGBoost Regression |

## 1.4 Mô tả tập dữ liệu Amazon Reviews

### 1.4.1 Tổng quan tập dữ liệu

Tập dữ liệu sử dụng trong đề tài là Amazon Product Reviews, bao gồm các đánh giá sản phẩm từ nền tảng Amazon.

| Thông số | Giá trị |
|----------|---------|
| **Tổng số mẫu** | 50,000 đánh giá |
| **Đánh giá tích cực** | 25,506 (51.0%) |
| **Đánh giá tiêu cực** | 24,494 (49.0%) |
| **Phạm vi rating** | 1-2 (phân lớp nhị phân) |
| **Độ dài trung bình** | 44 token (trung vị: 39, phạm vi: 5-278) |
| **Kích thước từ vựng** | 67,560 từ duy nhất (sau làm sạch) |

### 1.4.2 Đặc điểm dữ liệu

- **Phân bố cân bằng**: Tỷ lệ negative/positive gần 1:1, thuận lợi cho huấn luyện mô hình
- **Đa dạng sản phẩm**: Bao gồm đánh giá sách, phim, nhạc, DVD và sản phẩm khác
- **Ngôn ngữ tự nhiên**: Chứa tiếng lóng, emoji, lỗi chính tả, biểu cảm mạnh

### 1.4.3 Phân chia dữ liệu

| Tập dữ liệu | File | Mục đích |
|-------------|------|----------|
| **Training set** | `train.csv` | Huấn luyện mô hình |
| **Test set** | `test.csv` | Đánh giá hiệu suất |

## 1.5 Cấu trúc báo cáo

Báo cáo được tổ chức thành 3 chương:

- **Chương 1: Giới thiệu** (Chương hiện tại) - Trình bày bối cảnh, lý do chọn đề tài, mục tiêu nghiên cứu và mô tả tập dữ liệu.

- **Chương 2: Phương pháp và triển khai khai phá dữ liệu** - Trình bày chi tiết quy trình khai phá dữ liệu, bao gồm tiền xử lý, biểu diễn văn bản, các thuật toán áp dụng và phương pháp đánh giá.

- **Chương 3: Kết luận và hướng phát triển** - Tổng kết kết quả, đánh giá hạn chế và đề xuất hướng mở rộng.

---

# Chương 2: Phương pháp và Triển khai Khai phá Dữ liệu

## 2.1 Tổng quan quy trình

Quy trình khai phá dữ liệu trong đề tài tuân theo mô hình CRISP-DM (Cross-Industry Standard Process for Data Mining) với các giai đoạn:

```
Dữ liệu thô → Tiền xử lý → Biểu diễn văn bản → Khai phá dữ liệu → Đánh giá → Triển khai
```

### 2.1.1 Cấu trúc dự án

Dự án được tổ chức theo cấu trúc module hóa để đảm bảo tính dễ bảo trì và mở rộng:

```
DATA_MINING_PROJECT_PT_CX_KH/
├── data/
│   ├── raw/                    # train.csv, test.csv (Original data)
│   └── processed/              # Cleaned data & computed features
│
├── notebooks/                  # 5 Jupyter Notebooks (Main Analysis)
│   ├── 01_eda.ipynb           # Exploratory Data Analysis
│   ├── 02_preprocess_feature.ipynb   # TF-IDF & Feature Engineering
│   ├── 03_mining_or_clustering.ipynb # Association Rules + Clustering
│   ├── 04_modeling.ipynb       # Classification & Semi-Supervised
│   ├── 04b_semi_supervised.ipynb    # Detailed SSL & Learning Curves
│   └── 05_evaluation_report.ipynb   # Regression & Final Report
│
├── src/                        # Python Modules
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py           # Data loading
│   │   └── cleanner.py         # Text preprocessing & cleaning
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── builder.py          # TF-IDF, Word2Vec, Topic Modeling
│   │
│   ├── mining/
│   │   ├── __init__.py
│   │   ├── association.py      # Apriori & Sentiment Rules
│   │   ├── clustering.py       # K-Means, HDBSCAN, Silhouette
│   │   └── anomaly.py          # (placeholder)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── supervised.py       # NB, LogReg, SVM, LSTM
│   │   ├── semi_supervised.py  # Label Spreading, Self-Training
│   │   └── forecasting.py      # Ridge, SVR, XGBoost Regression
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py          # Classification & Regression Metrics
│   │   └── report.py           # Report Generation
│   │
│   └── visualization/
│       ├── __init__.py
│       └── plots.py            # All visualizations & plots
│
├── outputs/
│   ├── figures/                # PNG images (visualizations)
│   ├── models/                 # Saved models (if exported)
│   └── tables/                 # Text reports & CSV results
│
├── configs/
│   └── params.yaml             # All hyperparameters
│
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── scripts/
    └── run_papermill.py        # (optional) Automated notebook execution
```

#### Mô tả chi tiết các thành phần:

| Thư mục/Module | Mô tả |
|----------------|-------|
| `data/raw/` | Chứa dữ liệu gốc `train.csv`, `test.csv` |
| `data/processed/` | Dữ liệu đã làm sạch, ma trận TF-IDF, nhãn phân cụm |
| `notebooks/` | 6 Jupyter Notebooks thực hiện toàn bộ quy trình phân tích |
| `src/data/` | Module load (`loader.py`) và làm sạch dữ liệu (`cleanner.py`) |
| `src/features/` | Module trích xuất đặc trưng: TF-IDF, Word2Vec, LDA (`builder.py`) |
| `src/mining/` | Module khai phá: Apriori (`association.py`), K-Means/HDBSCAN (`clustering.py`) |
| `src/models/` | Module mô hình: phân lớp (`supervised.py`), bán giám sát (`semi_supervised.py`), hồi quy (`forecasting.py`) |
| `src/evaluation/` | Module đánh giá (`metrics.py`) và sinh báo cáo (`report.py`) |
| `src/visualization/` | Module trực quan hóa dữ liệu (`plots.py`) |
| `outputs/figures/` | Các biểu đồ và hình ảnh kết quả (PNG) |
| `outputs/tables/` | Báo cáo dạng text và CSV |
| `configs/params.yaml` | Cấu hình tất cả hyperparameters |

---

## 2.2 Tiền xử lý dữ liệu

### 2.2.1 Pipeline làm sạch văn bản 20 bước

Đề tài triển khai một pipeline tiền xử lý toàn diện với 20 bước xử lý, được thiết kế đặc biệt cho dữ liệu đánh giá khách hàng:

#### A. Xử lý ký tự đặc biệt

| Bước | Mô tả | Ví dụ |
|------|-------|-------|
| **Ký tự điều khiển** | Loại bỏ/chuẩn hóa `\r\n\t\f\v` | `"text\r\n"` → `"text "` |
| **HTML/Code** | Loại bỏ thẻ HTML và code block | `<b>text</b>` → `text <code>` |
| **URLs & Emails** | Thay thế bằng token đại diện | `http://...` → `<url>` |

#### B. Xử lý biểu cảm

| Bước | Mô tả | Ví dụ |
|------|-------|-------|
| **Emoji/Emoticons** | Chuẩn hóa biểu tượng cảm xúc | `:)` → `<smile>`, `❤️` → `<heart>` |
| **CHỮ IN HOA** | Phát hiện từ ALL-CAPS | `"AMAZING"` → `"amazing <caps_emphasis>"` |
| **Dấu câu lặp** | Nhận diện nhấn mạnh | `!!!` → `<exclaim_emphasis>` |
| | | `???` → `<question_emphasis>` |
| | | `...` → `<ellipsis>` |

#### C. Xử lý ngôn ngữ

| Bước | Mô tả | Chi tiết |
|------|-------|----------|
| **Sửa lỗi chính tả** | Từ điển sửa lỗi phổ biến | `"definately"` → `"definitely"` |
| **Phát hiện sự né tránh** | Nhận diện từ ngữ không chắc chắn | `"maybe"`, `"supposedly"` → `<hedging>` |
| **Từ lặp lại** | Phát hiện nhấn mạnh bằng lặp từ | `"very very very"` → `<repeat>` |

#### D. Tokenization và Lemmatization

```
Pipeline xử lý:
Raw Text → Tokenization → Lemmatization → Stopword Removal → Clean Text
         ↳ NLTK Tokenizer  ↳ WordNetLemmatizer  ↳ Giữ lại phủ định
```

**Đặc điểm quan trọng:**
- **Bảo toàn từ phủ định**: Các từ như `not`, `never`, `no`, `n't` được giữ lại vì chúng quan trọng cho phân tích cảm xúc
- **Lọc theo độ dài**: Loại bỏ đánh giá có ít hơn 3 hoặc nhiều hơn 500 token
- **Phát hiện ngôn ngữ**: Đánh dấu văn bản có hơn 15% ký tự non-ASCII

### 2.2.2 Cấu trúc dữ liệu đầu ra

Sau khi tiền xử lý, mỗi mẫu dữ liệu bao gồm:

| Thuộc tính | Mô tả |
|------------|-------|
| `cleaned_text` | Văn bản đã làm sạch |
| `sentiment` | Nhãn nhị phân (0/1) |
| `sentiment_label` | Nhãn cảm xúc (positive/negative) |
| `token_count` | Số lượng token |

---

## 2.3 Phương pháp biểu diễn văn bản

### 2.3.1 TF-IDF Vectorization (Phương pháp chính)

**TF-IDF (Term Frequency-Inverse Document Frequency)** được sử dụng làm phương pháp biểu diễn chính với các tham số:

| Tham số | Giá trị | Mô tả |
|---------|---------|-------|
| `max_features` | 1,000 | Giới hạn từ vựng |
| `ngram_range` | (1, 2) | Unigrams + Bigrams |
| `min_df` | 2 | Từ xuất hiện trong ≥2 tài liệu |
| `max_df` | 0.8 | Từ xuất hiện trong ≤80% tài liệu |

**Công thức TF-IDF:**

$$TF\text{-}IDF(t,d) = TF(t,d) \times IDF(t)$$

Trong đó:
- $TF(t,d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}$ (Tần suất từ t trong tài liệu d)
- $IDF(t) = \log\frac{N}{df_t}$ (Tần suất nghịch đảo của tài liệu)

**Đặc điểm đầu ra:**
- **Kích thước vector**: (50,000, 1,000)
- **Độ thưa**: 97.7% (ma trận thưa, mật độ thấp)

### 2.3.2 Word2Vec Embeddings (Phương pháp bổ sung)

| Tham số | Giá trị |
|---------|---------|
| **Số chiều embedding** | 100 |
| **Kích thước cửa sổ** | 5 |
| **Mô hình** | Skip-gram (sg=1) |
| **Số từ tối thiểu** | 2 |

Vector cấp tài liệu được tính bằng trung bình cộng các vector từ:

$$\vec{d} = \frac{1}{|d|} \sum_{w \in d} \vec{w}$$

### 2.3.3 Latent Dirichlet Allocation (LDA)

| Tham số | Giá trị |
|---------|---------|
| **Số chủ đề** | 5 |
| **Số vòng lặp tối đa** | 10 |
| **Max features** | 1,000 |

LDA tạo ra phân bố chủ đề cho mỗi tài liệu, hữu ích cho việc phân tích nội dung và phân cụm.

---

## 2.4 Các thuật toán khai phá dữ liệu

### 2.4.1 Phân lớp (Classification)

#### A. Logistic Regression

**Cấu hình:**
- Hệ số regularization: $C = 1.0$
- Số vòng lặp tối đa: 500
- Solver: `lbfgs`

**Công thức:**

$$P(y=1|x) = \sigma(w^T x + b) = \frac{1}{1 + e^{-(w^T x + b)}}$$

Hàm mất mát (Cross-Entropy Loss):

$$L = -\frac{1}{n}\sum_{i=1}^{n}[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

#### B. Naive Bayes (Multinomial)

**Cấu hình:**
- Tham số làm mịn Laplace: $\alpha = 1.0$

**Công thức Bayes:**

$$P(c|d) = \frac{P(d|c) \cdot P(c)}{P(d)}$$

Với giả định độc lập:

$$P(d|c) = \prod_{i=1}^{n} P(w_i|c)$$

#### C. Support Vector Machine (SVM)

**Cấu hình:**
- Kernel: Linear (LinearSVC)
- Hệ số regularization: $C = 1.0$
- Số vòng lặp tối đa: 2,000
- Hỗ trợ xác suất: CalibratedClassifierCV

**Hàm tối ưu:**

$$\min_{w,b} \frac{1}{2}||w||^2 + C\sum_{i=1}^{n}\max(0, 1 - y_i(w^T x_i + b))$$

### 2.4.2 Phân cụm (Clustering)

#### A. K-Means Clustering

**Cấu hình:**

| Tham số | Giá trị |
|---------|---------|
| `n_clusters` | 5 |
| `init` | k-means++ |
| `max_iter` | 300 |
| `n_init` | 10 |

**Thuật toán:**

1. Khởi tạo $k$ centroids ngẫu nhiên
2. Gán mỗi điểm vào cluster có centroid gần nhất
3. Cập nhật centroid = trung bình các điểm trong cluster
4. Lặp lại bước 2-3 cho đến khi hội tụ

**Hàm mục tiêu:**

$$J = \sum_{j=1}^{k}\sum_{x_i \in C_j} ||x_i - \mu_j||^2$$

#### B. HDBSCAN Clustering

**Cấu hình:**

| Tham số | Giá trị |
|---------|---------|
| `min_cluster_size` | 10 |
| `min_samples` | 5 |
| `metric` | euclidean |

**Ưu điểm:**
- Dựa trên mật độ, không cần xác định số cluster trước
- Xác định điểm nhiễu (label = -1)
- Phát hiện cluster có hình dạng bất kỳ

### 2.4.3 Luật kết hợp (Association Rule Mining)

#### Thuật toán Apriori

**Cấu hình:**

| Tham số | Giá trị | Ý nghĩa |
|---------|---------|---------|
| `min_support` | 0.05 | Itemset xuất hiện trong ≥5% giao dịch |
| `min_confidence` | 0.6 | Luật có độ tin cậy ≥60% |
| `min_lift` | 1.2 | Luật tốt hơn ≥20% so với ngẫu nhiên |
| `max_len` | 3 | Độ dài itemset tối đa |
| `vocab_size` | 200 | Giới hạn từ vựng |

**Các độ đo:**

- **Support (Độ hỗ trợ):**
$$support(A \Rightarrow B) = \frac{|A \cup B|}{N}$$

- **Confidence (Độ tin cậy):**
$$confidence(A \Rightarrow B) = \frac{support(A \cup B)}{support(A)}$$

- **Lift (Độ nâng):**
$$lift(A \Rightarrow B) = \frac{confidence(A \Rightarrow B)}{support(B)}$$

**Chiến lược khai thác:**
- Luật được khai thác riêng biệt cho từng lớp cảm xúc (Positive/Negative)
- Mỗi lớp lấy mẫu 10,000 đánh giá

### 2.4.4 Học bán giám sát (Semi-Supervised Learning)

#### A. Label Spreading

**Cấu hình:**
- Alpha (trọng số chuyển đổi): $\alpha = 0.2$
- Số vòng lặp tối đa: 100

**Nguyên lý:** Lan truyền nhãn qua đồ thị tương tự, các điểm tương tự có xu hướng có cùng nhãn.

**Công thức cập nhật:**

$$F^{(t+1)} = \alpha S F^{(t)} + (1-\alpha)Y$$

Trong đó:
- $F$ là ma trận nhãn dự đoán
- $S$ là ma trận tương tự chuẩn hóa
- $Y$ là ma trận nhãn ban đầu

#### B. Self-Training

**Cấu hình:**

| Tham số | Giá trị |
|---------|---------|
| **Base estimator** | Logistic Regression |
| **Ngưỡng tin cậy** | 0.8 |
| **Số vòng lặp tối đa** | 20 |

**Thuật toán:**

```
1. Huấn luyện mô hình trên dữ liệu có nhãn
2. Dự đoán nhãn cho dữ liệu không có nhãn
3. Chọn các mẫu có độ tin cậy ≥ 80%
4. Thêm pseudo-labels vào tập huấn luyện
5. Lặp lại đến khi hội tụ hoặc đạt max iterations
```

### 2.4.5 Hồi quy dự đoán rating

#### Các mô hình hồi quy

| Mô hình | Mô tả |
|---------|-------|
| **Linear Regression** | Hồi quy tuyến tính cơ bản |
| **Ridge Regression** | Hồi quy với L2 regularization |
| **SVR** | Support Vector Regression |
| **XGBoost** | Gradient Boosting ensemble |

---

## 2.5 Phương pháp đánh giá

### 2.5.1 Độ đo đánh giá phân lớp

| Độ đo | Công thức | Ý nghĩa |
|-------|-----------|---------|
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | Tỷ lệ dự đoán đúng tổng thể |
| **Precision** | $\frac{TP}{TP + FP}$ | Trong các dự đoán positive, bao nhiêu đúng |
| **Recall** | $\frac{TP}{TP + FN}$ | Trong các mẫu thực sự positive, bao nhiêu được phát hiện |
| **F1-Score** | $2 \cdot \frac{Precision \cdot Recall}{Precision + Recall}$ | Trung bình điều hòa của Precision và Recall |

**Ma trận nhầm lẫn (Confusion Matrix):**

|  | Predicted Positive | Predicted Negative |
|--|---------------------|---------------------|
| **Actual Positive** | True Positive (TP) | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN) |

### 2.5.2 Độ đo đánh giá phân cụm

**Silhouette Score:**

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Trong đó:
- $a(i)$: Khoảng cách trung bình đến các điểm trong cùng cluster
- $b(i)$: Khoảng cách trung bình đến các điểm trong cluster gần nhất khác

**Phạm vi:** [-1, 1]
- Giá trị > 0.5: Phân cụm tốt
- Giá trị gần 0: Các cluster chồng lấp
- Giá trị < 0: Điểm có thể thuộc sai cluster

### 2.5.3 Độ đo đánh giá hồi quy (Rating Prediction)

| Độ đo | Công thức |
|-------|-----------|
| **MAE** | $\frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$ |
| **RMSE** | $\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$ |
| **R² Score** | $1 - \frac{SS_{res}}{SS_{tot}} = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ |

---

## 2.6 Thiết kế thử nghiệm

### 2.6.1 Môi trường thực nghiệm

- **Ngôn ngữ lập trình**: Python 3.x
- **Thư viện chính**: Scikit-learn, NLTK, MLxtend, Gensim, XGBoost
- **Dữ liệu**: 50,000 mẫu, chia 80/20 train/test

### 2.6.2 Quy trình thực nghiệm

| Giai đoạn | Notebook | Mô tả |
|-----------|----------|-------|
| **EDA** | `01_eda.ipynb` | Phân tích khám phá dữ liệu |
| **Tiền xử lý** | `02_preprocess_feature.ipynb` | Làm sạch & trích xuất TF-IDF |
| **Khai phá** | `03_mining_or_clustering.ipynb` | Apriori + K-Means/HDBSCAN |
| **Phân lớp** | `04_modeling.ipynb` | NB, LogReg, SVM |
| **Bán giám sát** | `04b_semi_supervised.ipynb` | Label Spreading, Self-Training |
| **Đánh giá** | `05_evaluation_report.ipynb` | Hồi quy + Tổng hợp kết quả |

### 2.6.3 Kết quả thực nghiệm

#### A. Kết quả phân lớp

| Mô hình | Accuracy | F1-Macro |
|---------|----------|----------|
| **Logistic Regression** | **86.03%** | **0.8603** |
| SVM (LinearSVC) | 85.98% | 0.8598 |
| Naive Bayes | 83.05% | 0.8304 |

**Ma trận nhầm lẫn - Logistic Regression (Mô hình tốt nhất):**

|  | Predicted Negative | Predicted Positive |
|--|---------------------|---------------------|
| **Actual Negative** | 21,067 | 3,559 |
| **Actual Positive** | 3,426 | 21,948 |

#### B. Kết quả phân cụm (K-Means, k=5)

| Cluster | Kích thước | Top Terms | Giải nghĩa |
|---------|------------|-----------|------------|
| Cluster 0 | 2,469 | book, read, not | **Đánh giá sách** |
| Cluster 1 | 1,160 | movie, film | **Đánh giá phim** |
| Cluster 2 | 656 | dvd, caps_emphasis | **DVD/Media** |
| Cluster 3 | 4,806 | not, one, great | **Sản phẩm chung** |
| Cluster 4 | 909 | album, cd, song | **Âm nhạc** |

#### C. Kết quả luật kết hợp

**Top luật tích cực:**
- `read, not → book` (Confidence: 82.5%, Lift: 2.50)
- `cd → <caps_emphasis>` (Confidence: 78.3%, Lift: 2.43)

**Top luật tiêu cực:**
- `author → book` (Confidence: 87.7%, Lift: 2.89)
- `would, <hedging> → not` (Confidence: 65.8%, Lift: 1.24)

**Insight quan trọng:**
- Luật `author → book` có lift cao nhất (2.89) trong đánh giá tiêu cực → phê bình về tác giả là dấu hiệu mạnh của đánh giá tiêu cực
- Token `<hedging>` kết hợp với `not` xuất hiện trong đánh giá tiêu cực → ngôn ngữ không chắc chắn/né tránh liên quan đến cảm xúc tiêu cực

#### D. Kết quả học bán giám sát

| % Dữ liệu có nhãn | Test Accuracy | F1-Score |
|-------------------|---------------|----------|
| 10% | 83.55% | 0.8353 |
| 30% | 85.27% | 0.8525 |
| 50% | 85.56% | 0.8555 |
| 100% | 86.48% | 0.8647 |

**Insight**: Với chỉ 10% dữ liệu có nhãn, mô hình đạt 97% hiệu suất của mô hình có đầy đủ nhãn - giảm đáng kể chi phí gán nhãn.

#### E. Kết quả hồi quy (Rating Prediction)

| Mô hình | MAE | RMSE | R² |
|---------|-----|------|-----|
| **SVR** | **0.273** | **0.338** | **0.542** |
| Ridge | 0.278 | 0.341 | 0.536 |
| Linear | 0.278 | 0.341 | 0.535 |
| XGBoost | 0.314 | 0.369 | 0.455 |

**Nhận xét:**
- SVR đạt kết quả tốt nhất với MAE = 0.273, R² = 54.2%
- Dự đoán rating (thang 5 điểm) khó hơn phân lớp nhị phân
- R² ~ 54% cho thấy mô hình giải thích được khoảng một nửa phương sai của dữ liệu

---

# Chương 3: Kết luận và Hướng phát triển

## 3.1 Tổng kết kết quả đạt được

### 3.1.1 Kết quả về phương pháp

| Giai đoạn | Phương pháp | Kết quả chính |
|-----------|-------------|---------------|
| **Tiền xử lý** | Pipeline 20 bước, bảo toàn phủ định | 67,560 từ vựng sạch |
| **Biểu diễn** | TF-IDF (1K features, unigram+bigram) | Ma trận 50K × 1K |
| **Phân lớp** | Logistic Regression | **86.03% accuracy** |
| **Phân cụm** | K-Means (5 clusters) | 5 nhóm sản phẩm rõ ràng |
| **Luật kết hợp** | Apriori | Pattern khác biệt positive/negative |
| **Bán giám sát** | Self-Training | 83.5% với 10% nhãn |
| **Hồi quy** | SVR | R² = 0.542 |

### 3.1.2 Đóng góp chính

1. **Pipeline tiền xử lý toàn diện**: Xử lý 20 vấn đề phổ biến trong văn bản đánh giá, bảo toàn thông tin cảm xúc quan trọng (từ phủ định, nhấn mạnh).

2. **So sánh đa mô hình**: Đánh giá 3 thuật toán phân lớp với Logistic Regression đạt kết quả tốt nhất (86.03% accuracy).

3. **Phân tích đa chiều**: Kết hợp phân lớp, phân cụm và luật kết hợp để hiểu sâu dữ liệu từ nhiều góc độ.

4. **Hiệu quả học bán giám sát**: Chứng minh khả năng đạt 83.5% accuracy chỉ với 10% dữ liệu có nhãn - giảm đáng kể chi phí gán nhãn.

5. **Phát hiện pattern cảm xúc**: Luật kết hợp cho thấy sự khác biệt rõ ràng giữa ngôn ngữ đánh giá tích cực và tiêu cực.

### 3.1.3 Các phát hiện quan trọng

- **Logistic Regression** vượt trội các mô hình khác cho phân tích cảm xúc văn bản
- Đánh giá phân cụm tự nhiên theo **loại sản phẩm** (sách, phim, nhạc, DVD)
- Luật `author → book` có lift cao nhất trong đánh giá tiêu cực - phê bình về tác giả là dấu hiệu mạnh của đánh giá tiêu cực
- Token `<hedging>` (ngôn ngữ né tránh) liên quan mạnh với cảm xúc tiêu cực

---

## 3.2 Hạn chế của đề tài

### 3.2.1 Hạn chế về dữ liệu

| Hạn chế | Mô tả |
|---------|-------|
| **Phân lớp nhị phân** | Chỉ phân loại positive/negative, không có neutral |
| **Đơn ngữ** | Chỉ xử lý tiếng Anh |
| **Miền hạn chế** | Tập trung vào sản phẩm Amazon |
| **Thời gian** | Dữ liệu có thể không phản ánh xu hướng ngôn ngữ mới |

### 3.2.2 Hạn chế về phương pháp

| Hạn chế | Mô tả |
|---------|-------|
| **TF-IDF** | Không nắm bắt ngữ nghĩa và ngữ cảnh của từ |
| **Độc lập từ** | Naive Bayes giả định các từ độc lập |
| **Phân cụm** | K-Means yêu cầu xác định số cluster trước |
| **Hồi quy** | R² = 0.54 cho thấy còn nhiều variation chưa giải thích được |

### 3.2.3 Hạn chế về triển khai

- Chưa có giao diện người dùng cho ứng dụng thực tế
- Chưa tối ưu hóa cho xử lý thời gian thực
- Chưa triển khai mô hình LSTM đã thiết kế

---

## 3.3 Hướng phát triển trong tương lai

### 3.3.1 Cải tiến mô hình

| Hướng phát triển | Mô tả | Dự kiến cải thiện |
|------------------|-------|-------------------|
| **Deep Learning** | Triển khai LSTM, BERT, Transformer | +5-10% accuracy |
| **Ensemble Methods** | Kết hợp nhiều mô hình | Tăng ổn định |
| **Attention Mechanism** | Tập trung vào từ quan trọng | Giải thích tốt hơn |
| **Multi-class** | Phân loại 5 mức rating (1-5 sao) | Thông tin chi tiết hơn |

### 3.3.2 Mở rộng ứng dụng

1. **Cross-domain Transfer**: Áp dụng mô hình cho các miền khác (nhà hàng, khách sạn, dịch vụ)

2. **Multi-language Support**: Mở rộng sang tiếng Việt và các ngôn ngữ khác

3. **Real-time System**: Xây dựng hệ thống phân tích cảm xúc thời gian thực

4. **Dashboard Analytics**: Phát triển giao diện trực quan hóa cho doanh nghiệp

### 3.3.3 Nghiên cứu nâng cao

- **Aspect-based Sentiment Analysis**: Phân tích cảm xúc theo từng khía cạnh sản phẩm
- **Emotion Detection**: Phát hiện cảm xúc cụ thể (vui, buồn, giận, ngạc nhiên)
- **Sarcasm Detection**: Phát hiện ngôn ngữ mỉa mai, châm biếm
- **Explainable AI**: Giải thích lý do phân loại cho từng đánh giá

---

## Tài liệu tham khảo

1. Scikit-learn Documentation: https://scikit-learn.org/
2. NLTK Documentation: https://www.nltk.org/
3. MLxtend (Association Rules): http://rasbt.github.io/mlxtend/
4. CRISP-DM Methodology: https://www.datascience-pm.com/crisp-dm-2/
5. Gensim (Word2Vec): https://radimrehurek.com/gensim/

---

**Phụ lục**: Mã nguồn và notebook chi tiết được cung cấp trong thư mục `src/` và `notebooks/`.
