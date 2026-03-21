# Phân Tích & Diễn Giải Các Biểu Đồ — Dự Án Khai Phá Dữ Liệu Phân Tích Cảm Xúc Khách Hàng

> **Tập dữ liệu:** 50.000 đánh giá sản phẩm Amazon (25.506 tích cực / 24.494 tiêu cực)  
> **Nhiệm vụ:** Phân tích cảm xúc nhị phân (Positive / Negative) và hồi quy rating  
> **Thư mục ảnh:** `outputs/figures/`

---

## Mục Lục

1. [Khám Phá Dữ Liệu (EDA)](#1-khám-phá-dữ-liệu-eda)
   - [01_sentiment_distribution.png](#11-01_sentiment_distributionpng)
   - [01_review_length_distribution.png](#12-01_review_length_distributionpng)
   - [01_word_frequency.png](#13-01_word_frequencypng)
   - [01_top_words_cleaned.png](#14-01_top_words_cleanedpng)
   - [01_words_by_sentiment.png](#15-01_words_by_sentimentpng)
2. [Tiền Xử Lý & Trích Xuất Đặc Trưng](#2-tiền-xử-lý--trích-xuất-đặc-trưng)
   - [02_top_tfidf_features.png](#21-02_top_tfidf_featurespng)
   - [02_sentiment_features.png](#22-02_sentiment_featurespng)
   - [02_ngrams.png](#23-02_ngramspng)
3. [Khai Phá & Phân Cụm](#3-khai-phá--phân-cụm)
   - [03_association_rules.png](#31-03_association_rulespng)
   - [03_clustering_analysis.png](#32-03_clustering_analysispng)
4. [Mô Hình Phân Loại Có Giám Sát](#4-mô-hình-phân-loại-có-giám-sát)
   - [04_model_comparison.png](#41-04_model_comparisonpng)
   - [04_confusion_matrices.png](#42-04_confusion_matricespng)
   - [04_learning_curve.png](#43-04_learning_curvepng)
5. [Học Bán Giám Sát (Semi-Supervised)](#5-học-bán-giám-sát-semi-supervised)
   - [04b_ssl_comparison.png](#51-04b_ssl_comparisonpng)
   - [04b_learning_curves.png](#52-04b_learning_curvespng)
   - [04b_pseudo_label_errors.png](#53-04b_pseudo_label_errorspng)
6. [Báo Cáo Đánh Giá & Hồi Quy](#6-báo-cáo-đánh-giá--hồi-quy)
   - [05_regression_comparison.png](#61-05_regression_comparisonpng)
   - [05_regression_analysis.png](#62-05_regression_analysispng)
   - [05_error_distribution.png](#63-05_error_distributionpng)

---

## 1. Khám Phá Dữ Liệu (EDA)

### 1.1 `01_sentiment_distribution.png`

**Loại biểu đồ:** Histogram phân phối rating (trái) + Pie chart cảm xúc (phải)

#### Biểu đồ Trái — Histogram Phân Phối Rating

| Thông số | Giá trị |
|---|---|
| Trục X | Rating (1 hoặc 2) |
| Trục Y | Tần suất (Frequency) |
| Màu sắc | steelblue |

**Diễn giải:**  
Dữ liệu sử dụng nhãn rating nhị phân (1 = tiêu cực, 2 = tích cực). Histogram cho thấy **phân phối gần như đồng đều** giữa hai mức rating — xấp xỉ 24.494 mẫu có rating 1 và 25.506 mẫu có rating 2. Điều này xác nhận bộ dữ liệu được cân bằng tốt, không có vấn đề class imbalance nghiêm trọng.

#### Biểu đồ Phải — Pie Chart Phân Phối Cảm Xúc

| Nhãn | Tỉ lệ |
|---|---|
| Positive | **51,0%** |
| Negative | **49,0%** |

**Diễn giải:**  
Pie chart khẳng định tập dữ liệu gần như **cân bằng hoàn hảo** giữa hai lớp: 51% tích cực và 49% tiêu cực. Đây là điều kiện lý tưởng cho bài toán phân loại nhị phân — tránh được việc mô hình bị thiên vị (bias) về một lớp cụ thể. Màu xanh (`#66b3ff`) đại diện cho lớp Positive và màu hồng/đỏ (`#ff9999`) đại diện cho lớp Negative.

---

### 1.2 `01_review_length_distribution.png`

**Loại biểu đồ:** Hai histogram song song (50 bins mỗi biểu đồ)

#### Biểu đồ Trái — Phân Phối Tổng Thể Độ Dài Review

| Thông số | Giá trị |
|---|---|
| Đơn vị | Số token sau khi làm sạch văn bản |
| Mean | **44 tokens** |
| Median | **39 tokens** |
| Min / Max | **5 / 278 tokens** |
| Đường đỏ | Đường mean dọc (vertical dashed line) |

**Diễn giải:**  
Phân phối độ dài review có dạng **lệch phải (right-skewed)**. Phần lớn reviews ngắn gọn (tập trung xung quanh 20–60 tokens), trong khi một số ít reviews dài bất thường (đến 278 tokens). Đường trung bình (44 tokens) cao hơn median (39 tokens), xác nhận sự lệch phải này. Điều này cho thấy người dùng có xu hướng viết reviews ngắn.

#### Biểu đồ Phải — Phân Phối Độ Dài Theo Cảm Xúc

| Nhóm | Màu | Đặc điểm |
|---|---|---|
| Positive | Xanh lam (`#66b3ff`) | Phân phối tương tự |
| Negative | Đỏ hồng (`#ff9999`) | Phân phối tương tự |

**Diễn giải:**  
Hai đường phân phối gần như **chồng lên nhau hoàn toàn**, nghĩa là **độ dài review không phải là yếu tố phân biệt cảm xúc**. Cả review tích cực lẫn tiêu cực đều có xu hướng độ dài tương đương. Điều này gợi ý rằng mô hình cần dựa vào **nội dung từ ngữ** thay vì độ dài để phân loại cảm xúc.

---

### 1.3 `01_word_frequency.png`

**Loại biểu đồ:** Ba biểu đồ cột ngang (horizontal bar chart) — Top 15 từ mỗi nhóm

| Panel | Nhóm |
|---|---|
| Trái | Toàn bộ reviews |
| Giữa | Chỉ reviews Positive |
| Phải | Chỉ reviews Negative |

**Diễn giải:**  
- **Panel Toàn Thể:** Các từ xuất hiện nhiều nhất bao gồm những từ phổ biến như "not", "one", "great", "book", "read", "movie", "film" — phản ánh các chủ đề đánh giá chính trên Amazon (sách, phim, âm nhạc).
- **Panel Positive:** Các từ tích cực như "great", "good", "love", "best", "well" xuất hiện nổi bật hơn, cùng với danh từ sản phẩm cụ thể (book, film, album).
- **Panel Negative:** Từ "not" đứng đầu hoặc gần đầu bảng — đây là dấu hiệu đặc trưng của lớp tiêu cực. Các từ như "waste", "disappointed", "return" có thể xuất hiện.

**Kết luận:** Có sự khác biệt rõ ràng trong từ vựng sử dụng giữa hai nhóm cảm xúc, đặc biệt là sự xuất hiện của "not" và các từ phủ định trong reviews tiêu cực.

---

### 1.4 `01_top_words_cleaned.png`

**Loại biểu đồ:** Biểu đồ cột ngang đơn — Top 30 từ phổ biến nhất sau khi làm sạch

| Thông số | Giá trị |
|---|---|
| Số lượng từ | Top 30 |
| Màu | steelblue |
| Grid | Trục X, alpha=0.3 |
| Font tiêu đề | **In đậm (bold)** |

**Diễn giải:**  
Đây là biểu đồ tổng quan về vốn từ vựng **sau khi áp dụng 17 bước làm sạch văn bản**. Các từ được sắp xếp từ phổ biến nhất (trên cùng) đến ít phổ biến nhất (dưới cùng). 

- **Từ phổ biến nhất thường là**: "not", "one", "book", "read", "great", "film", "movie", "like", "good"
- Sự xuất hiện của "not" ở vị trí đầu bảng có ý nghĩa quan trọng: từ phủ định này là một đặc trưng mạnh để phân biệt cảm xúc tiêu cực
- Sự có mặt của "book", "film", "album", "cd" phản ánh **ba danh mục sản phẩm chính** trong tập dữ liệu: sách, phim/DVD, và âm nhạc/CD
- Vocabulary size tổng cộng là **67.560 từ** nhưng top 30 từ này chiếm tỷ lệ tần suất rất cao

---

### 1.5 `01_words_by_sentiment.png`

**Loại biểu đồ:** Hai biểu đồ cột ngang — Top 20 từ theo nhóm cảm xúc

| Panel | Nhóm | Màu |
|---|---|---|
| Trái | Positive (tích cực) | Xanh lá (`green`, alpha=0.7) |
| Phải | Negative (tiêu cực) | Đỏ (`red`, alpha=0.7) |

**Diễn giải:**

**Reviews Tích Cực (Trái — màu xanh lá):**
- Thống trị bởi các từ mang nghĩa **tích cực trực tiếp**: "great", "good", "love", "best", "well"
- Từ chủ đề sản phẩm: "book", "read", "film", "music"
- Mật độ từ mô tả tích cực cao, ít từ phủ định

**Reviews Tiêu Cực (Phải — màu đỏ):**
- **"not"** nổi bật ở vị trí cao nhất — đây là từ phủ định đặc trưng của cảm xúc tiêu cực
- Cùng chủ đề sản phẩm (book, film, movie) nhưng kèm theo từ phủ định
- Có thể xuất hiện các từ như "waste", "disappointed", "bad", "poor"

**Kết luận quan trọng:** Biểu đồ này trực quan hóa **sự tương phản từ vựng** rõ rệt giữa hai lớp. Từ "not" là đặc trưng phân biệt mạnh nhất. Thú vị là cả hai nhóm đều dùng cùng tên sản phẩm (book, film) nhưng kết hợp với các từ định tính hoàn toàn khác nhau.

---

## 2. Tiền Xử Lý & Trích Xuất Đặc Trưng

### 2.1 `02_top_tfidf_features.png`

**Loại biểu đồ:** Biểu đồ cột ngang — Top 20 đặc trưng TF-IDF

| Thông số | Giá trị |
|---|---|
| Số đặc trưng tổng | 1.000 (max_features) |
| Trục X | Average TF-IDF Score |
| Màu | steelblue |
| N-gram range | (1, 2) — unigrams + bigrams |

**Diễn giải:**  
Biểu đồ hiển thị 20 đặc trưng có **điểm TF-IDF trung bình cao nhất** trên toàn tập huấn luyện (50.000 mẫu). TF-IDF (Term Frequency-Inverse Document Frequency) đo lường tầm quan trọng của từ trong một tài liệu so với toàn bộ corpus.

- **Đặc trưng đứng đầu** thường là các từ/bigram xuất hiện thường xuyên trong nhiều tài liệu nhưng vẫn phân biệt được: "not", "book", "read", "great", "film"
- **Bigrams quan trọng** có thể bao gồm: "not good", "really great", "would not", "caps_emphasis" (token đặc biệt)
- Điểm TF-IDF của top features thường nằm trong khoảng **0.05 – 0.15** (sau khi tính trung bình trên cả corpus)
- Độ **thưa (sparsity) 97,7%** của ma trận đặc trưng cho thấy phần lớn các đặc trưng này bằng 0 với đa số tài liệu

**Ý nghĩa:** Đây là 20 đặc trưng "quan trọng nhất" theo tiêu chí TF-IDF tổng thể — sẽ có ảnh hưởng lớn nhất đến quá trình học của mô hình.

---

### 2.2 `02_sentiment_features.png`

**Loại biểu đồ:** Hai biểu đồ cột ngang — Top 10 đặc trưng TF-IDF theo nhóm cảm xúc

| Panel | Nhóm | Màu |
|---|---|---|
| Trái | Positive | Xanh lá (`green`, alpha=0.7) |
| Phải | Negative | Đỏ (`red`, alpha=0.7) |

**Diễn giải:**

**Đặc trưng Tích Cực (Trái):**
- Các từ/bigram có điểm TF-IDF cao nhất trong tập reviews tích cực
- Thường bao gồm: "great", "love", "best", "highly recommend", "well written"
- Điểm TF-IDF của nhóm này phản ánh từ ngữ tích cực thường xuyên dùng khi đánh giá tốt

**Đặc trưng Tiêu Cực (Phải):**
- Các từ/bigram đặc trưng của reviews tiêu cực
- Thường bao gồm: "not", "would not", "waste", "disappointed", "not good"
- Token đặc biệt `<caps_emphasis>` (chữ viết hoa toàn bộ) xuất hiện cao trong nhóm này — người dùng thường **VIẾT HOA** để thể hiện sự tức giận hoặc nhấn mạnh điều tiêu cực

**So sánh:** Sự khác biệt điểm TF-IDF giữa hai nhóm là cơ sở cho việc vector đặc trưng TF-IDF có khả năng phân tách lớp tốt cho các mô hình phân loại.

---

### 2.3 `02_ngrams.png`

**Loại biểu đồ:** Hai biểu đồ cột ngang — Top 15 Bigrams (trái) và Top 15 Trigrams (phải)

| Panel | Nội dung | Màu |
|---|---|---|
| Trái | Top 15 Bigrams | steelblue |
| Phải | Top 15 Trigrams | darkgreen |

**Diễn giải:**

**Bigrams (Cặp từ đứng cạnh nhau):**
Tổng số bigrams tìm được: **20 bigrams** từ phân tích. Các bigrams phổ biến nhất thường là:
- `not good`, `not great`, `not like` — cụm phủ định quan trọng
- `book read`, `film watch`, `cd album` — cụm chủ đề sản phẩm
- `caps_emphasis not` — kết hợp giữa token nhấn mạnh và phủ định

**Trigrams (Cụm ba từ):**
Tổng số trigrams tìm được: **20 trigrams** từ phân tích. Trigrams cung cấp ngữ cảnh phong phú hơn, ví dụ:
- `would not recommend` — cụm tiêu cực điển hình
- `not worth money` — diễn đạt sự thất vọng
- `best book ever` / `great book read` — cụm tích cực

**Ý nghĩa:** N-grams là bằng chứng cho thấy ý nghĩa của từ **phụ thuộc ngữ cảnh** — từ "not" một mình ít thông tin hơn nhiều so với bigram "not good" hay trigram "would not recommend". Đây là lý do N-gram range (1,2) được áp dụng trong TF-IDF.

---

## 3. Khai Phá & Phân Cụm

### 3.1 `03_association_rules.png`

**Loại biểu đồ:** Biểu đồ trực quan hóa luật kết hợp (Association Rules) — Top 10 luật của reviews tích cực

**Tham số khai thác:**
| Tham số | Giá trị |
|---|---|
| min_support | 0.05 (5%) |
| min_confidence | 0.6 (60%) |
| min_lift | 1.2 |

**Diễn giải:**

**Top Luật Tích Cực (Positive Reviews):**

| Luật | Support | Confidence | Lift |
|---|---|---|---|
| read, not → book | 5.82% | **82.5%** | 2.50 |
| read, one → book | 5.77% | 82.4% | 2.49 |
| read → book | 16.81% | 81.4% | 2.46 |
| cd → `<caps_emphasis>` | 6.51% | 78.3% | 2.43 |
| reading → book | 6.39% | 79.5% | 2.41 |

**Phân tích từng chỉ số:**
- **Support 16.81%** của luật `read → book`: 16.81% tổng số reviews tích cực đồng thời chứa cả từ "read" và "book" — đây là luật **phổ biến nhất**
- **Confidence 82.5%** của luật `read, not → book`: Khi review tích cực chứa "read" và "not", có đến 82.5% khả năng review đó cũng chứa "book"
- **Lift > 2.4** cho tất cả các luật: Từ "book" xuất hiện cùng với "read" thường xuyên hơn **2.4 lần** so với ngẫu nhiên — mối liên hệ rất có ý nghĩa

**Kết luận:** Danh mục **sách (book)** là chủ đề thống trị trong reviews tích cực. Người dùng hay viết đánh giá liên quan đến việc đọc sách và thể hiện sự hài lòng qua những từ ngữ liên quan đến "reading experience".

---

### 3.2 `03_clustering_analysis.png`

**Loại biểu đồ:** Biểu đồ kích thước cụm (trái) + Silhouette plot (phải) — K-Means với k=5

#### Biểu đồ Trái — Kích Thước Các Cụm

| Cụm | Chủ đề chính | Số tài liệu |
|---|---|---|
| Cụm 0 | book + read + not | 2.469 |
| Cụm 1 | movie + film + caps_emphasis | 1.160 |
| Cụm 2 | caps_emphasis + dvd + not | 656 |
| Cụm 3 | not + caps_emphasis + one | **4.806** |
| Cụm 4 | album + cd + song | 909 |

**Diễn giải:**  
- **Cụm 3** (not + caps_emphasis + one) là **cụm lớn nhất** (4.806 tài liệu) — đây là cụm "hỗn hợp" chứa các reviews không rõ chủ đề sản phẩm, thường là những đánh giá tiêu cực chung với ký tự viết hoa (caps_emphasis)
- **Cụm 0** (sách) và **Cụm 1** (phim) có kích thước trung bình, phản ánh hai danh mục sản phẩm lớn
- **Cụm 2** (DVD + caps_emphasis) nhỏ nhất — thể hiện tập hợp reviews chuyên biệt về định dạng vật lý DVD với phong cách viết nhấn mạnh
- **Cụm 4** (nhạc/CD) có kích thước vừa phải

**3 chủ đề nổi bật được phát hiện**: Sách, Phim/DVD, Âm nhạc — khớp hoàn toàn với cấu trúc thực tế của tập dữ liệu Amazon.

#### Biểu đồ Phải — Silhouette Plot

| Thông số | Ý nghĩa |
|---|---|
| Đường dọc đỏ | Điểm silhouette trung bình |
| Trục X | Hệ số silhouette (-1 đến 1) |
| Trục Y | Cụm (0–4) |

**Diễn giải:**  
- Silhouette coefficient đo mức độ một điểm dữ liệu "thuộc về" cụm của nó so với cụm lân cận
- **Giá trị > 0**: điểm được phân cụm tốt
- **Giá trị ~ 0**: điểm nằm ở ranh giới giữa hai cụm  
- **Giá trị < 0**: điểm có thể bị phân sai cụm
- Đường trung bình (average) xuất hiện trên biểu đồ cho thấy **chất lượng tổng thể** của phân cụm. Điểm silhouette trung bình thường nằm trong khoảng **0.05 – 0.15** — chấp nhận được cho dữ liệu văn bản có độ thưa cao (97.7% sparsity)

---

## 4. Mô Hình Phân Loại Có Giám Sát

### 4.1 `04_model_comparison.png`

**Loại biểu đồ:** Hai biểu đồ cột so sánh — Accuracy (trái) và F1-Macro (phải)

| Mô hình | Accuracy | F1-Macro |
|---|---|---|
| Naive Bayes | **83.05%** | **83.04%** |
| Logistic Regression | **86.03%** | **86.03%** |
| SVM | **85.98%** | **85.98%** |

**Diễn giải:**

**Biểu đồ Accuracy (Trái):**
- Ba cột màu sắc khác nhau (Set2 colormap) với nhãn giá trị được ghi trực tiếp trên đầu mỗi cột
- Trục Y từ 0 đến 1 (0% – 100%)
- **Logistic Regression** dẫn đầu nhẹ với 86.03%, theo sát là SVM (85.98%), và Naive Bayes ở vị trí thấp nhất (83.05%)

**Biểu đồ F1-Macro (Phải):**
- Xu hướng tương tự: LR > SVM > NB
- F1-Macro gần bằng Accuracy do tập dữ liệu **cân bằng** (51%/49%)

**Kết luận:**
1. **Logistic Regression** là mô hình tốt nhất, đạt 86.03% — phù hợp với dữ liệu NLP có đặc trưng TF-IDF tuyến tính
2. **SVM** có hiệu suất tương đương (85.98%), chỉ kém 0.05% — trong thực tế cả hai đều cho kết quả như nhau
3. **Naive Bayes** kém hơn ~3% — do giả định conditional independence không hoàn toàn đúng với văn bản thực tế
4. Cả ba mô hình đều cho kết quả **trên 83%** — chứng tỏ đặc trưng TF-IDF có chất lượng tốt

---

### 4.2 `04_confusion_matrices.png`

**Loại biểu đồ:** Ba heatmap seaborn — Ma trận nhầm lẫn cho mỗi mô hình

**Ma trận Naive Bayes:**

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **True Negative** | 20.204 (TP) | 4.422 (FP) |
| **True Positive** | 4.055 (FN) | 21.319 (TP) |

**Ma trận Logistic Regression:**

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **True Negative** | 21.067 (TP) | 3.559 (FP) |
| **True Positive** | 3.426 (FN) | 21.948 (TP) |

**Ma trận SVM:**

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **True Negative** | 20.932 (TP) | 3.694 (FP) |
| **True Positive** | 3.314 (FN) | 22.060 (TP) |

**Diễn giải:**
- **Màu đậm hơn** trên đường chéo chính (top-left và bottom-right) = phân loại đúng nhiều
- **Màu nhạt** ở các ô ngoài đường chéo = số lỗi ít
- **Ô top-right (FP)**: Mô hình dự đoán là Positive trong khi thực tế Negative — "false alarm"
- **Ô bottom-left (FN)**: Mô hình bỏ lỡ nhận diện Positive — "missed detection"

**Phân tích so sánh:**
- Logistic Regression có tổng lỗi nhỏ nhất: 3.559 + 3.426 = **6.985 lỗi**
- SVM có tổng lỗi: 3.694 + 3.314 = **7.008 lỗi** (gần tương đương LR)  
- Naive Bayes có tổng lỗi lớn nhất: 4.422 + 4.055 = **8.477 lỗi**
- Cả ba mô hình đều có tỉ lệ FP và FN **gần bằng nhau** — nghĩa là mô hình **không bi thiên vị** về một lớp

---

### 4.3 `04_learning_curve.png`

**Loại biểu đồ:** Đường cong học (learning curve) — ảnh hưởng của tỉ lệ dữ liệu có nhãn đến hiệu suất

| Tỉ lệ nhãn (%) | Train Acc | Test Acc | F1-Score |
|---|---|---|---|
| 10% | 83.94% | 83.55% | 83.53% |
| 20% | 85.26% | 84.63% | 84.61% |
| 30% | 85.94% | 85.27% | 85.25% |
| 50% | 86.75% | 85.56% | 85.55% |
| 70% | 87.03% | 85.97% | 85.96% |
| 100% | 87.40% | 86.48% | 86.47% |

**Diễn giải:**
- Các đường `Train Accuracy` (marker tròn `o`) và `Test Accuracy` (marker vuông `s`) tăng dần theo tỉ lệ dữ liệu được gán nhãn
- Đường `F1-Score` (marker tam giác `^`, màu darkgreen) theo sát Test Accuracy
- **Khoảng cách Train-Test nhỏ** → mô hình không bị overfitting nghiêm trọng
- **Xu hướng tăng giảm dần**: Từ 50% lên 100% nhãn chỉ cải thiện thêm ~1% — chi phí gán nhãn thêm không hiệu quả bằng giai đoạn đầu
- Với chỉ **10% dữ liệu có nhãn**, mô hình đã đạt **83.5%** — gần 86% khi dùng toàn bộ nhãn

---

## 5. Học Bán Giám Sát (Semi-Supervised)

### 5.1 `04b_ssl_comparison.png`

**Loại biểu đồ:** Grouped bar chart (trái) + Biểu đồ cột chi tiết 4 cột (phải) — So sánh Label Spreading vs Self Training

**Điều kiện thí nghiệm:** 20% dữ liệu có nhãn (labeled), 80% không có nhãn (unlabeled)

#### Biểu đồ Trái — Grouped Bars

| Phương pháp | Labeled Acc | Unlabeled Acc |
|---|---|---|
| Label Spreading | ~85% | ~82% |
| Self Training | ~86% | ~83% |

- Cột **xanh lam** (steelblue): Độ chính xác trên tập dữ liệu có nhãn
- Cột **cam** (coral): Độ chính xác trên tập dữ liệu không có nhãn (pseudo labels)

**Diễn giải:**
- Cả hai phương pháp bán giám sát hoạt động tốt với **chỉ 20% dữ liệu có nhãn**
- Self Training nhỉnh hơn Label Spreading một chút ở cả hai chỉ số
- **Self Training** hoạt động theo nguyên lý: train trên labeled data → dự đoán unlabeled → thêm dự đoán tin cậy vào training set → lặp lại
- **Label Spreading** propagate nhãn qua mạng đồ thị dựa trên similarity giữa các điểm dữ liệu

#### Biểu đồ Phải — Chi Tiết 4 Cột

| Cột | Phương pháp | Tập | Accuracy |
|---|---|---|---|
| LS Labeled | Label Spreading | Labeled | ~85% |
| LS Unlabeled | Label Spreading | Unlabeled | ~82% |
| ST Labeled | Self Training | Labeled | ~86% |
| ST Unlabeled | Self Training | Unlabeled | ~83% |

- Mỗi cột được ghi giá trị chính xác 3 chữ số thập phân
- Màu sắc luân phiên: steelblue (full opacity) và coral cho labeled vs. unlabeled

---

### 5.2 `04b_learning_curves.png`

**Loại biểu đồ:** Hai đường cong học — Accuracy (trái) và F1-Score (phải)

**Điều kiện:** Nhiều tỉ lệ nhãn khác nhau [5%, 10%, 15%, 20%, 30%, 50%, 70%, 100%]

| Tỉ lệ nhãn (%) | Train Acc | Test Acc | F1-Score |
|---|---|---|---|
| 10% | 83.94% | 83.55% | 83.53% |
| 20% | 85.26% | 84.63% | 84.61% |
| 30% | 85.94% | 85.27% | 85.25% |
| 50% | 86.75% | 85.56% | 85.55% |
| 70% | 87.03% | 85.97% | 85.96% |
| 100% | 87.40% | 86.48% | 86.47% |

#### Biểu đồ Trái — Learning Curve (Accuracy)

- **Train Accuracy** (marker `o`, linewidth=2): Tăng từ ~83.9% đến ~87.4%
- **Test Accuracy** (marker `s`, linewidth=2): Tăng từ ~83.5% đến ~86.5%
- Trục X: `Labeled Data Fraction` (0.0 – 1.0)
- **Khoảng gap Train-Test**: Ổn định và nhỏ (~1-4%), cho thấy mô hình không overfitting
- **Điểm uốn** tại khoảng 30-50% nhãn: Hiệu suất bắt đầu tăng chậm hơn

#### Biểu đồ Phải — Learning Curve (F1-Score)

- **F1 Score** (marker `^`, màu darkgreen): Song song với Test Accuracy
- Đường này xác nhận mô hình duy trì **cân bằng Precision-Recall** khi tỉ lệ labeled thay đổi

**Kết luận quan trọng:** Chỉ cần **20-30% dữ liệu có nhãn**, mô hình bán giám sát đã đạt **~85%** so với **86.5%** khi dùng 100% nhãn — tiết kiệm **70-80% chi phí gán nhãn** với chỉ mất ~1.5% hiệu suất.

---

### 5.3 `04b_pseudo_label_errors.png`

**Loại biểu đồ:** Histogram phân phối lỗi (trái) + Biểu đồ cột lỗi theo danh mục (phải)

#### Biểu đồ Trái — Phân Phối Độ Dài Review Bị Phân Loại Sai

| Thông số | Giá trị |
|---|---|
| Màu | Đỏ (`red`), alpha=0.7 |
| Bins | 30 |
| Đường dọc | Mean độ dài review lỗi (màu dark-red, nét đứt) |
| Trục X | Review Length (words) |
| Trục Y | Frequency |

**Diễn giải:**
- Phân phối độ dài của các reviews bị gán sai nhãn cũng có dạng **lệch phải** giống phân phối tổng thể
- Phần lớn lỗi xảy ra ở **reviews ngắn** (<50 từ) — reviews ngắn thường thiếu ngữ cảnh đủ để phân biệt cảm xúc
- Đường mean cho thấy độ dài trung bình của reviews lỗi

#### Biểu đồ Phải — Phân Phối Lỗi Theo Danh Mục Chiều Dài

| Danh mục | Màu | Đặc điểm |
|---|---|---|
| Short (<5 words) | Đỏ (`red`) | Nhiều lỗi nhất theo tỉ lệ |
| Medium (5–100 words) | Cam (`orange`) | Số lỗi tuyệt đối cao nhất (chiếm phần lớn corpus) |
| Long (>100 words) | Đỏ đậm (`darkred`) | Ít lỗi nhất |

**Diễn giải:**
- **Short reviews (<5 từ)**: Tỉ lệ lỗi cao nhất vì quá ngắn để mô hình xác định cảm xúc — ví dụ "Great!" vs "not great" rất dễ bị nhầm
- **Medium reviews (5-100 từ)**: Mặc dù tỉ lệ lỗi thấp hơn nhưng **số lượng tuyệt đối cao nhất** vì đây là nhóm chiếm đại đa số trong corpus (median = 39 tokens)
- **Long reviews (>100 từ)**: Ít lỗi nhất — reviews dài cung cấp đủ ngữ cảnh để mô hình phân loại chính xác

**Ý nghĩa thực tiễn:** Kết quả này gợi ý rằng khi áp dụng mô hình thực tế, cần xử lý đặc biệt với **reviews rất ngắn** hoặc yêu cầu người dùng viết review đủ dài để đảm bảo chất lượng phân tích.

---

## 6. Báo Cáo Đánh Giá & Hồi Quy

### 6.1 `05_regression_comparison.png`

**Loại biểu đồ:** Ba biểu đồ cột — MAE, RMSE, R² cho các mô hình hồi quy

| Mô hình | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---|---|
| Ridge Regression | 0.2779 | 0.3406 | **53.59%** |
| Linear Regression | 0.2776 | 0.3409 | 53.52% |
| SVR | **0.2727** | **0.3384** | **54.20%** |
| XGBoost | 0.3139 | 0.3692 | 45.47% |

*(↓ = càng thấp càng tốt, ↑ = càng cao càng tốt)*

**Biểu đồ Trái — MAE (Mean Absolute Error):**
- Cột thấp nhất = tốt nhất → **SVR** (0.2727) thấp nhất, **XGBoost** (0.3139) cao nhất
- MAE ~0.27-0.28 nghĩa là dự đoán lệch trung bình **khoảng 0.27 đơn vị** so với giá trị thực trên thang điểm 1-2

**Biểu đồ Giữa — RMSE (Root Mean Squared Error):**
- Xu hướng tương tự MAE: SVR > Linear/Ridge > XGBoost
- RMSE phạt mạnh hơn MAE cho các lỗi lớn

**Biểu đồ Phải — R² Score (Coefficient of Determination):**
- Trục Y có ylim [0, 1]
- **SVR** đạt R² = 0.542 — giải thích được **54.2%** phương sai trong dữ liệu
- **XGBoost** kém nhất với R² = 0.455 — ngạc nhiên vì thường XGBoost mạnh hơn các mô hình tuyến tính

**Kết luận:**
- SVR là mô hình hồi quy tốt nhất cho bài toán này
- R² ~54% là mức khiêm tốn — bài toán hồi quy rating từ văn bản vốn rất khó do đặc trưng TF-IDF thưa (97.7% zeros)
- Các mô hình tuyến tính (Ridge, Linear) cạnh tranh tốt với SVR, trong khi XGBoost không phát huy được thế mạnh trên dữ liệu thưa

---

### 6.2 `05_regression_analysis.png`

**Loại biểu đồ:** Scatter plot Predicted vs. Actual (trái) + Residual plot (phải) — sử dụng mô hình tốt nhất (SVR)

#### Biểu đồ Trái — Predicted vs. Actual

| Thông số | Giá trị |
|---|---|
| Trục X | Actual Rating (giá trị thực) |
| Trục Y | Predicted Rating (giá trị dự đoán) |
| Điểm dữ liệu | alpha=0.6, s=50 |
| Đường đỏ | Đường y=x (dự đoán hoàn hảo) |

**Diễn giải:**
- Nếu mô hình hoàn hảo, mọi điểm sẽ nằm **trên đường đỏ** (y=x)
- Trong thực tế, do rating chỉ có **2 giá trị** (1 và 2), scatter plot thể hiện hai "cụm" điểm
- Các điểm **gần đường đỏ** = dự đoán chính xác; **xa đường đỏ** = lỗi dự đoán
- Mô hình hồi quy liên tục (SVR) dự đoán giá trị trong khoảng [1.0, 2.0], sau đó có thể làm tròn để so sánh với nhãn nhị phân

#### Biểu đồ Phải — Residual Plot

| Thông số | Giá trị |
|---|---|
| Trục X | Predicted Rating |
| Trục Y | Residual = Actual - Predicted |
| Đường đỏ | Residual = 0 (không có sai số) |

**Diễn giải:**
- Phân phối lý tưởng: Các điểm phân tán **đều đặn quanh đường y=0** — biểu thị không có systematic bias
- Nếu thấy **pattern hình phễu** (fan-shaped) → heteroscedasticity → mô hình dự đoán kém hơn ở một số vùng
- **Không nên có xu hướng** (no trend) trong residuals — nếu có thể dạng cong, cần thêm đặc trưng phi tuyến
- Residual lớn (xa đường 0) là các điểm khó phân loại, thường là reviews **mơ hồ** về cảm xúc

---

### 6.3 `05_error_distribution.png`

**Loại biểu đồ:** Hai histogram — Absolute Error (trái) và Residuals (phải)

#### Biểu đồ Trái — Distribution of Prediction Errors (Absolute Error)

| Thông số | Giá trị |
|---|---|
| Nhặt X | Absolute Error = |Actual - Predicted| |
| Màu | steelblue, alpha=0.7 |
| Đường đỏ | Mean error (dashed vertical line) |

**Diễn giải:**
- Phân phối lý tưởng sẽ **tập trung gần 0** — đại đa số dự đoán có lỗi nhỏ
- Đường mean (khoảng 0.27 — bằng MAE) là trung tâm của phân phối
- **Đuôi phải (long tail)** thể hiện một số dự đoán có sai số lớn (~0.8-1.0) — đây là các "hard cases" mà cả mô hình hồi quy lẫn phân loại đều khó xử lý

#### Biểu đồ Phải — Distribution of Residuals (Signed)

| Thông số | Giá trị |
|---|---|
| Trục X | Residual = Actual - Predicted (có dấu) |
| Màu | coral, alpha=0.7 |
| Đường đỏ | Residual = 0 (linewidth=2) |

**Diễn giải:**
- Phân phối lý tưởng: **hình chuẩn (normal distribution) đối xứng quanh 0**
- Nếu phân phối lệch phải (right-skewed): Mô hình có xu hướng **dự đoán thấp hơn** thực tế
- Nếu phân phối lệch trái (left-skewed): Mô hình có xu hướng **dự đoán cao hơn** thực tế
- Đối với bài toán nhị phân rating (1/2), phân phối residuals thường có hai đỉnh (bimodal) — một cụm âm (overprediction) và một cụm dương (underprediction)
- **Sự đối xứng** quanh đường 0 là dấu hiệu tốt: mô hình không systemic bias

---

## Tổng Kết

### Bức Tranh Tổng Thể Qua 19 Biểu Đồ

| Giai đoạn | Kết quả chính |
|---|---|
| **EDA** | Tập dữ liệu cân bằng (51/49%), review ngắn (median 39 tokens), 3 chủ đề chính: sách/phim/nhạc |
| **Feature Engineering** | TF-IDF 1.000 đặc trưng với 97.7% sparsity; "not", "book", "film" là top features |
| **N-grams** | Bigrams "not good", trigrams "would not recommend" là cụm đặc trưng tiêu cực mạnh |
| **Association Rules** | "read → book" (lift=2.46) là luật mạnh nhất; chủ đề sách thống trị reviews tích cực |
| **Clustering** | K-Means k=5 phát hiện 3 chủ đề chính + 2 cụm hỗn hợp |
| **Supervised ML** | LR tốt nhất (86.03%), SVM sát nút (85.98%), NB thấp nhất (83.05%) |
| **Semi-Supervised** | 20% nhãn → 84.6% accuracy (99% hiệu suất của 100% nhãn) |
| **Regression** | SVR R²=54.2%, MAE=0.27 — hạn chế do đặc trưng thưa và bài toán nhị phân |

### Các Điểm Nổi Bật

1. **Tập dữ liệu chất lượng cao**: Phân phối cân bằng và đa dạng chủ đề
2. **TF-IDF hiệu quả**: Đặc trưng đơn giản nhưng cho kết quả >86% accuracy
3. **Semi-supervised thực sự hiệu quả**: Tiết kiệm 70-80% chi phí gán nhãn
4. **Reviews ngắn = thách thức**: Nguồn lỗi chính cho tất cả các mô hình
5. **Chủ đề ẩn rõ ràng**: Sách/Phim/Nhạc không cần nhãn vẫn tự động phát hiện qua clustering
