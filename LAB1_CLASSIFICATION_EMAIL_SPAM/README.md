<div align="center">

# Email Spam Classification

### From-scratch Text Classification Pipeline with Complement Naive Bayes, Linear SVM, SHAP Feature Selection, and Optuna Model Selection

<p>
  <img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python" alt="Python 3.10" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter" alt="Jupyter Notebook" />
  <img src="https://img.shields.io/badge/Task-Spam%20Classification-brightgreen?style=for-the-badge" alt="Spam Classification" />
  <img src="https://img.shields.io/badge/Core-From%20Scratch-purple?style=for-the-badge" alt="From Scratch" />
  <img src="https://img.shields.io/badge/Models-Naive%20Bayes%20%2B%20SVM-red?style=for-the-badge" alt="Models" />
</p>

<table>
  <tr>
    <td><b>Notebook chính</b></td>
    <td><code>classification/Classification_by_Naive_Bayes.ipynb</code></td>
  </tr>
  <tr>
    <td><b>Dữ liệu</b></td>
    <td><code>data/spam.csv</code></td>
  </tr>
  <tr>
    <td><b>Bài toán</b></td>
    <td>Binary text classification: Ham vs Spam</td>
  </tr>
  <tr>
    <td><b>Nguyên tắc chính</b></td>
    <td>Fit trên train set, chọn model/threshold bằng validation set, đánh giá cuối bằng test set</td>
  </tr>
</table>

<p>
  Project này xây dựng toàn bộ quy trình phân loại email Spam/Ham, đi từ dữ liệu raw,
  data preparing, feature engineering, feature selection, model selection, training,
  final evaluation đến inference trên email mới.
</p>

</div>

---

## 1. Mục tiêu dự án

Dự án giải quyết bài toán phân loại email thành hai lớp:

| Label | Ý nghĩa | Mã hóa trong notebook |
|---|---|---:|
| Ham | Email bình thường, hợp lệ, không phải thư rác | `0` |
| Spam | Email rác, quảng cáo, lừa đảo hoặc chứa tín hiệu không mong muốn | `1` |

Mục tiêu chính:

- Xây dựng pipeline Machine Learning hoàn chỉnh cho bài toán spam email classification.
- Kiểm tra và làm sạch dữ liệu raw trước khi đưa vào model.
- Trực quan hóa missing values, invalid labels, duplicate rows, label distribution, text length, word frequency, n-gram, spam signals và outlier.
- Tạo feature từ nhiều nguồn: text n-gram, TF-IDF, keyword signals, numeric spam/outlier signals.
- Giữ nguyên nguyên tắc chống data leakage: vocabulary, scaler và selector chỉ fit từ train set.
- Triển khai các thành phần học máy cốt lõi theo hướng from scratch, không dùng model/vectorizer/selector có sẵn từ scikit-learn.
- So sánh hai thuật toán: Complement Naive Bayes và Linear SVM.
- Tách model selection thành hai nhánh: default parameters và Optuna parameters.
- Chọn threshold dựa trên validation set, không chọn lại threshold bằng test set.
- Đánh giá cuối cùng bằng nhiều metric và biểu đồ: confusion matrix, ROC curve, PR curve, ROC AUC, PR AUC, threshold sensitivity, error analysis.
- Tạo inference demo cho email mới bằng cả Complement Naive Bayes và Linear SVM.

---

## 2. Cấu trúc thư mục hiện tại

```text
CLASSIFICATION_EMAIL_SPAM/
├── README.md
├── data/
│   └── spam.csv
├── classification/
│   ├── Classification_by_Naive_Bayes.ipynb
│   ├── spam_classification_pipeline.joblib
│   └── flowchart/
│       ├── data-pp-ov.png
│       ├── data-preparing.png
│       ├── data_collection.png
│       ├── data_processing.png
│       ├── eda.png
│       ├── evaluation.png
│       ├── fl-data-processing-v2.png
│       ├── flowchart-feature-engineering.png
│       ├── flowchart-feature-engineering-v2.png
│       ├── flowchart-optuna.png
│       ├── flowchart-overview.png
│       ├── flowchart-shape-feature-selection.png
│       ├── inference.png
│       ├── train.png
│       └── train_pr.png
├── description_for_AI_working/
│   ├── EDAv1.md ... EDAv6.md
│   ├── processing-data-v1.md ... processing-data-v5.md
│   ├── feature-engineering-v1.md ... feature-engineering-v8.md
│   ├── optuna-v1.md ... optuna-v10.md
│   ├── train-v1.md ... train-v3.md
│   └── evaluation-v1.md ... evaluation-v7.md
└── diagrams/
    ├── data_processing_pipeline.puml
    ├── feature_engineering_pipeline.puml
    ├── feature_engineering_pipeline_v2.puml
    ├── optuna_pipeline.puml
    ├── overview.puml
    └── shape-feature-selection.puml
```

| Thành phần | Vai trò |
|---|---|
| `data/spam.csv` | File dữ liệu email raw. Notebook lấy hai cột đầu làm label và nội dung email. |
| `classification/Classification_by_Naive_Bayes.ipynb` | Notebook chính chứa toàn bộ pipeline từ problem definition đến inference/deployment bundle. |
| `classification/flowchart/` | Các ảnh flowchart dùng để minh họa data preparing, feature engineering, SHAP, Optuna, train, evaluation và inference. |
| `description_for_AI_working/` | Bộ tài liệu phụ trợ theo nhiều version với số bản khác nhau giữa từng giai đoạn, minh họa quá trình làm việc với AI từ bản kế hoạch ban đầu đến các vòng chỉnh sửa, audit và hoàn thiện. |
| `diagrams/` | PlantUML source cho các sơ đồ pipeline. |

---

## 3. Dữ liệu sử dụng

Nguồn dữ liệu được ghi trong notebook:

```text
https://www.kaggle.com/datasets/meruvulikith/190k-spam-ham-email-dataset-for-classification
```

File local:

```text
CLASSIFICATION_EMAIL_SPAM/data/spam.csv
```

Trong notebook hiện tại, dữ liệu raw được đọc bằng encoding `latin-1`. Raw CSV có nhiều cột, nhưng pipeline chỉ dùng hai cột đầu:

| Cột được dùng | Vai trò |
|---|---|
| Cột 0 | Label gốc: `ham` hoặc `spam` |
| Cột 1 | Nội dung email |

Sau khi build raw modeling view, notebook chuẩn hóa thành:

| Cột | Ý nghĩa |
|---|---|
| `label` | Nhãn gốc, sau cleaning được map thành `0` hoặc `1`. |
| `text` | Nội dung email dùng làm text chính. |
| `raw_text` | Bản sao nội dung email trước khi text cleaning, dùng để phân tích spam signals. |
| `label_normalized` | Label được chuẩn hóa chữ thường để kiểm tra invalid label. |
| `label_name` | Tên nhãn dễ đọc: `Ham` hoặc `Spam`. |

Các cột phụ như `Unnamed:*` hoặc cột rỗng không được dùng để modeling. Điều này giúp tránh nhiễu schema và tránh đưa thông tin không liên quan vào model.

---

## 4. Tổng quan pipeline trong notebook

Notebook hiện tại được tổ chức theo thứ tự:

| Bước | Tên trong notebook | Mục tiêu |
|---:|---|---|
| 0 | Problem Definition | Xác định bài toán binary classification. |
| 1 | Import Libraries, Utility Helpers, OOP Components | Tập trung import, hàm tiện ích và các class from scratch. |
| 2 | Dataset Source and Raw Data Overview | Đọc dữ liệu raw, xem schema, preview, missing và label ban đầu. |
| 3 | Data Quality Cleaning and Text Cleaning | Xử lý missing, invalid label, blank text, duplicate, tạo `clean_text`. |
| 4 | Outlier Analysis and Handling | Phân tích email quá dài và tạo `model_text` có cap length. |
| 5 | Train / Validation / Test Split | Chia dữ liệu stratified theo tỉ lệ 80/10/10. |
| 6 | Feature Engineering | Tạo baseline features, TF-IDF scratch, keyword/numeric features và manual feature selection. |
| 7 | SHAP-guided Feature Selection | Dùng SHAP + validation sweep để chọn TOP_K feature cân bằng hiệu năng và resource. |
| 8 | Model Selection | So sánh Default vs Optuna cho Complement Naive Bayes và Linear SVM. |
| 9 | Complement Naive Bayes Training | Train nhánh NB cuối cùng và kiểm tra threshold trên validation. |
| 10 | Final Test Evaluation and Model Comparison | Đánh giá NB, SVM và final selected model trên test set. |
| 11 | Inference on New Sample Emails | Dự đoán email mới bằng NB và SVM. |
| 12 | Appendix - Scratch Deployment Bundle | Kiểm tra bundle phục vụ inference/deployment from scratch. |

Luồng tổng quát:

```text
Raw spam.csv
    -> raw schema and data quality diagnostics
    -> cleaning missing / invalid / blank / duplicate rows
    -> text cleaning and spam-signal inspection
    -> outlier analysis and model_text creation
    -> train / validation / test split
    -> feature engineering from scratch
    -> manual feature selection
    -> SHAP TOP_K validation sweep
    -> Default vs Optuna model selection
    -> final training
    -> test evaluation
    -> sample inference
```

---

## 5. From-scratch compliance

Notebook hiện tại có mục `From-scratch Component Checklist`. Các thành phần cốt lõi được tự triển khai:

| Thành phần | Class / function chính | Ghi chú |
|---|---|---|
| Text cleaning | `SpamTextProcessor` | Tự xử lý lowercase, URL/email removal, whitespace, length cap. |
| Bag-of-Words / log-count | `HybridFeatureBuilderScratch` | Tự build vocabulary, count matrix, log-count transform. |
| TF-IDF | `TfidfVectorizerScratch` | Tự fit vocabulary, document frequency, IDF, TF-IDF và L2 normalization. |
| Keyword / numeric signals | `SpamSignalFeatureExtractor`, `build_keyword_matrix_v2`, `build_numeric_features_v2` | Tự tạo binary keyword và numeric spam signals. |
| Scaling numeric | `MaxAbsScalerScratch` | Tự scale numeric features bằng max absolute value. |
| Manual feature selection | `ManualFeatureSelectorScratch` | Tự variance threshold và chi-square top-k. |
| Complement Naive Bayes | `ComplementNaiveBayes` | Tự fit, predict, predict_proba. |
| Linear SVM | `LinearSVMFromScratch` | Tự train linear margin model bằng iterative optimization. |
| Metrics | `SpamModelEvaluator`, metric helper functions | Tự tính confusion matrix, accuracy, precision, recall, F1, F2, AUC, PR AUC. |
| Threshold selection | `ThresholdOptimizerScratch` | Tự sweep threshold và chọn threshold theo recall target. |
| Inference | `SpamInferenceService` | Reuse fitted preprocessors, vectorizers, scalers và selected features cho email mới. |

Thư viện hỗ trợ:

- `numpy`, `pandas`, `scipy.sparse`: xử lý dữ liệu và ma trận sparse.
- `matplotlib`: trực quan hóa.
- `shap`: hỗ trợ giải thích/ranking feature, không thay thế model chính.
- `optuna`: hỗ trợ tìm tham số, không thay thế thuật toán training chính.

Notebook hiện tại không dùng model/vectorizer/feature-selector có sẵn từ scikit-learn trong pipeline chính.

---

## 6. Data preparing chi tiết

### 6.1. Load raw data

Notebook đọc file:

```text
../data/spam.csv
```

khi chạy từ thư mục `classification/`.

Output chính:

| Output | Ý nghĩa |
|---|---|
| `df_raw` | DataFrame raw đọc trực tiếp từ CSV. |
| Raw shape | Số dòng và số cột ban đầu. |
| HTML raw preview | Bảng trực quan một số dòng đầu. |
| Raw summary cards | Tổng quan số dòng, số cột, Ham, Spam, missing, blank text, độ dài trung bình. |

### 6.2. Build raw modeling view

Từ `df_raw`, notebook tạo:

```text
df_raw_view = first two columns of df_raw
df = df_raw_view.copy()
```

Các cột chính:

```text
label
text
raw_text
label_normalized
```

Ý nghĩa:

- `text` dùng làm nội dung chính.
- `raw_text` giữ nguyên nội dung trước cleaning để phân tích URL, số, ký tự đặc biệt, uppercase.
- `label_normalized` giúp phát hiện label không hợp lệ hoặc header bị lặp.

### 6.3. Raw data quality diagnostics

Notebook kiểm tra:

- missing value theo cột;
- missing percentage;
- unique count;
- invalid label;
- blank text;
- duplicate rows;
- repeated/header-like rows;
- label distribution ban đầu.

Output:

- `Dataset Overview Before Cleaning`
- `Missing Values by Column`
- `Missing Percentage by Column`
- bảng diagnostic cho invalid/blank/duplicate/header-like rows
- biểu đồ phân phối Ham/Spam

### 6.4. Data quality cleaning

Thứ tự cleaning trong notebook:

```text
normalize label
    -> keep only ham/spam
    -> drop missing text
    -> drop blank text
    -> map ham=0, spam=1
    -> preserve raw_text
    -> drop duplicate by label + text
    -> create label_name
```

Output:

| Output | Ý nghĩa |
|---|---|
| `df` | DataFrame sạch hơn, chứa label số và text hợp lệ. |
| `Cleaning Summary` | Cho biết bao nhiêu dòng bị loại vì missing label, invalid label, missing message, blank message, duplicate. |
| Label verification table | Kiểm tra lại số lượng và tỉ lệ Ham/Spam sau cleaning. |

### 6.5. Text cleaning

Notebook tạo hàm `clean_text` để:

- chuyển text về chữ thường;
- xóa URL;
- xóa email address;
- xóa ký tự đặc biệt;
- chuẩn hóa whitespace;
- loại dòng bị rỗng sau cleaning nếu có.

Output:

| Output | Ý nghĩa |
|---|---|
| `clean_text` | Text đã làm sạch, dùng cho EDA và làm nền cho `model_text`. |
| `clean_length` | Số token sau cleaning. |
| Text cleaning quality summary | So sánh raw text và clean text theo URL/email/special/uppercase. |
| Raw vs clean preview | Bảng preview trước và sau cleaning. |

### 6.6. Spam-signal preview

Trước khi mất thông tin do cleaning, notebook trích xuất từ `raw_text`:

| Feature | Ý nghĩa |
|---|---|
| `has_url` | Email có URL hay không. |
| `has_number` | Email có chữ số hay không. |
| `digit_count` | Số chữ số trong email. |
| `special_char_count` | Số ký tự đặc biệt. |
| `exclamation_count` | Số dấu chấm than. |
| `uppercase_ratio` | Tỉ lệ chữ in hoa trên tổng chữ cái. |

Output:

- bảng mean signal theo Ham/Spam;
- biểu đồ so sánh spam-signal features.

### 6.7. Word frequency and n-gram analysis

Notebook trực quan:

- top words của Ham;
- top words của Spam;
- top bigrams của Ham/Spam;
- top trigrams của Ham/Spam.

Mục tiêu:

- kiểm tra text sau cleaning còn giữ token có ý nghĩa hay không;
- phát hiện token nhiễu còn sót lại;
- hiểu những cụm từ có khả năng phân biệt Ham và Spam.

### 6.8. Outlier analysis and handling

Notebook tính:

| Cột | Ý nghĩa |
|---|---|
| `raw_char_length` | Độ dài email theo ký tự. |
| `raw_word_count` | Độ dài email theo số từ. |
| `avg_word_length` | Độ dài trung bình của từ trong email. |
| `outlier_threshold` | Ngưỡng p99 theo word count. |

Notebook không xóa outlier tùy tiện. Thay vào đó, nó tạo `model_text` để giảm resource khi vector hóa:

| Cột | Vai trò |
|---|---|
| `clean_text` | Text sạch đầy đủ, dùng để EDA/đối chiếu. |
| `model_text` | Text sạch đã cap length, dùng để build feature cho model. |
| `model_length` | Độ dài text sau khi cap. |
| `is_length_outlier` | Cờ đánh dấu email vượt ngưỡng length. |
| `words_removed_by_cap` | Số từ bị cắt do cap. |

Output:

- length summary by label;
- histogram word/char length clipped p99;
- boxplot length theo Ham/Spam;
- top longest raw messages;
- top clean length outliers;
- bảng xác nhận số dòng outlier và cap threshold.

### 6.9. Train / validation / test split

Notebook dùng stratified split:

| Split | Tỉ lệ | Vai trò |
|---|---:|---|
| Train | 80% | Fit vocabulary, IDF, scaler, feature selector và train model. |
| Validation | 10% | Chọn threshold, TOP_K, default/Optuna branch và final selected model. |
| Test | 10% | Đánh giá cuối cùng, không dùng để chọn lại tham số. |

Output:

```text
train_df
val_df
test_df
```

Các bảng kiểm tra:

- size summary;
- label distribution theo từng split;
- percent of total;
- kiểm tra tỉ lệ Ham/Spam có ổn định giữa các split.

---

## 7. Feature engineering chi tiết

Notebook hiện tại có hai tầng feature engineering: baseline hybrid log-count và enhanced TF-IDF scratch.

### 7.1. Baseline Hybrid Feature Builder

Đây là bộ feature baseline từ scratch, sử dụng `HybridFeatureBuilderScratch`.

Cấu hình chính:

| Nhóm feature | Số lượng hiện tại | Cách tạo |
|---|---:|---|
| Unigram Bag-of-Words | 4,000 | Token 1 từ từ `model_text`, count rồi log-count. |
| Bigram Bag-of-Words | 800 | Cụm 2 từ liên tiếp từ `model_text`, count rồi log-count. |
| Character n-gram | 800 | Cụm ký tự độ dài 3-5 từ `model_text`, count rồi log-count. |
| Keyword Binary Signals | 10 | Regex keyword spam như `free`, `win`, `prize`, `urgent`, `click`, `account`. |
| Numeric Spam/Outlier Signals | 9 | URL, number, digit count, special char, exclamation, uppercase ratio, length, outlier, words removed. |
| Total | 5,619 | Ma trận feature baseline. |

Output:

```text
X_train
X_val
X_test
y_train
y_val
y_test
feature_metadata
all_feature_names
```

Bảng `Initial Feature Matrix Diagnostics` kiểm tra:

- shape của `X_train`, `X_val`, `X_test`;
- số feature trong từng nhóm;
- tổng số feature;
- tất cả feature có không âm hay không;
- có NaN hay không;
- số lượng tên feature có khớp số cột trong ma trận hay không.

### 7.2. Ý nghĩa log-count transform

Baseline text feature dùng:

```text
log(1 + count)
```

Ví dụ:

| Token | Count gốc | log(1 + count) |
|---|---:|---:|
| `free` | 3 | 1.386 |
| `win` | 1 | 0.693 |
| `urgent` | 0 | 0.000 |

Mục tiêu:

- vẫn giữ thông tin token xuất hiện nhiều hay ít;
- giảm ảnh hưởng của token lặp quá nhiều;
- giữ feature không âm để phù hợp Complement Naive Bayes.

### 7.3. Enhanced TF-IDF Scratch Builder

Notebook build TF-IDF từ scratch bằng `TfidfVectorizerScratch`.

Cấu hình chính:

| Thành phần | Giá trị |
|---|---|
| Word analyzer | `word` |
| Word n-gram range | `(1, 2)` |
| Word TF-IDF vocabulary size | `6,000` |
| Character analyzer | `char_wb` |
| Character n-gram range | `(3, 5)` |
| Character TF-IDF vocabulary size | `3,000` |
| Total text TF-IDF features | `9,000` |
| `sublinear_tf` | `True` |
| `norm` | `l2` |

Ý nghĩa:

- Word n-gram bắt từ đơn và cụm từ như `free`, `urgent`, `bank account`, `click here`.
- Character n-gram bắt biến thể ký tự, lỗi chính tả, token bị spammer biến dạng.
- TF-IDF giảm trọng số token quá phổ biến và tăng trọng số token có khả năng phân biệt tốt hơn.
- Vocabulary chỉ fit trên train set để tránh data leakage.

Output chính:

```text
X_train_text_tfidf
X_val_text_tfidf
X_test_text_tfidf
word_tfidf
char_tfidf
```

### 7.4. Enhanced keyword and numeric features

Sau TF-IDF, notebook ghép thêm keyword và numeric feature bản `v2`.

Keyword features:

```text
kw_free
kw_win
kw_prize
kw_claim
kw_urgent
kw_cash
kw_offer
kw_call
kw_click
kw_account
```

Numeric features bản `v2`:

```text
has_url
has_number
digit_count
special_char_count
exclamation_count
uppercase_ratio
```

Các numeric count được log-transform và scale bằng `MaxAbsScalerScratch`.

Output sau khi ghép:

```text
X_train_v2 = word TF-IDF + char TF-IDF + keyword + numeric
X_val_v2
X_test_v2
feature_names_v2
```

Số feature trước manual selection:

```text
6,000 word TF-IDF
+ 3,000 char TF-IDF
+    10 keyword
+     6 numeric
= 9,016 features
```

### 7.5. Manual variance and chi-square feature selection

Notebook tiếp tục giảm chiều bằng `ManualFeatureSelectorScratch`.

Quy trình:

```text
X_train_v2
    -> variance threshold from scratch
    -> chi-square score from scratch
    -> select top K = 3000
    -> X_train_v3, X_val_v3, X_test_v3
```

Thông số chính:

| Tham số | Giá trị |
|---|---:|
| Variance threshold | `0.01 * (1 - 0.01)` |
| Chi-square top-k | `3000` |

Output:

```text
X_train
X_val
X_test
all_feature_names
```

Sau bước này, `X_train`, `X_val`, `X_test` được cập nhật sang version đã qua manual feature selection để phục vụ SHAP, Optuna và model training.

---

## 8. SHAP-guided Feature Selection

Mục đích của bước SHAP là chọn subset feature tốt hơn dựa trên mức độ đóng góp của feature và kiểm tra bằng validation set.

Notebook dùng:

```text
shap.KernelExplainer
```

như thư viện hỗ trợ giải thích/ranking, còn model tạm thời vẫn là `ComplementNaiveBayes` from scratch.

### 8.1. Quy trình SHAP

```text
Train temporary Complement Naive Bayes
    -> preselect active features for SHAP stability
    -> sample background rows
    -> sample explain rows
    -> compute SHAP values
    -> aggregate mean absolute SHAP
    -> rank features
    -> run TOP_K validation sweep
    -> select balanced TOP_K
    -> apply selected feature indices to train/val/test
```

Thông số chính:

| Tham số | Giá trị / Ý nghĩa |
|---|---|
| `SHAP_PRESELECT_TARGET` | `3000` |
| Background samples | Tối đa 20 mẫu |
| Explain samples | Tối đa 20 mẫu |
| SHAP samples | `100` |
| Preferred TOP_K | `3000` |
| Recall target trong TOP_K sweep | lấy từ `RECALL_TARGET`, hiện là `0.85` |

### 8.2. TOP_K validation sweep

Notebook không chọn TOP_K một cách cảm tính. Nó thử nhiều số lượng feature khác nhau, sau đó đánh giá:

- validation accuracy;
- validation precision;
- validation recall / TPR;
- validation FPR;
- validation F1;
- validation F2;
- train accuracy;
- train recall;
- train FPR;
- train/validation gap;
- resource saving;
- overfit score.

Mục tiêu:

- không chọn quá ít feature làm mất tín hiệu;
- không chọn full feature nếu không cần thiết;
- chọn số feature cân bằng giữa performance, resource và overfitting.

Output:

```text
shap_top_k_sweep_df
best_top_k
best_top_k_threshold
shap_selected_feature_indices
best_feature_metadata
X_train
X_val
X_test
```

Sau bước này, `X_train`, `X_val`, `X_test` là ma trận feature đã qua SHAP TOP_K selection.

---

## 9. Model Selection: Default vs Optuna

Notebook hiện tại không chỉ dùng Optuna trực tiếp. Nó tách thành hai nhánh rõ ràng:

```text
Default parameters branch
Optuna parameters branch
```

cho từng thuật toán:

```text
Complement Naive Bayes
Linear SVM
```

### 9.1. Recall target

Notebook đặt:

```text
RECALL_TARGET = 0.85
```

Nghĩa là khi chọn threshold/branch, notebook ưu tiên các cấu hình có recall spam đạt ít nhất 0.85 nếu có thể. Trong các cấu hình đạt target, notebook ưu tiên accuracy/F1/precision tốt hơn.

### 9.2. Complement Naive Bayes branches

| Branch | Tham số |
|---|---|
| Default | `alpha = 1.0` |
| Optuna | search `alpha` trong khoảng `1e-3` đến `10.0`, log scale |

Số trial:

```text
NB_OPTUNA_TRIALS = 15
```

### 9.3. Linear SVM branches

Default parameters:

```text
C = 1.0
class_weight = None
learning_rate = 0.05
max_iter = 120
tol = 1e-4
```

Optuna search:

| Tham số | Không gian tìm kiếm |
|---|---|
| `C` | `1e-3` đến `10.0`, log scale |
| `class_weight` | `None` hoặc `balanced` |
| `tol` | `1e-5` đến `1e-2`, log scale |
| `learning_rate` | `0.005` đến `0.08`, log scale |
| `max_iter` | `60`, `100`, `120`, `140` |

Số trial:

```text
SVM_OPTUNA_TRIALS = 8
```

### 9.4. Cách chọn branch cuối

Với mỗi candidate, notebook:

1. train trên `X_train`, `y_train`;
2. lấy score trên validation set;
3. sweep threshold trên validation;
4. chọn threshold theo recall target;
5. tính objective score;
6. xếp hạng tất cả branch;
7. chọn final branch trước khi nhìn test set.

Output quan trọng:

```text
model_selection_candidates
model_selection_summary
final_selected_algorithm
final_selected_branch
final_selected_model
final_selected_threshold
best_nb_model
best_nb_threshold
best_svm_model
best_svm_threshold
```

---

## 10. Final training

Sau model selection, notebook train lại hoặc giữ model tốt nhất theo branch đã chọn.

### 10.1. Complement Naive Bayes final branch

Notebook luôn có phần riêng cho Complement Naive Bayes:

```text
model = ComplementNaiveBayes(alpha=final_alpha)
model.fit(X_train, y_train)
```

Sau đó validation set được dùng để kiểm tra:

- threshold đã chọn;
- accuracy;
- precision;
- recall;
- F1;
- F2;
- target recall có đạt không;
- threshold comparison giữa NB branch và Optuna reference.

### 10.2. Linear SVM final branch

Notebook cũng giữ branch Linear SVM tốt nhất:

```text
best_svm_model
best_svm_threshold
best_svm_params
```

SVM dùng `decision_function` thay vì probability. Threshold của SVM là ngưỡng trên decision score, không phải xác suất.

---

## 11. Final evaluation on test set

Test set chỉ được dùng sau khi đã chọn xong:

- feature set;
- TOP_K;
- model branch;
- hyperparameters;
- threshold.

Notebook đánh giá ba góc nhìn:

1. Complement Naive Bayes branch.
2. Linear SVM branch.
3. Final validation-selected model.

### 11.1. Metrics được tính

Notebook có các metric:

| Metric | Ý nghĩa |
|---|---|
| Accuracy | Tỉ lệ dự đoán đúng toàn bộ. |
| Precision Spam | Trong các email dự đoán Spam, tỉ lệ thật sự là Spam. |
| Recall / TPR Spam | Trong các email Spam thật, tỉ lệ model bắt được. |
| Specificity Ham | Trong các email Ham thật, tỉ lệ model giữ đúng là Ham. |
| F1-score | Trung bình điều hòa giữa precision và recall. |
| F2-score | Giống F1 nhưng ưu tiên recall mạnh hơn. |
| Balanced Accuracy | Trung bình giữa recall Spam và specificity Ham. |
| MCC | Matthews correlation coefficient, đo chất lượng tổng quát cho binary classification. |
| Cohen Kappa | Mức đồng thuận giữa dự đoán và nhãn thật sau khi tính đến may mắn ngẫu nhiên. |
| False Positive Rate | Tỉ lệ Ham bị báo nhầm thành Spam. |
| False Negative Rate | Tỉ lệ Spam bị bỏ sót thành Ham. |
| ROC AUC | Khả năng xếp Spam cao score hơn Ham trên mọi threshold. |
| PR AUC | Diện tích dưới Precision-Recall curve. |
| Average Precision | Precision trung bình theo các mức recall. |

### 11.2. Confusion matrix

Notebook hiển thị:

- confusion matrix counts;
- confusion matrix normalized;
- annotation rõ TN, FP, FN, TP.

| Thành phần | Ý nghĩa |
|---|---|
| TN | Ham dự đoán đúng là Ham. |
| FP | Ham bị báo nhầm thành Spam. |
| FN | Spam bị bỏ sót thành Ham. |
| TP | Spam dự đoán đúng là Spam. |

### 11.3. Curves

Notebook trực quan:

- ROC Curve cho NB;
- PR Curve cho NB;
- ROC Curve cho SVM;
- PR Curve cho SVM;
- comparison ROC/PR giữa NB và SVM;
- threshold sensitivity trên test chỉ để phân tích, không dùng để chọn lại threshold.

### 11.4. Error analysis

Notebook hiển thị các mẫu:

- False Positives: Ham bị dự đoán nhầm là Spam.
- False Negatives: Spam bị bỏ sót thành Ham.

Mục tiêu là hiểu lỗi thực tế của model, ví dụ:

- email Ham có nhiều token giống quảng cáo;
- email Spam thiếu keyword rõ ràng;
- email quá dài hoặc chứa nhiều token nhiễu.

### 11.5. Evaluation consistency audit

Notebook có bước audit cuối phần evaluation để kiểm tra:

- các object cần thiết có tồn tại không;
- model comparison có đủ metric không;
- metric không bị NaN/Inf không;
- FPR/FNR có được hiểu đúng chiều không;
- final model/threshold được chọn từ validation trước khi đánh giá test.

Nếu audit fail, notebook raise lỗi để người chạy biết cần chạy lại cell theo đúng thứ tự.

---

## 12. Inference on new sample emails

Notebook dự đoán 4 email mẫu bằng cả hai mô hình:

```text
Complement Naive Bayes
Linear SVM
```

Quy trình inference:

```text
sample raw emails
    -> build base frame
    -> apply same cleaning and length cap
    -> transform by fitted word_tfidf and char_tfidf
    -> build keyword and numeric features
    -> apply selected feature indices
    -> predict with Complement Naive Bayes
    -> predict with Linear SVM
    -> display result tables
```

Output NB:

| Cột | Ý nghĩa |
|---|---|
| `email_id` | ID mẫu email. |
| `prediction` | Ham hoặc Spam. |
| `spam_probability` | Xác suất Spam từ NB. |
| `threshold` | Ngưỡng NB chọn từ validation. |
| `decision_margin` | `spam_probability - threshold`. |
| `clean_length` | Độ dài text sau cleaning. |
| `raw_text_preview` | Preview email gốc. |
| `clean_text_preview` | Preview email sau cleaning. |

Output SVM:

| Cột | Ý nghĩa |
|---|---|
| `svm_decision_score` | Điểm decision function của SVM. |
| `threshold` | Ngưỡng SVM chọn từ validation. |
| `decision_margin` | `svm_decision_score - threshold`. |

NB dùng probability score, còn SVM dùng decision score. Vì vậy không nên so sánh trực tiếp xác suất NB với score SVM, mà nên so sánh kết quả validation/test metrics.

---

## 13. Appendix: Scratch Deployment Bundle

Notebook có phần appendix để kiểm tra khả năng đóng gói inference theo hướng from scratch.

Appendix kiểm tra:

- các object cần cho inference có tồn tại không;
- metadata feature selection còn khớp không;
- full feature shape trước selection;
- selected feature shape sau selection;
- expected feature count của NB/SVM/final model;
- word TF-IDF và char TF-IDF vocabulary được reuse từ train;
- keyword/numeric feature builder còn hoạt động;
- các model có thể score email mới bằng đúng số feature đã train.

Mục tiêu của appendix là đảm bảo khi đưa pipeline sang inference, feature matrix của email mới vẫn khớp với model đã fit.

---

## 14. Những điểm README cũ đã được cập nhật theo notebook hiện tại

README này đã được chỉnh lại để khớp với notebook hiện tại ở các điểm sau:

| Nội dung cũ dễ lệch | Bản hiện tại |
|---|---|
| Chỉ mô tả Complement Naive Bayes | Đã bổ sung Linear SVM from scratch và so sánh NB vs SVM. |
| Chỉ nói Optuna chung chung | Đã tách Default branch và Optuna branch cho từng thuật toán. |
| Feature count cũ `5019` | Đã cập nhật baseline `5619` và enhanced TF-IDF `9016` trước manual selection. |
| Chưa mô tả TF-IDF scratch | Đã bổ sung `TfidfVectorizerScratch`, word n-gram, char n-gram, IDF, L2 norm. |
| Chưa mô tả manual variance/chi-square | Đã bổ sung `ManualFeatureSelectorScratch`, variance threshold và chi-square top-k 3000. |
| SHAP còn mô tả đơn giản | Đã bổ sung SHAP preselection, KernelExplainer, TOP_K validation sweep, overfit/resource balance. |
| Evaluation chưa đủ metric | Đã bổ sung MCC, Cohen Kappa, FPR, FNR, ROC/PR curves, audit. |
| Inference chỉ nghiêng về NB | Đã mô tả inference cho cả NB và SVM. |
| Tài liệu phụ còn tên cũ `train-KNN.md` | Đã cập nhật thành bộ tài liệu versioned không đồng đều theo từng giai đoạn, ví dụ `train-v1.md` đến `train-v3.md` và `optuna-v1.md` đến `optuna-v10.md`. |
| Hướng mở rộng nói thêm SVM | Đã bỏ vì SVM đã có trong notebook hiện tại. |

---

## 15. Cách chạy dự án

### 15.1. Chuẩn bị môi trường

Notebook dùng Python 3.10 trong môi trường ảo `venv`.

Cài các thư viện chính:

```bash
pip install numpy pandas matplotlib scipy shap optuna ipython jupyter
```

Ghi chú:

- `scipy` được dùng cho sparse matrix.
- `shap` được dùng cho feature explanation/ranking.
- `optuna` được dùng cho hyperparameter search.
- Pipeline chính không phụ thuộc scikit-learn model/vectorizer/selector.

### 15.2. Mở notebook

Từ thư mục project:

```bash
cd CLASSIFICATION_EMAIL_SPAM/classification
jupyter notebook Classification_by_Naive_Bayes.ipynb
```

Hoặc mở trực tiếp bằng VS Code/Jupyter.

### 15.3. Chạy theo thứ tự

Notebook nên chạy từ trên xuống dưới vì các cell có phụ thuộc biến:

```text
Problem definition
-> imports and helpers
-> OOP from-scratch components
-> load raw data
-> data quality diagnostics
-> cleaning
-> text cleaning
-> outlier handling
-> train/val/test split
-> baseline feature engineering
-> TF-IDF enhanced features
-> manual feature selection
-> SHAP TOP_K selection
-> model selection Default vs Optuna
-> final NB/SVM training
-> final test evaluation
-> sample inference
-> scratch deployment bundle
```

Nếu chạy một cell phía dưới trước khi chạy cell phía trên, notebook có thể lỗi do thiếu biến như:

```text
train_df
model_text
word_tfidf
best_feature_metadata
final_selected_model
```

---

## 16. Ý nghĩa output cuối cùng

Sau khi chạy hết notebook, các output quan trọng gồm:

| Output | Ý nghĩa |
|---|---|
| `train_df`, `val_df`, `test_df` | Dữ liệu đã chuẩn bị và chia split. |
| `X_train`, `X_val`, `X_test` | Ma trận feature cuối cùng sau feature engineering/selection. |
| `y_train`, `y_val`, `y_test` | Nhãn tương ứng. |
| `all_feature_names` | Tên feature cuối cùng. |
| `feature_metadata`, `best_feature_metadata` | Metadata về feature, params, selected indices. |
| `model` | Complement Naive Bayes final branch. |
| `best_svm_model` | Linear SVM branch tốt nhất. |
| `final_selected_model` | Model được chọn cuối cùng từ validation. |
| `best_threshold`, `best_svm_threshold`, `final_selected_threshold` | Threshold chọn từ validation. |
| `model_comparison_df` | Bảng so sánh NB vs SVM trên test. |
| `evaluation_audit_df` | Bảng audit tính đầy đủ và nhất quán của evaluation. |

---

## 17. Điểm mạnh của project

- Quy trình rõ ràng từ raw data đến inference.
- Có EDA và data quality check trước khi model training.
- Có nhiều nhóm feature bổ sung cho nhau: text, keyword, numeric, outlier.
- Có cả baseline log-count và enhanced TF-IDF.
- Có feature dictionary giúp giải thích từng cột trong feature matrix.
- Có manual feature selection và SHAP validation sweep để giảm noise/resource.
- Có so sánh Default vs Optuna minh bạch.
- Có so sánh Complement Naive Bayes và Linear SVM.
- Có threshold tuning theo recall target, phù hợp bài toán spam.
- Có test evaluation nghiêm túc, không chọn lại threshold bằng test.
- Có error analysis và evaluation audit.
- Có sample inference cho email mới.
- Có appendix kiểm tra deployment bundle.

---

## 18. Hướng mở rộng phù hợp

Vì notebook hiện tại đã có NB, SVM, SHAP, Optuna và inference, các hướng mở rộng hợp lý hơn là:

- Tách các class from-scratch từ notebook thành module `.py` riêng để dễ tái sử dụng.
- Thêm unit test cho `TfidfVectorizerScratch`, `ComplementNaiveBayes`, `LinearSVMFromScratch`, metric functions và inference service.
- Lưu đầy đủ deployment bundle gồm vectorizers, scaler, selected indices, model và threshold.
- Thêm cross-validation nếu muốn kiểm tra độ ổn định qua nhiều split.
- Thử thêm Logistic Regression from scratch để so sánh với NB/SVM.
- Tạo giao diện demo nhập email và hiển thị prediction + explanation.
- Triển khai API inference bằng FastAPI hoặc Flask.

---

## 19. Kết luận

Project này không chỉ train một model phân loại email Spam/Ham, mà xây dựng một pipeline Machine Learning đầy đủ:

```text
raw data
-> data preparing
-> feature engineering from scratch
-> feature selection
-> model selection
-> final training
-> final evaluation
-> inference
```

Giá trị quan trọng của project nằm ở sự minh bạch:

- dữ liệu được kiểm tra trước khi làm sạch;
- từng feature có nguồn gốc và ý nghĩa rõ ràng;
- train/validation/test được dùng đúng vai trò;
- threshold được chọn bằng validation;
- test set chỉ dùng cho đánh giá cuối cùng;
- model cuối cùng được chọn dựa trên quy trình so sánh có kiểm soát.

Vì vậy, notebook này phù hợp để học và trình bày một quy trình text classification nghiêm túc cho bài toán spam filtering.

---

<div align="center">

## Contact

<table>
  <tr>
    <td><b>Full name</b></td>
    <td>Võ Anh Nhật</td>
  </tr>
  <tr>
    <td><b>Email</b></td>
    <td><a href="mailto:voanhnhat1612@gmail.com">voanhnhat1612@gmail.com</a></td>
  </tr>
  <tr>
    <td><b>Phone</b></td>
    <td>0335052899</td>
  </tr>
  <tr>
    <td><b>University</b></td>
    <td>Ho Chi Minh City University of Transport</td>
  </tr>
</table>

<br/>

<p><b>Thank you for visiting this project.</b></p>

</div>
