<div align="center">
  <img src="https://img.icons8.com/?size=512&id=T256B7gC0I20&format=png" width="100" alt="Machine Learning Icon" />
  
  <h1>🚀 MACHINE LEARNING LAB PROJECT 🧠</h1>
  
  <p>
    <b>A Comprehensive Implementation of Machine Learning Algorithms from Scratch</b>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Jupyter-F37626.svg?&style=for-the-badge&logo=Jupyter&logoColor=white" alt="Jupyter" />
    <img src="https://img.shields.io/badge/Numpy-777BB4?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
    <img src="https://img.shields.io/badge/Pandas-2C2D72?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
    <img src="https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  </p>
</div>

<hr />

## 📖 Giới thiệu (Introduction)

Repository này chứa các bài thực hành (Lab) chuyên sâu về Machine Learning. Đặc điểm nổi bật của dự án là việc **tự xây dựng (implement from scratch)** các thuật toán cốt lõi bằng `numpy` và `pandas` thay vì chỉ sử dụng các hàm có sẵn từ thư viện. Việc này giúp nắm vững bản chất toán học, cách tối ưu hóa (Gradient Descent), và cách đánh giá mô hình.

Repository được chia thành 4 thư mục chính, tương ứng với các chủ đề: Phân loại (Classification), Phân cụm (Clustering), Xử lý dữ liệu (Data Processing) và Dự báo (Regression).

---

## 📂 Cấu trúc dự án (Project Structure)

### 📧 1. CLASSIFICATION_EMAIL_SPAM
Thư mục này giải quyết bài toán phân loại Email (Spam/Ham) sử dụng các kỹ thuật xử lý ngôn ngữ tự nhiên (NLP) cơ bản và các mô hình học máy.
- **`Classification_by_Naive_Bayes.ipynb`**:
  - Implement mô hình **Complement Naive Bayes** từ đầu.
  - Tự xây dựng bộ `BagOfWordsVectorizer` (hỗ trợ `min_df`).
  - Phân tích và tinh chỉnh ngưỡng (threshold) để tối ưu hóa chỉ số `F1-score` và vẽ Precision-Recall Curve.
- **`Classification_by_SVM.ipynb`**:
  - Implement mô hình **Support Vector Machine (SVM)** sử dụng thuật toán **Gradient Descent** tối ưu hóa hàm Hinge Loss từ đầu.
  - Giải quyết bài toán Data Leakage khi chia tập Train/Test trước khi dùng TF-IDF.
  - So sánh Confusion Matrix và trực quan hóa các từ khóa (Feature Weights) ảnh hưởng mạnh nhất đến việc phân loại.

### 👥 2. CUSTOMER_CLUSTERING
Bài toán phân cụm khách hàng dựa trên các đặc trưng như Tuổi (Age), Thu nhập (Annual Income) và Điểm chi tiêu (Spending Score).
- **`Customer_clustering.ipynb`**:
  - Tự xây dựng **K-Means Clustering**, phân tích điểm khuỷu tay (Elbow Method) qua hàm tính Inertia.
  - Tự viết các hàm đánh giá chất lượng phân cụm chuyên sâu: `Silhouette Score`, `Davies-Bouldin Index`, `Calinski-Harabasz Score`.
  - Implement thuật toán mật độ **DBSCAN** từ đầu. Phân tích `K-distance plot` để xác định bán kính `eps` và loại bỏ điểm nhiễu (noise) hợp lý.
  - Trực quan hóa đặc trưng của các cụm khách hàng để đưa ra các insights kinh doanh.

### 🛠️ 3. LAB_4
- **`Lab_4.ipynb`**: 
  - Tập trung vào quá trình làm sạch dữ liệu (Data Cleaning), tiền xử lý (Preprocessing) chuẩn bị cho các bước phân tích và dự báo chuyên sâu hơn. 

### 📈 4. PREDICTING_PRODUCT_SALES
Dự báo doanh số sản phẩm dựa trên tập dữ liệu thương mại điện tử thực tế. Quá trình xử lý phức tạp từ việc join nhiều bảng dữ liệu, tạo Feature (Target Encoding, Sentiment Analysis) đến xây dựng mô hình.
- **`Predicting_product_sale_1.ipynb` & `Predicting_product_sale_2.ipynb`**:
  - **Khám phá dữ liệu (EDA)**: Vẽ các biểu đồ chuyên nghiệp phân tích giá cả, chi phí vận chuyển, sự phân bố địa lý của người mua và phương thức thanh toán.
  - Implement **Linear Regression** và **SVR (Support Vector Regression)** từ đầu. Đặc biệt, có hiệu ứng trực quan hóa biểu đồ "Ống nước Epsilon" (Epsilon Tube) mô tả cách SVR hoạt động.
  - Đánh giá và so sánh toàn diện 6 mô hình (Linear, Lasso, Ridge, Decision Tree, Random Forest, Gradient Boosting).
  - Sử dụng các độ đo đánh giá chuyên sâu như RMSE, MAE, R², và WMAPE.

---

## 💻 Hướng dẫn chạy code (How to run)

Yêu cầu môi trường Python 3.8+ và các thư viện trong danh sách. Cài đặt các thư viện cơ bản:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Để xem các bài lab, bạn chỉ cần khởi chạy Jupyter Notebook:

```bash
cd /Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB
jupyter notebook
```

Dưới đây là một đoạn code ví dụ minh họa cách Class SVM được xây dựng trong project:

```python
class SVM_Scratch:
    def __init__(self, lr=0.01, lambda_param=0.01, n_iters=1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y[idx] * (np.dot(x_i, self.w) + self.b) >= 1
                if condition:
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.lr * (2 * self.lambda_param * self.w - y[idx] * x_i)
                    self.b += self.lr * y[idx] 
                    
    def predict(self, X):
        approx = np.dot(X, self.w) + self.b
        return np.sign(approx)
```

---

<div align="center">
  <h2>📬 Liên hệ (Contact Information)</h2>
  
  <table>
    <tr>
      <td>🧑‍💻 <b>Tác giả:</b></td>
      <td><b>Võ Anh Nhật</b></td>
    </tr>
    <tr>
      <td>📧 <b>Email:</b></td>
      <td><a href="mailto:voanhnhat1612@gmail.com">voanhnhat1612@gmail.com</a></td>
    </tr>
    <tr>
      <td>📱 <b>Điện thoại:</b></td>
      <td>0335052899</td>
    </tr>
    <tr>
      <td>🎓 <b>Trường đại học:</b></td>
      <td>Ho Chi Minh City University of Transport</td>
    </tr>
  </table>
  
  <p><i>Cảm ơn bạn đã quan tâm đến dự án này. Nếu có bất kỳ câu hỏi nào, đừng ngần ngại liên hệ!</i></p>
</div>
