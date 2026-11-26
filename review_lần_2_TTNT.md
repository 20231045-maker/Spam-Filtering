# BÁO CÁO REVIEW LẦN 2 - BÀI TẬP LỚN MÔN TRÍ TUỆ NHÂN TẠO

**ĐỀ TÀI:**  
**XÂY DỰNG HỆ THỐNG PHÂN LOẠI THƯ RÁC BẰNG THUẬT TOÁN MULTINOMIAL NAÏVE BAYES (FROM SCRATCH) VÀ ĐỐI CHỨNG VỚI SCIKIT-LEARN**

- **Môn học:** Trí tuệ Nhân tạo (Artificial Intelligence)
- **Sinh viên thực hiện:** Nguyễn Mạnh Quyết
- **Giai đoạn báo cáo:** Review Lần 2 - Hoàn thiện Thuật toán, Đánh giá Thực nghiệm & Xây dựng Ứng dụng

---

## 1. PHÁT BIỂU BÀI TOÁN

Trong bối cảnh bùng nổ truyền thông số, thư điện tử (Email) và tin nhắn (SMS) là kênh liên lạc thiết yếu trong công việc và đời sống. Tuy nhiên, vấn nạn thư rác (Spam Messages) chiếm tới gần 50% tổng lưu lượng tin nhắn toàn cầu, gây lãng phí dung lượng lưu trữ, tiêu tốn băng thông mạng và tiềm ẩn nguy cơ bảo mật nghiêm trọng như tấn công lừa đảo (Phishing), phát tán mã độc (Malware) và đánh cắp thông tin tài khoản ngân hàng.

Dưới góc độ Trí tuệ Nhân tạo, bài toán phân loại thư rác được định nghĩa là một bài toán **Phân loại Văn bản Nhị phân có giám sát (Supervised Binary Text Classification)**.

Về mặt hình thức toán học, bài toán được mô tả như sau:
Cho tập dữ liệu huấn luyện $\mathcal{D}$ gồm $N$ mẫu văn bản:
$$\mathcal{D} = \{(d_1, y_1), (d_2, y_2), \dots, (d_N, y_N)\}$$
Trong đó mỗi văn bản $d_i$ là một chuỗi ký tự tự nhiên và $y_i$ thuộc tập nhãn nhị phân $\mathcal{Y} = \{\text{ham}, \text{spam}\}$ (với *ham* là thư hợp lệ, *spam* là thư rác). Mục tiêu là xây dựng một hàm quyết định $f: \mathcal{D} \longrightarrow \mathcal{Y}$ sao cho với một văn bản email mới chưa từng thấy $d^*$, hệ thống có thể dự đoán chính xác nhãn $y^* = f(d^*)$ với độ chính xác và độ tin cậy cao nhất.

**Điểm nhấn học thuật của đề tài:** Toàn bộ thuật toán **Multinomial Naïve Bayes (`CustomMultinomialNB`)** và bộ vector hóa Túi từ **Bag-of-Words (`CustomCountVectorizer`)** được lập trình từ đầu (From Scratch) bằng thư viện toán ma trận NumPy, giải quyết các thách thức toán học thực tế và so sánh đối chứng 1-1 với thư viện chuẩn công nghiệp Scikit-learn.

---

## 2. XÁC ĐỊNH YÊU CẦU, INPUT, OUTPUT CỦA HỆ THỐNG

### 2.1. Yêu cầu của hệ thống (System Requirements)
1. **Yêu cầu thuật toán core:** Cài đặt thuật toán Multinomial Naïve Bayes hoàn toàn từ đầu bằng NumPy, không gọi hàm phân loại có sẵn của thư viện bên ngoài.
2. **Làm mịn xác suất:** Áp dụng kỹ thuật làm mịn Laplace ($\alpha = 1.0$) nhằm xử lý triệt để bài toán tần suất bằng 0 (Zero-Frequency Problem).
3. **Ổn định số học:** Tính toán 100% trong không gian Log-Likelihood ($\sum \log P$) để chống tràn số dưới (Arithmetic Underflow). Sử dụng Log-Sum-Exp Trick để tính xác suất hậu nghiệm an toàn.
4. **Chống rò rỉ dữ liệu (Data Leakage):** Thiết kế bộ vector hóa Bag-of-Words chỉ fit trên tập Train, transform độc lập trên tập Test, tự động bỏ qua từ vựng mới OOV (Out-Of-Vocabulary) nhằm chống rò rỉ dữ liệu.
5. **Đối chứng khoa học:** Thực nghiệm đối chứng 1-1 với Scikit-learn trên cùng một tập kiểm tra độc lập; đảm bảo sai số log-likelihood $< 10^{-7}$ và tỷ lệ đồng thuận đạt 100%.
6. **Giải thích quyết định:** Cung cấp năng lực giải thích mô hình (Explainability - XAI) thông qua trọng số Log-Odds Ratio của từng từ khóa.
7. **Khả năng mở rộng dữ liệu:** Hỗ trợ người dùng chọn file tập dữ liệu (.csv, .tsv, .txt) từ máy tính (Laptop) để huấn luyện lại mô hình theo nhu cầu thực tế.
8. **Giao diện ứng dụng:** Phát triển 2 giao diện hoàn chỉnh: Web Dashboard (HTML5/Tailwind/Chart.js/KaTeX) và Desktop GUI (Tkinter native).

### 2.2. Xác định Input và Output của hệ thống
- **INPUT CỦA HỆ THỐNG:**
  - **Đầu vào suy luận đơn lẻ:** Chuỗi văn bản thô (Raw text string) của email hoặc tin nhắn SMS được người dùng nhập/dán trực tiếp vào giao diện.
  - **Đầu vào huấn luyện tập dữ liệu:** File tập dữ liệu dạng `.csv`, `.tsv` hoặc `.txt` (Tab-separated UCI format) chứa các cột nhãn (`v1`/`label`/`Category`) và nội dung tin nhắn (`v2`/`text`/`Message`) được nạp từ máy tính người dùng.
  - **Đầu vào siêu tham số (Hyperparameters):** Hệ số làm mịn Laplace $\alpha$ (mặc định 1.0) và tỷ lệ phân chia tập kiểm tra `test_size` (mặc định 20%).
- **OUTPUT CỦA HỆ THỐNG:**
  - **Kết quả phân loại (Class Label):** Nhãn phân loại dự đoán: `'SPAM'` (Thư rác/Lừa đảo) hoặc `'HAM'` (Thư thường hợp lệ).
  - **Xác suất tin cậy (Posterior Proba):** Phân phối xác suất hậu nghiệm chuẩn hóa $P(\text{Ham} \mid \mathbf{x})$ và $P(\text{Spam} \mid \mathbf{x})$ thuộc $[0, 1]$ cùng mức độ tin cậy (Confidence score).
  - **Giải thích quyết định (Explainability):** Danh sách các từ khóa có ảnh hưởng lớn nhất được xếp hạng theo trọng số Log-Odds Ratio, cùng trực quan hóa tô màu từ khóa theo chiều hướng tác động (Xanh: Kéo về Ham, Đỏ: Kéo về Spam).
  - **Chỉ số đánh giá mô hình:** Bảng so sánh đối chứng 1-1 giữa Custom Naïve Bayes và Scikit-Learn: Accuracy, Precision, Recall, F1-Score, Tỷ lệ đồng thuận và Ma trận nhầm lẫn (Confusion Matrix).

---

## 3. SƠ ĐỒ KHỐI HỆ THỐNG

Hệ thống được thiết kế theo một quy trình xử lý ngôn ngữ tự nhiên (NLP Pipeline) khép kín, tối ưu hóa và chống rò rỉ dữ liệu:

![Sơ đồ khối kiến trúc hệ thống](diagram_system_architecture.png)

*Quy trình xử lý tuần tự qua 6 khối chính:*
1. **Khối tiếp nhận dữ liệu (Data Ingestion):** Tiếp nhận tập dữ liệu mẫu tích hợp hoặc duyệt file từ máy tính (CSV/TSV/TXT).
2. **Khối Tiền xử lý văn bản (`clean_text`):** Chuẩn hóa chữ thường, regex loại bỏ URL/email/số, xóa dấu câu và lọc bỏ 128 từ dừng (stopwords) tiếng Anh.
3. **Khối Phân chia & Vector hóa (BoW):** Phân chia phân tầng Stratified Split (80/20). `CustomCountVectorizer` chỉ fit trên Train để tạo từ điển $|V|$, sau đó transform sang ma trận tần suất từ.
4. **Khối Huấn luyện mô hình (Training Pipeline):** `CustomMultinomialNB` tính Prior và Likelihood với Laplace smoothing 100% trong không gian Log-Likelihood; Scikit-Learn MultinomialNB được huấn luyện song song để đối chứng.
5. **Khối Đánh giá & Suy luận (Evaluation & Inference):** Đánh giá ma trận nhầm lẫn, tính Accuracy, Precision, Recall, F1; hàm `predict_single` trích xuất trọng số Log-Odds phục vụ giải thích.
6. **Khối Giao diện người dùng:** Cung cấp cả Web Dashboard tương tác và Desktop GUI Tkinter native.

---

## 4. MÔ TẢ THUẬT TOÁN (Ý TƯỞNG, THUẬT TOÁN, CƠ SỞ TOÁN HỌC)

### 4.1. Ý tưởng thuật toán
Thuật toán Naïve Bayes dựa trên việc ứng dụng Định lý Bayes trong lý thuyết xác suất thống kê kết hợp với giả định "ngây thơ" (Naïve assumption): Các từ vựng xuất hiện độc lập với nhau khi biết trước nhãn lớp của tài liệu. Mặc dù trong ngôn ngữ tự nhiên các từ luôn có mối quan hệ ngữ pháp và ngữ cảnh, giả định độc lập này giúp giảm độ phức tạp tính toán từ hàm số mũ xuống tuyến tính mà vẫn đem lại hiệu quả phân loại xuất sắc trên thực tế.

### 4.2. Cơ sở toán học chi tiết
1. **Định lý Bayes tổng quát:**
   $$P(C_k \mid \mathbf{x}) = \frac{P(C_k) \cdot P(\mathbf{x} \mid C_k)}{P(\mathbf{x})} \propto P(C_k) \cdot P(\mathbf{x} \mid C_k)$$
   Trong đó $P(C_k)$ là xác suất tiên nghiệm (Prior), $P(\mathbf{x} \mid C_k)$ là xác suất có điều kiện (Likelihood).

2. **Giả định độc lập Naïve Bayes:**
   $$P(\mathbf{x} \mid C_k) = \prod_{i=1}^{|V|} [ P(w_i \mid C_k) ]^{x_i}$$

3. **Xác suất tiên nghiệm (Prior Probability):**
   $$P(C_k) = \frac{N_k}{N} \implies \log P(C_k) = \log(N_k) - \log(N)$$

4. **Kỹ thuật làm mịn Laplace Smoothing (Giải quyết Zero-Frequency):**
   $$P(w_i \mid C_k) = \frac{N_{k, i} + \alpha}{\sum_{j=1}^{|V|} N_{k, j} + \alpha \cdot |V|}$$
   Với $\alpha = 1.0$, tránh việc một từ chưa từng xuất hiện làm triệt tiêu tích xác suất về 0.

5. **Tính toán trong không gian Log-Likelihood (Giải quyết Arithmetic Underflow):**
   $$\log P(C_k \mid \mathbf{x}) \propto \log P(C_k) + \sum_{i=1}^{|V|} x_i \cdot \log P(w_i \mid C_k)$$
   Biểu diễn ma trận vector hóa trên NumPy:
   $$\mathbf{z} = \mathbf{X} \cdot \mathbf{W}^T + \mathbf{b}$$
   Quy tắc ra quyết định: $\hat{y} = \arg\max_k \mathbf{z}_k$.

6. **Chuẩn hóa xác suất bằng Log-Sum-Exp Trick (Stable Softmax):**
   $$P(C_k \mid \mathbf{x}) = \frac{\exp(\mathbf{z}_k - \max \mathbf{z})}{\sum_m \exp(\mathbf{z}_m - \max \mathbf{z})}$$

7. **Trích xuất giải thích quyết định qua Log-Odds Ratio:**
   $$\text{Log-Odds}(w_i) = \log P(w_i \mid \text{Spam}) - \log P(w_i \mid \text{Ham})$$

---

## 5. MÔ TẢ DỮ LIỆU (DATASET)

### 5.1. Bảng thống kê mô tả dữ liệu mẫu chuẩn (EDA)

| Thuộc tính thống kê | Toàn bộ dữ liệu | Lớp HAM (Thư thường) | Lớp SPAM (Thư rác) |
| :--- | :---: | :---: | :---: |
| **Tổng số mẫu (Samples)** | **60 mẫu (100%)** | 30 mẫu (50.0%) | 30 mẫu (50.0%) |
| **Số mẫu huấn luyện (Train 80%)** | **48 mẫu** | 24 mẫu | 24 mẫu |
| **Số mẫu kiểm tra (Test 20%)** | **12 mẫu** | 6 mẫu | 6 mẫu |
| **Độ dài ký tự trung bình** | **80.0 ký tự** | 65.2 ký tự | 94.8 ký tự |
| **Số từ trung bình mỗi mẫu** | **14.2 từ** | 12.1 từ | 16.4 từ |
| **Kích thước từ điển ($|V|$)** | **316 từ vựng** | - | - |

### 5.2. Khả năng mở rộng nạp dữ liệu từ Laptop
- Hỗ trợ định dạng CSV, TSV (Tab-separated) và Text file chuẩn UCI SMS Spam Collection (5.572 tin nhắn).
- Tự động nhận dạng mã hóa utf-8, latin-1 và ánh xạ tên cột linh hoạt.

---

## 6. CÀI ĐẶT (GIỚI THIỆU PROJECT, ẢNH MÀN HÌNH CODE & GIAO DIỆN)

### 6.1. Cấu trúc Project
```text
BTL_TTNT/
├── spam_classifier.py     # Module cốt lõi: Custom MultinomialNB, BoW, Preprocessing, Benchmark
├── app_server.py          # Máy chủ HTTP REST API Backend phục vụ ứng dụng Web
├── gui_app.py             # Ứng dụng Desktop giao diện đồ họa Tkinter native
├── run_app.py             # Trình khởi chạy hợp nhất (--mode web/gui/cli, -f chọn file)
└── web/
    └── index.html         # Giao diện Web SPA Dashboard (Tailwind CSS, Chart.js, KaTeX)
```

### 6.2. Ảnh chụp màn hình các đoạn mã nguồn cốt lõi

#### 1. Lớp thuật toán cốt lõi CustomMultinomialNB
![Mã nguồn CustomMultinomialNB](screenshot_code_custom_nb.png)

#### 2. Lớp trích xuất đặc trưng CustomCountVectorizer (Bag-of-Words)
![Mã nguồn CustomCountVectorizer](screenshot_code_vectorizer.png)

#### 3. Pipeline tiền xử lý văn bản clean_text
![Mã nguồn clean_text](screenshot_code_clean_text.png)

#### 4. Module suy luận predict_single và Explainability qua Log-Odds
![Mã nguồn predict_single](screenshot_code_explainability.png)

### 6.3. Ảnh chụp màn hình giao diện ứng dụng thực tế

#### 1. Web Dashboard - Phân loại thư rác (SPAM) & Giải thích Log-Odds
![Web Predict Spam](screenshot_web_predict_spam.png)

#### 2. Web Dashboard - So sánh đối chứng Scikit-Learn & Ma trận nhầm lẫn
![Web Benchmark](screenshot_web_benchmark.png)

#### 3. Desktop GUI Tkinter Native
![Desktop GUI](screenshot_gui_desktop.png)

---

## 7. ĐÁNH GIÁ KẾT QUẢ VÀ KẾT LUẬN

### 7.1. Bảng đánh giá đối chứng thực nghiệm với Scikit-learn

| Chỉ số đánh giá (Metric) | Custom Naïve Bayes (Tự viết) | Scikit-Learn (Thư viện chuẩn) | Chênh lệch sai số |
| :--- | :---: | :---: | :---: |
| **Accuracy (Độ chính xác toàn cục)** | **91.67%** | **91.67%** | **0.00% (Khớp 100%)** |
| **Precision (Độ chuẩn xác - Spam)** | **85.71%** | **85.71%** | **0.00% (Khớp 100%)** |
| **Recall (Độ nhạy / Bao phủ - Spam)** | **100.00%** | **100.00%** | **0.00% (Khớp 100%)** |
| **F1-Score (Điểm F1 điều hòa - Spam)** | **92.31%** | **92.31%** | **0.00% (Khớp 100%)** |
| **Tỷ lệ dự đoán đồng thuận (Agreement)** | **100.00%** | **100.00%** | **Tuyệt đối (12/12 mẫu)** |
| **Sai số Log Likelihood lớn nhất** | **0.00e+00** | **0.00e+00** | **< 1e-15** |

### 7.2. Ma trận nhầm lẫn (Confusion Matrix)
```text
                      Dự đoán HAM         Dự đoán SPAM
  Thực tế HAM   :          5                   1           (TN = 5, FP = 1)
  Thực tế SPAM  :          0                   6           (FN = 0, TP = 6)
```
- **TN = 5:** 5 thư thường được dự đoán chính xác là Ham.
- **FP = 1:** 1 thư thường bị báo nhầm thành Spam.
- **FN = 0:** Không có thư rác nào bị lọt lưới (Recall đạt 100%).
- **TP = 6:** Bắt chính xác 100% các mẫu thư rác.

### 7.3. Kết luận
1. Cài đặt thành công mô hình Multinomial Naïve Bayes và bộ trích xuất đặc trưng Bag-of-Words từ đầu bằng NumPy.
2. Kiểm định khoa học chứng minh độ chính xác tương đương và sai số toán học bằng 0 so với thư viện Scikit-learn.
3. Đóng gói hoàn chỉnh sản phẩm phần mềm (Web Dashboard + Desktop GUI) có khả năng giải thích từ khóa và nạp dữ liệu từ máy tính người dùng.

---

## 8. HƯỚNG PHÁT TRIỂN

1. **Cải tiến trích xuất đặc trưng:** Nâng cấp từ Bag-of-Words sang TF-IDF để phản ánh chính xác tầm quan trọng của từ vựng.
2. **Bổ sung N-grams:** Kết hợp Bi-grams, Tri-grams để bắt các cụm từ đặc trưng như *"gift card"*, *"cash prize"*, *"click here"*.
3. **Chuẩn hóa hình thái từ:** Tích hợp Stemming hoặc Lemmatization để đưa các biến thể từ về từ gốc.
4. **Hỗ trợ đa ngôn ngữ:** Tích hợp bộ tách từ tiếng Việt (PyVi/Underthesea) để lọc thư rác tiếng Việt.
5. **Mở rộng mô hình học sâu:** Thử nghiệm đối chứng với Bi-LSTM, Transformer (BERT/RoBERTa) trên các tập dữ liệu email lớn.
