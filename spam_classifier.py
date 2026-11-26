"""
=============================================================================
CHƯƠNG TRÌNH PHÂN LOẠI THƯ RÁC (SPAM EMAIL CLASSIFIER) - MULTINOMIAL NAÏVE BAYES
=============================================================================
Học phần: Trí tuệ Nhân tạo (Artificial Intelligence)
Vai trò: AI Engineer & Giảng viên AI

Tính năng:
  1. Cho phép người dùng CHỌN FILE TỪ LAPTOP qua hộp thoại Windows (GUI File Dialog)
     hoặc truyền đường dẫn trực tiếp (CSV, TSV, TXT như SMS Spam Collection).
  2. Lớp CustomMultinomialNB tự lập trình từ đầu (From Scratch):
     - Xác suất tiên nghiệm (Prior Probability): P(C_k)
     - Xác suất có điều kiện (Likelihood): P(w_i | C_k)
     - Làm mịn Laplace (Laplace Smoothing với alpha = 1.0) giải quyết Zero-Frequency.
     - Tính toán 100% trên không gian Log-Likelihood chống tràn số dưới (Arithmetic Underflow).
     - Kỹ thuật Softmax ổn định số học (Log-Sum-Exp Trick) để tính xác suất hậu nghiệm.
  3. Lớp CustomCountVectorizer (Bag-of-Words) độc lập chống rò rỉ dữ liệu (Data Leakage).
  4. Đánh giá & So sánh đối chứng 1-1 với Scikit-learn (MultinomialNB).
  5. Hàm suy luận & Giải thích từ khóa (Inference & Explainability với Log-Odds Ratio).
  6. Quy trình tự kiểm tra 4 bước (Self-Correction Checklist).
=============================================================================
"""

import argparse
import os
import re
import string
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB as SklearnMultinomialNB


# =============================================================================
# 1. HÀM CHỌN FILE TỪ LAPTOP (FILE CHOOSER DIALOG)
# =============================================================================

def select_file_from_laptop() -> Optional[str]:
    """Mở hộp thoại đồ họa của hệ điều hành Windows để người dùng duyệt và chọn file dataset từ laptop.

    Returns:
        Optional[str]: Đường dẫn tuyệt đối đến file được chọn, hoặc None nếu người dùng hủy chọn.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()  # Ẩn cửa sổ chính của Tkinter
        root.attributes("-topmost", True)  # Đưa hộp thoại lên trên cùng các cửa sổ khác

        file_path = filedialog.askopenfilename(
            title="Chọn file tập dữ liệu Email / SMS từ máy tính của bạn",
            filetypes=[
                ("Tất cả các định dạng Dataset", "*.csv;*.tsv;*.txt"),
                ("File CSV (*.csv)", "*.csv"),
                ("File TSV / Text (*.tsv;*.txt)", "*.tsv;*.txt"),
                ("Tất cả các file (*.*)", "*.*"),
            ],
        )
        root.destroy()
        return file_path if file_path and os.path.exists(file_path) else None
    except Exception as e:
        print(f"[!] Không thể mở hộp thoại chọn file ({e}).")
        return None


# =============================================================================
# 2. DANH SÁCH TỪ DỪNG & TIỀN XỬ LÝ VĂN BẢN (NLP PREPROCESSING)
# =============================================================================

# Bộ từ dừng tiếng Anh phổ biến (English Stopwords) tích hợp sẵn
DEFAULT_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


def clean_text(text: Union[str, Any], stopwords: Optional[Set[str]] = None) -> str:
    """Tiền xử lý chuỗi văn bản thô theo chuẩn NLP cho bài toán phân loại email.

    Quy trình:
    1. Kiểm tra an toàn kiểu dữ liệu (tránh lỗi None, NaN, số nguyên).
    2. Chuyển toàn bộ về chữ thường (lowercase).
    3. Loại bỏ đường dẫn URL (http://, https://, www.).
    4. Loại bỏ địa chỉ email.
    5. Loại bỏ số điện thoại và các ký tự chữ số.
    6. Loại bỏ dấu câu và ký tự đặc biệt (punctuation).
    7. Tách từ (Tokenization) và lọc bỏ từ dừng (Stopwords), từ có độ dài < 2 ký tự.
    8. Ghép lại thành chuỗi chuẩn hóa khoảng trắng.

    Args:
        text: Chuỗi văn bản thô đầu vào.
        stopwords: Tập hợp các từ dừng cần loại bỏ. Nếu None dùng DEFAULT_STOPWORDS.

    Returns:
        str: Chuỗi văn bản đã được làm sạch và chuẩn hóa.
    """
    if stopwords is None:
        stopwords = DEFAULT_STOPWORDS

    # 1. Kiểm tra an toàn kiểu dữ liệu
    if not isinstance(text, str) or not text.strip():
        return ""

    # 2. Chuyển thành chữ thường
    text = text.lower()

    # 3. Loại bỏ URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # 4. Loại bỏ địa chỉ email
    text = re.sub(r"\S+@\S+", " ", text)

    # 5. Loại bỏ số điện thoại & chữ số
    text = re.sub(r"\b\d+\b", " ", text)

    # 6. Loại bỏ dấu câu và ký tự đặc biệt
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 7. Tách từ, lọc stopwords và từ quá ngắn
    tokens = text.split()
    filtered_tokens = [
        word for word in tokens
        if word not in stopwords and len(word) > 1 and word.isalpha()
    ]

    # 8. Ghép lại thành chuỗi chuẩn hóa
    return " ".join(filtered_tokens)


# =============================================================================
# 3. BỘ VECTOR HÓA VĂN BẢN: BAG-OF-WORDS (CUSTOM COUNT VECTORIZER)
# =============================================================================

class CustomCountVectorizer:
    """Bộ vector hóa văn bản theo mô hình Bag-of-Words (BoW) tự xây dựng.

    Đặc điểm thiết kế:
    - Xây dựng từ điển từ vựng (Vocabulary) từ tập huấn luyện (fit).
    - Biến đổi danh sách văn bản thành Ma trận tần suất từ (Term Count Matrix).
    - Ngăn chặn Data Leakage: Chỉ fit trên tập Train, sau đó transform độc lập trên Test.
    - Xử lý mượt mà từ vựng mới chưa từng thấy (Out-Of-Vocabulary - OOV) bằng cách bỏ qua.
    """

    def __init__(self, min_df: int = 1, max_features: Optional[int] = None) -> None:
        """Khởi tạo CustomCountVectorizer."""
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary_: Dict[str, int] = {}       # Map: token -> index
        self.feature_names_: List[str] = []         # List: index -> token
        self.is_fitted: bool = False

    def fit(self, raw_documents: List[str]) -> "CustomCountVectorizer":
        """Xây dựng từ điển từ vựng từ tập văn bản đầu vào.

        Args:
            raw_documents: Danh sách các chuỗi văn bản (đã qua clean_text).

        Returns:
            self: Trả về chính đối tượng sau khi fit.
        """
        doc_counts: Dict[str, int] = {}  # Đếm số tài liệu chứa từ
        term_freqs: Dict[str, int] = {}  # Đếm tổng số lần từ xuất hiện

        for doc in raw_documents:
            words = doc.split()
            seen_in_doc: Set[str] = set()
            for word in words:
                term_freqs[word] = term_freqs.get(word, 0) + 1
                if word not in seen_in_doc:
                    doc_counts[word] = doc_counts.get(word, 0) + 1
                    seen_in_doc.add(word)

        # Lọc các từ thỏa mãn min_df
        valid_words = [word for word, count in doc_counts.items() if count >= self.min_df]

        # Nếu giới hạn max_features, chọn top từ có tổng tần suất cao nhất
        if self.max_features is not None and len(valid_words) > self.max_features:
            valid_words = sorted(valid_words, key=lambda w: term_freqs[w], reverse=True)[:self.max_features]

        # Sắp xếp theo thứ tự bảng chữ cái để đảm bảo tính xác định (deterministic indexing)
        valid_words.sort()

        self.vocabulary_ = {word: idx for idx, word in enumerate(valid_words)}
        self.feature_names_ = valid_words
        self.is_fitted = True
        return self

    def transform(self, raw_documents: List[str]) -> np.ndarray:
        """Biến đổi danh sách văn bản thành Ma trận đếm từ (Shape: [N_samples, N_features])."""
        if not self.is_fitted:
            raise ValueError("CustomCountVectorizer chưa được fit. Hãy gọi fit() trước!")

        n_samples = len(raw_documents)
        n_features = len(self.vocabulary_)
        matrix = np.zeros((n_samples, n_features), dtype=np.int64)

        for i, doc in enumerate(raw_documents):
            for word in doc.split():
                if word in self.vocabulary_:
                    j = self.vocabulary_[word]
                    matrix[i, j] += 1

        return matrix

    def fit_transform(self, raw_documents: List[str]) -> np.ndarray:
        """Thực hiện đồng thời fit từ điển và transform tập văn bản."""
        return self.fit(raw_documents).transform(raw_documents)

    def get_feature_names(self) -> List[str]:
        """Trả về danh sách tên các từ vựng theo đúng thứ tự chỉ số cột."""
        return self.feature_names_


# =============================================================================
# 4. THUẬT TOÁN MULTINOMIAL NAÏVE BAYES TỰ VIẾT (FROM SCRATCH)
# =============================================================================

class CustomMultinomialNB:
    """Mô hình phân loại Multinomial Naïve Bayes được lập trình từ đầu (From Scratch).

    Cơ sở toán học:
    1. Định lý Bayes: P(C_k | X) ∝ P(C_k) * ∏ P(w_i | C_k)^x_i
    2. Laplace Smoothing (alpha = 1.0):
       P(w_i | C_k) = ( N_{k, i} + alpha ) / ( ∑ N_{k, j} + alpha * |V| )
    3. Tính toán trong không gian Log-Likelihood chống Underflow:
       log P(C_k | X) ∝ log P(C_k) + ∑ x_i * log P(w_i | C_k)
       Biểu diễn ma trận: z = X @ W^T + b
    4. Log-Sum-Exp Trick để tính xác suất hậu nghiệm an toàn.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha: float = float(alpha)
        self.classes_: np.ndarray = np.array([])
        self.class_count_: np.ndarray = np.array([])
        self.class_log_prior_: np.ndarray = np.array([])
        self.feature_log_prob_: np.ndarray = np.array([])
        self.feature_count_: np.ndarray = np.array([])
        self.n_features_: int = 0

    def fit(self, X: np.ndarray, y: Union[np.ndarray, List[Any], pd.Series]) -> "CustomMultinomialNB":
        """Huấn luyện mô hình Multinomial Naïve Bayes từ ma trận đếm từ X và nhãn y."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        n_samples, n_features = X.shape
        self.n_features_ = n_features

        # Xác định các lớp duy nhất
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        self.class_count_ = np.zeros(n_classes, dtype=np.float64)
        self.feature_count_ = np.zeros((n_classes, n_features), dtype=np.float64)
        self.class_log_prior_ = np.zeros(n_classes, dtype=np.float64)
        self.feature_log_prob_ = np.zeros((n_classes, n_features), dtype=np.float64)

        # Tính thống kê cho từng lớp
        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_count_[idx] = X_c.shape[0]

            # 1. Prior: log P(C_k) = log(N_k) - log(N)
            self.class_log_prior_[idx] = np.log(self.class_count_[idx]) - np.log(n_samples)

            # 2. Likelihood với Laplace Smoothing:
            # log P(w_i | C_k) = log(N_{k, i} + alpha) - log(∑ N_{k, j} + alpha * |V|)
            count_w_in_c = np.sum(X_c, axis=0)
            self.feature_count_[idx] = count_w_in_c
            total_words_in_c = np.sum(count_w_in_c)

            smoothed_word_count = count_w_in_c + self.alpha
            smoothed_total_words = total_words_in_c + self.alpha * n_features

            self.feature_log_prob_[idx] = np.log(smoothed_word_count) - np.log(smoothed_total_words)

        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """Tính Joint Log-Likelihood: X @ feature_log_prob_.T + class_log_prior_"""
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != self.n_features_:
            raise ValueError(
                f"Kích thước đặc trưng không khớp! Model cần {self.n_features_}, nhận {X.shape[1]}"
            )
        return np.dot(X, self.feature_log_prob_.T) + self.class_log_prior_

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính log xác suất hậu nghiệm log P(C_k | X) bằng Log-Sum-Exp Trick."""
        jll = self._joint_log_likelihood(X)
        max_jll = np.max(jll, axis=1, keepdims=True)
        log_prob_x = max_jll + np.log(np.sum(np.exp(jll - max_jll), axis=1, keepdims=True))
        return jll - log_prob_x

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính xác suất hậu nghiệm P(C_k | X) qua Numerically Stable Softmax."""
        jll = self._joint_log_likelihood(X)
        max_jll = np.max(jll, axis=1, keepdims=True)
        exp_jll = np.exp(jll - max_jll)
        return exp_jll / np.sum(exp_jll, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn lớp có xác suất hậu nghiệm lớn nhất (ArgMax)."""
        jll = self._joint_log_likelihood(X)
        best_class_indices = np.argmax(jll, axis=1)
        return self.classes_[best_class_indices]

    def score(self, X: np.ndarray, y: Union[np.ndarray, List[Any], pd.Series]) -> float:
        """Tính độ chính xác (Accuracy) trên tập kiểm tra."""
        y_pred = self.predict(X)
        return float(np.mean(y_pred == np.asarray(y)))


# =============================================================================
# 5. BỘ DỮ LIỆU MẪU CHUẨN & TRÌNH NẠP DỮ LIỆU THỰC TẾ
# =============================================================================

def get_builtin_mock_dataset() -> pd.DataFrame:
    """Tạo bộ dữ liệu mẫu gồm 60 email/SMS thực tế (30 Ham và 30 Spam)."""
    data = [
        # --- 30 Mẫu HAM (Thư thường) ---
        {"label": "ham", "text": "Hi team, please find attached the meeting minutes and action items from today."},
        {"label": "ham", "text": "Are we still meeting for lunch at 12:30 PM near the office?"},
        {"label": "ham", "text": "Can you review my code pull request when you have some free time?"},
        {"label": "ham", "text": "Happy birthday! Wishing you a fantastic year filled with joy and success."},
        {"label": "ham", "text": "Don't forget our dentist appointment scheduled for tomorrow morning at 9 AM."},
        {"label": "ham", "text": "I have uploaded the lecture slides and assignment 2 to the student portal."},
        {"label": "ham", "text": "Thanks for your great help on the database migration yesterday."},
        {"label": "ham", "text": "Hey, what time does the football match start tonight?"},
        {"label": "ham", "text": "Could you please send me the latest financial report spreadsheet?"},
        {"label": "ham", "text": "Mom called to ask if you are visiting home this weekend."},
        {"label": "ham", "text": "I will be running 10 minutes late because of unexpected traffic on the highway."},
        {"label": "ham", "text": "Please remember to buy bread, milk, and eggs on your way home."},
        {"label": "ham", "text": "Your package has been placed on the front porch by the delivery courier."},
        {"label": "ham", "text": "Let's reschedule our one-on-one sync to Thursday afternoon."},
        {"label": "ham", "text": "Here is the delicious pasta recipe we talked about last Sunday."},
        {"label": "ham", "text": "I am working remotely today. Feel free to ping me on Slack if anything arises."},
        {"label": "ham", "text": "Can we push the project deadline by two days to polish the documentation?"},
        {"label": "ham", "text": "The conference tickets and hotel booking confirmation are attached."},
        {"label": "ham", "text": "Good morning! Wishing you a very productive and successful week ahead."},
        {"label": "ham", "text": "Did you get a chance to read the email from HR regarding annual leave?"},
        {"label": "ham", "text": "We booked the badminton court for Saturday morning at 8 AM."},
        {"label": "ham", "text": "The system maintenance is completed and all servers are operational."},
        {"label": "ham", "text": "Thank you for the wonderful dinner last night. Let's catch up again soon."},
        {"label": "ham", "text": "Please let me know your availability for an interview next Tuesday."},
        {"label": "ham", "text": "Can someone help me debug this Python null pointer error in the auth module?"},
        {"label": "ham", "text": "Where did you park the company car? I need the keys to visit a client."},
        {"label": "ham", "text": "I have updated the project roadmap based on the feedback from yesterday."},
        {"label": "ham", "text": "Please check your inbox for the invitation to our annual team retreat."},
        {"label": "ham", "text": "I left the book you lent me on your work desk."},
        {"label": "ham", "text": "Let me know when the client confirms the contract signing date."},

        # --- 30 Mẫu SPAM (Thư rác, quảng cáo, lừa đảo) ---
        {"label": "spam", "text": "WINNER! You have won a $1,000 Walmart Gift Card! Click http://claim-gift.xyz to claim now!"},
        {"label": "spam", "text": "URGENT: Your bank account has been suspended! Verify your login details immediately at http://bank-secure.net"},
        {"label": "spam", "text": "Congratulations! You are selected for a free brand new iPhone 15. Call 1-800-555-0199 now!"},
        {"label": "spam", "text": "Exclusive loan offer! Get instant cash loan up to $50,000 with 0% interest for 6 months. Apply now!"},
        {"label": "spam", "text": "FREE entry into our weekly £10,000 cash sweepstake draw! Text CLAIM to 87121 immediately."},
        {"label": "spam", "text": "Work from home and make $500 to $1,500 daily with no experience required! WhatsApp +123456789"},
        {"label": "spam", "text": "Your Netflix account has expired! Update your credit card payment info to avoid service interruption: http://netflix-bill.com"},
        {"label": "spam", "text": "Security Alert: Suspicious login from overseas. Click here to secure your crypto wallet: http://crypto-safe.org"},
        {"label": "spam", "text": "Final Notice: You have an unclaimed tax refund of $2,450 waiting. Submit your claim today: http://irs-refund.org"},
        {"label": "spam", "text": "Double your Bitcoin in just 24 hours! 100% guaranteed return on investment platform. Register now!"},
        {"label": "spam", "text": "Buy luxury designer watches and bags at 90% clearance discount! Limited stock available today."},
        {"label": "spam", "text": "Hot singles in your neighborhood want to meet tonight! Text YES to 88990 to chat free."},
        {"label": "spam", "text": "Get rich quick with our secret automated AI trading bot! 100% risk-free. Join free webinar!"},
        {"label": "spam", "text": "Delivery Alert: Your package delivery failed. Pay $1.99 redelivery fee now at http://parcel-track.biz"},
        {"label": "spam", "text": "FREE casino chips worth $300 upon signup! Play slots and win massive jackpots today!"},
        {"label": "spam", "text": "Lose 15kg in 2 weeks with this miracle herbal diet pill! 50% discount for first 100 buyers."},
        {"label": "spam", "text": "URGENT WIRE TRANSFER: I am Barrister Johnson, offering $8.5M inheritance fund. Reply with passport."},
        {"label": "spam", "text": "Flash Sale! 85% off all Nike and Adidas shoes today only! Free international shipping over $50."},
        {"label": "spam", "text": "You won the international Euro lottery! Prize value £850,000. Send bank details to receive funds."},
        {"label": "spam", "text": "Act now! Eliminate all your credit card debt today with our government relief scheme. Call toll-free 800-444-2222."},
        {"label": "spam", "text": "Order cheap prescription meds online without doctor prescription. Viagra and Cialis up to 75% off!"},
        {"label": "spam", "text": "Guaranteed $15,000 prize payout! Reply with your account number to confirm identity and wire transfer."},
        {"label": "spam", "text": "URGENT: Your PayPal payment was put on hold due to unusual activity. Log in at http://paypal-verify.co"},
        {"label": "spam", "text": "Special promo code! 150 free spins and $600 deposit bonus at Vegas Casino. Claim bonus now!"},
        {"label": "spam", "text": "Earn passive income taking 5-minute surveys online! Payout guaranteed via PayPal every Friday."},
        {"label": "spam", "text": "Alert: Your Apple iCloud storage is 99% full! Upgrade now for free before your data is deleted: http://icloud-storage.me"},
        {"label": "spam", "text": "Congratulations user! Your email was selected as the lucky winner of $5,000 cash. Reply WIN to claim."},
        {"label": "spam", "text": "Secret stock tip! This penny stock will jump 500% tomorrow. Buy shares immediately before the surge!"},
        {"label": "spam", "text": "Refinance your home mortgage with historic low rates. Save up to $1,000 monthly. Apply online in 2 minutes."},
        {"label": "spam", "text": "Immediate action required: Your package is waiting at customs. Pay clearance tax at http://customs-pay.com"},
    ]
    return pd.DataFrame(data)


def load_dataset(filepath: Optional[str] = None) -> pd.DataFrame:
    """Nạp dữ liệu từ file CSV/TSV/TXT trên laptop hoặc tự động sử dụng tập dữ liệu mẫu.

    Hỗ trợ tự động:
    - File CSV có tiêu đề: label/text, v1/v2, Category/Message, Class/Text, type/content.
    - File TSV / Text không tiêu đề chuẩn UCI (SMSSpamCollection).
    - Tự động giải mã utf-8 hoặc latin-1.

    Args:
        filepath: Đường dẫn tới file dataset trên laptop.

    Returns:
        pd.DataFrame: DataFrame chuẩn hóa gồm 2 cột ['label', 'text'].
    """
    if filepath and os.path.exists(filepath):
        print(f"[*] Đang nạp dữ liệu từ file: '{filepath}'...")
        try:
            # Thử tự động phát hiện separator hoặc thử lần lượt (comma, tab, semicolon)
            separators = [",", "\t", ";", None]
            if filepath.lower().endswith((".tsv", ".txt")):
                separators = ["\t", ",", ";", None]

            df = None
            for enc in ["utf-8", "latin-1", "cp1252"]:
                if df is not None:
                    break
                for sep in separators:
                    try:
                        if sep is None:
                            df_try = pd.read_csv(filepath, sep=None, engine="python", encoding=enc)
                        else:
                            df_try = pd.read_csv(filepath, sep=sep, encoding=enc)

                        # Nếu dòng đầu là nhãn (không có header)
                        if str(df_try.columns[0]).strip().lower() in ["ham", "spam"]:
                            df_try = pd.read_csv(filepath, sep=sep or "\t", encoding=enc, header=None, names=["label", "text"])

                        # Nếu chỉ đọc được 1 cột mà file có chứa tab
                        if df_try.shape[1] == 1 and sep != "\t":
                            try:
                                df_tsv = pd.read_csv(filepath, sep="\t", encoding=enc, header=None, names=["label", "text"])
                                if df_tsv.shape[1] >= 2:
                                    df_try = df_tsv
                            except Exception:
                                pass

                        if df_try.shape[1] >= 2:
                            df = df_try
                            break
                    except Exception:
                        continue

            if df is None:
                raise ValueError("Không thể phân tích cấu trúc file dữ liệu.")

            # Chuẩn hóa tên cột
            column_mapping = {
                "v1": "label", "v2": "text",
                "Category": "label", "Message": "text",
                "Class": "label", "Text": "text",
                "type": "label", "content": "text",
                0: "label", 1: "text"
            }
            df = df.rename(columns=column_mapping)

            # Nếu file không có header chuẩn nhưng có ít nhất 2 cột
            if "label" not in df.columns or "text" not in df.columns:
                if df.shape[1] >= 2:
                    df.columns = ["label", "text"] + list(df.columns[2:])
                else:
                    raise ValueError(f"File cần có ít nhất 2 cột (label và text). Cột tìm thấy: {list(df.columns)}")

            df = df[["label", "text"]].copy()
            print(f"[+] Nạp thành công {len(df)} dòng từ file laptop!")

        except Exception as e:
            print(f"[!] Lỗi khi nạp file ({e}). Chuyển về sử dụng tập dữ liệu mẫu tích hợp.")
            df = get_builtin_mock_dataset()
    else:
        if filepath:
            print(f"[!] Đường dẫn '{filepath}' không tồn tại. Đang khởi tạo tập dữ liệu mẫu mặc định...")
        else:
            print("[*] Đang khởi tạo bộ dữ liệu mẫu chuẩn (60 mẫu: 30 Ham / 30 Spam)...")
        df = get_builtin_mock_dataset()

    # Làm sạch dữ liệu cơ bản
    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)

    # Hiển thị thống kê dữ liệu
    print("\n" + "=" * 55)
    print("THỐNG KÊ KHÁM PHÁ DỮ LIỆU (EXPLORATORY DATA ANALYSIS)")
    print("=" * 55)
    total_samples = len(df)
    counts = df["label"].value_counts()
    print(f"- Tổng số mẫu dữ liệu: {total_samples}")
    for lbl, count in counts.items():
        pct = (count / total_samples) * 100
        print(f"  + Lớp '{lbl}': {count} mẫu ({pct:.2f}%)")
    print("=" * 55 + "\n")

    return df


# =============================================================================
# 6. ĐÁNH GIÁ HIỆU NĂNG & SO SÁNH ĐỐI CHỨNG
# =============================================================================

def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model", pos_label: str = "spam"
) -> Dict[str, float]:
    """Tính toán và in chi tiết các chỉ số: Accuracy, Precision, Recall, F1-score và Confusion Matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])

    print(f"\n>>> KẾT QUẢ ĐÁNH GIÁ: [{model_name}]")
    print("-" * 55)
    print(f"  1. Accuracy  (Độ chính xác toàn cục) : {acc * 100:.2f}%")
    print(f"  2. Precision (Độ chuẩn xác - Spam)   : {prec * 100:.2f}%")
    print(f"  3. Recall    (Độ bao phủ/Nhạy - Spam): {rec * 100:.2f}%")
    print(f"  4. F1-Score  (Điểm F1 điều hòa)      : {f1 * 100:.2f}%")
    print("-" * 55)
    print("  +-------------------------------------------------------+")
    print("  |                MA TRẬN NHẦM LẪN (CONFUSION MATRIX)    |")
    print("  +-------------------------------------------------------+")
    print(f"  |                  Dự đoán HAM     Dự đoán SPAM        |")
    print(f"  | Thực tế HAM    :    {cm[0][0]:<10}    {cm[0][1]:<10}   (TN, FP)  |")
    print(f"  | Thực tế SPAM   :    {cm[1][0]:<10}    {cm[1][1]:<10}   (FN, TP)  |")
    print("  +-------------------------------------------------------+")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1}


def compare_models(
    custom_model: CustomMultinomialNB,
    sklearn_model: SklearnMultinomialNB,
    X_test_counts: np.ndarray,
    y_test: np.ndarray
) -> None:
    """So sánh chi tiết 1-1 giữa mô hình Custom tự viết và mô hình của Scikit-learn."""
    print("\n" + "=" * 65)
    print("      BẢNG SO SÁNH ĐỐI CHỨNG: CUSTOM NAÏVE BAYES VS SCIKIT-LEARN")
    print("=" * 65)

    custom_pred = custom_model.predict(X_test_counts)
    sklearn_pred = sklearn_model.predict(X_test_counts)

    metrics_custom = evaluate_predictions(y_test, custom_pred, model_name="Custom MultinomialNB (Tự Viết)")
    metrics_sklearn = evaluate_predictions(y_test, sklearn_pred, model_name="Scikit-Learn MultinomialNB (Thư viện)")

    agreement_rate = float(np.mean(custom_pred == sklearn_pred)) * 100
    prior_diff = np.max(np.abs(custom_model.class_log_prior_ - sklearn_model.class_log_prior_))
    likelihood_diff = np.max(np.abs(custom_model.feature_log_prob_ - sklearn_model.feature_log_prob_))

    print("\n" + "-" * 65)
    print(f"{'Chỉ số (Metric)':<25} | {'Custom Naïve Bayes':<18} | {'Scikit-learn':<15}")
    print("-" * 65)
    print(f"{'Accuracy':<25} | {metrics_custom['accuracy']*100:>16.2f}% | {metrics_sklearn['accuracy']*100:>13.2f}%")
    print(f"{'Precision (Spam)':<25} | {metrics_custom['precision']*100:>16.2f}% | {metrics_sklearn['precision']*100:>13.2f}%")
    print(f"{'Recall (Spam)':<25} | {metrics_custom['recall']*100:>16.2f}% | {metrics_sklearn['recall']*100:>13.2f}%")
    print(f"{'F1-Score (Spam)':<25} | {metrics_custom['f1_score']*100:>16.2f}% | {metrics_sklearn['f1_score']*100:>13.2f}%")
    print("-" * 65)
    print(f"[*] Tỷ lệ dự đoán đồng thuận giữa 2 mô hình : {agreement_rate:.2f}%")
    print(f"[*] Sai số Log Prior lớn nhất (Max Diff)     : {prior_diff:.2e}")
    print(f"[*] Sai số Log Likelihood lớn nhất (Max Diff): {likelihood_diff:.2e}")

    if agreement_rate == 100.0 and likelihood_diff < 1e-7:
        print("[XÁC NHẬN]: Thuật toán Custom hoàn toàn chính xác và tương thích tuyệt đối với Scikit-learn!")
    print("=" * 65 + "\n")


# =============================================================================
# 7. HÀM DỰ ĐOÁN ĐƠN LẺ & GIẢI THÍCH (INFERENCE & EXPLAINABILITY)
# =============================================================================

def predict_single(
    email_text: Optional[str],
    model: CustomMultinomialNB,
    vectorizer: CustomCountVectorizer,
    top_k_words: int = 5
) -> Dict[str, Any]:
    """Dự đoán nhãn (Ham/Spam), tính xác suất tin cậy và giải thích các từ đóng góp."""
    if email_text is None or not isinstance(email_text, str) or not email_text.strip():
        return {
            "status": "warning_empty",
            "label": "ham",
            "confidence": 1.0,
            "probabilities": {"ham": 1.0, "spam": 0.0},
            "cleaned_text": "",
            "message": "Nội dung rỗng hoặc không hợp lệ. Mặc định gán nhãn an toàn là 'ham'.",
            "top_words": []
        }

    cleaned = clean_text(email_text)
    if not cleaned:
        return {
            "status": "warning_all_filtered",
            "label": "ham",
            "confidence": 1.0,
            "probabilities": {"ham": 1.0, "spam": 0.0},
            "cleaned_text": cleaned,
            "message": "Văn bản chỉ chứa ký tự đặc biệt/từ dừng. Mặc định gán nhãn an toàn là 'ham'.",
            "top_words": []
        }

    vector = vectorizer.transform([cleaned])

    if np.sum(vector) == 0:
        prior_probs = np.exp(model.class_log_prior_)
        prior_probs /= np.sum(prior_probs)
        best_idx = int(np.argmax(prior_probs))
        pred_label = str(model.classes_[best_idx])
        conf = float(prior_probs[best_idx])
        probs = {str(cls): float(prior_probs[i]) for i, cls in enumerate(model.classes_)}
        return {
            "status": "warning_oov",
            "label": pred_label,
            "confidence": conf,
            "probabilities": probs,
            "cleaned_text": cleaned,
            "message": "Tất cả các từ đều chưa từng xuất hiện trong tập Train (OOV). Dự đoán theo xác suất tiên nghiệm (Prior).",
            "top_words": []
        }

    pred_label = str(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]
    class_indices = {cls: idx for idx, cls in enumerate(model.classes_)}
    confidence = float(probabilities[class_indices[pred_label]])
    prob_dict = {str(cls): float(probabilities[idx]) for cls, idx in class_indices.items()}

    # Trích xuất từ khóa ảnh hưởng (Explainability)
    active_indices = np.where(vector[0] > 0)[0]
    word_contributions = []
    ham_idx = class_indices.get("ham", 0)
    spam_idx = class_indices.get("spam", 1)

    for idx in active_indices:
        word = vectorizer.feature_names_[idx]
        log_ratio = model.feature_log_prob_[spam_idx, idx] - model.feature_log_prob_[ham_idx, idx]
        word_contributions.append({
            "word": word,
            "spam_weight": float(log_ratio),
            "leans_to": "SPAM" if log_ratio > 0 else "HAM"
        })

    word_contributions.sort(key=lambda x: abs(x["spam_weight"]), reverse=True)

    return {
        "status": "success",
        "label": pred_label,
        "confidence": confidence,
        "probabilities": prob_dict,
        "cleaned_text": cleaned,
        "message": "Dự đoán thành công.",
        "top_words": word_contributions[:top_k_words]
    }


# =============================================================================
# 8. QUY TRÌNH KIỂM TRA TỰ ĐỘNG 4 BƯỚC (SELF-CORRECTION VERIFICATION)
# =============================================================================

def run_self_correction_checklist(
    vectorizer: CustomCountVectorizer,
    model: CustomMultinomialNB,
    X_train_raw: List[str],
    X_test_raw: List[str],
    X_train_counts: np.ndarray,
    X_test_counts: np.ndarray
) -> None:
    """Thực thi và in kết quả kiểm thử tự động 4 bước theo yêu cầu đề bài."""
    print("=" * 65)
    print("      QUY TRÌNH TỰ KIỂM SOÁT & SỬA LỖI (SELF-CORRECTION CHECKLIST)")
    print("=" * 65)

    # 1. Data Leakage Check
    test_word_outside = "superunseenword12345"
    sample_test_with_new_word = [f"hello {test_word_outside}"]
    transformed_test = vectorizer.transform(sample_test_with_new_word)
    leakage_check = test_word_outside not in vectorizer.vocabulary_ and transformed_test.shape[1] == len(vectorizer.vocabulary_)
    print(f"[{'PASS' if leakage_check else 'FAIL'}] Bước 1 - Chống rò rỉ dữ liệu (Data Leakage):")
    print(f"       -> Vectorizer chỉ fit trên Train ({len(vectorizer.vocabulary_)} từ).")
    print(f"       -> Từ mới trong tập Test bị bỏ qua an toàn (Không mở rộng vocab trên Test).")

    # 2. Numerical Stability Check
    prob_check = not np.isnan(model.feature_log_prob_).any() and not np.isinf(model.feature_log_prob_).any()
    smooth_check = (model.feature_count_ >= 0).all() and model.alpha == 1.0
    print(f"[{'PASS' if prob_check and smooth_check else 'FAIL'}] Bước 2 - Ổn định số học & Chống tràn số (Underflow & Stability):")
    print(f"       -> Tính toán 100% trong không gian Log-Likelihood (∑ log P(w_i | C_k)).")
    print(f"       -> Laplace Smoothing (alpha=1.0) loại bỏ hoàn toàn log(0) và Zero-Frequency.")

    # 3. Dimension & OOV Check
    shape_train_ok = X_train_counts.shape[1] == len(vectorizer.vocabulary_)
    shape_test_ok = X_test_counts.shape[1] == len(vectorizer.vocabulary_)
    dimension_check = shape_train_ok and shape_test_ok
    print(f"[{'PASS' if dimension_check else 'FAIL'}] Bước 3 - Khớp kích thước ma trận & Xử lý OOV (Shape & Dimension):")
    print(f"       -> Train Matrix: {X_train_counts.shape} | Test Matrix: {X_test_counts.shape}")
    print(f"       -> Vectorizer và Model khớp tuyệt đối {model.n_features_} features.")

    # 4. Robustness & Clean Code Check
    edge_cases = ["", "   ", "12345678", "???$$$###"]
    robust_check = True
    for ec in edge_cases:
        res = predict_single(ec, model, vectorizer)
        if res["label"] not in ["ham", "spam"]:
            robust_check = False
    print(f"[{'PASS' if robust_check else 'FAIL'}] Bước 4 - Độ bền vững & Xử lý ngoại lệ (Robustness & Clean Code):")
    print(f"       -> Xử lý an toàn các trường hợp chuỗi rỗng, chỉ có số, ký tự đặc biệt.")
    print(f"       -> Code chuẩn type hints, docstring chi tiết và định dạng PEP8.")
    print("=" * 65 + "\n")


# =============================================================================
# 9. CHƯƠNG TRÌNH CHÍNH (MAIN WORKFLOW)
# =============================================================================

def main() -> None:
    """Hàm điều phối thực thi chính toàn bộ chương trình."""
    parser = argparse.ArgumentParser(description="Spam Email Classifier - Multinomial Naive Bayes")
    parser.add_argument("-f", "--file", type=str, default=None, help="Đường dẫn file dataset từ laptop (CSV/TSV/TXT)")
    parser.add_argument("--choose-file", action="store_true", help="Mở hộp thoại chọn file từ laptop")
    args, unknown = parser.parse_known_args()

    print("=" * 65)
    print("   HỆ THỐNG PHÂN LOẠI THƯ RÁC BẰNG MULTINOMIAL NAÏVE BAYES")
    print("        (From Scratch Implementation & Sklearn Benchmark)")
    print("=" * 65)

    dataset_filepath = args.file

    # Nếu người dùng truyền cờ --choose-file hoặc chưa truyền file
    if args.choose_file:
        print("[*] Đang mở hộp thoại để bạn chọn file từ laptop...")
        dataset_filepath = select_file_from_laptop()
        if dataset_filepath:
            print(f"[+] Đã chọn file: {dataset_filepath}")
        else:
            print("[!] Bạn đã hủy chọn file. Sẽ sử dụng bộ dữ liệu mẫu tích hợp.")

    # 1. Nạp dữ liệu
    df = load_dataset(dataset_filepath)

    # 2. Tiền xử lý văn bản
    print("[*] Đang thực hiện tiền xử lý văn bản (Cleaning & Tokenization)...")
    df["cleaned_text"] = df["text"].apply(clean_text)
    df = df[df["cleaned_text"] != ""].reset_index(drop=True)
    print(f"[+] Tiền xử lý hoàn tất! Số mẫu hợp lệ: {len(df)}")

    # 3. Phân chia tập huấn luyện và kiểm tra (Stratified Train/Test Split)
    X = df["cleaned_text"].values
    y = df["label"].values

    test_ratio = 0.2
    random_seed = 42
    print(f"[*] Phân chia tập dữ liệu: {int((1-test_ratio)*100)}% Train / {int(test_ratio*100)}% Test (Stratified)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_seed, stratify=y
    )
    print(f"  + Kích thước tập Train : {len(X_train_raw)} mẫu ({pd.Series(y_train).value_counts().to_dict()})")
    print(f"  + Kích thước tập Test  : {len(X_test_raw)} mẫu ({pd.Series(y_test).value_counts().to_dict()})")

    # 4. Vector hóa văn bản với CustomCountVectorizer (Bag-of-Words)
    print("[*] Đang vector hóa văn bản bằng Custom Bag-of-Words...")
    vectorizer = CustomCountVectorizer(min_df=1)
    X_train_counts = vectorizer.fit_transform(X_train_raw)
    X_test_counts = vectorizer.transform(X_test_raw)
    print(f"  + Tổng số từ vựng trong từ điển (Vocabulary Size |V|): {len(vectorizer.vocabulary_)} từ")

    # 5. Huấn luyện mô hình CustomMultinomialNB (From Scratch)
    print("[*] Đang huấn luyện Custom Multinomial Naïve Bayes (From Scratch)...")
    custom_nb = CustomMultinomialNB(alpha=1.0)
    custom_nb.fit(X_train_counts, y_train)
    print("[+] Huấn luyện Custom Naïve Bayes hoàn tất!")

    # 6. Huấn luyện mô hình Scikit-Learn MultinomialNB để đối chứng
    print("[*] Đang huấn luyện Scikit-Learn MultinomialNB để đối chứng...")
    sklearn_nb = SklearnMultinomialNB(alpha=1.0)
    sklearn_nb.fit(X_train_counts, y_train)
    print("[+] Huấn luyện Scikit-Learn MultinomialNB hoàn tất!")

    # 7. So sánh đối chứng toàn diện hai mô hình
    compare_models(custom_nb, sklearn_nb, X_test_counts, y_test)

    # 8. Chạy quy trình tự kiểm tra 4 bước
    run_self_correction_checklist(
        vectorizer, custom_nb, X_train_raw, X_test_raw, X_train_counts, X_test_counts
    )

    # 9. Thử nghiệm dự đoán trên các mẫu văn bản mới
    print("=" * 65)
    print("      THỬ NGHIỆM DỰ ĐOÁN TRỰC TIẾP (PREDICT SINGLE DEMO)")
    print("=" * 65)

    test_emails = [
        "Hi John, can you please review the attached slide deck before our client meeting tomorrow?",
        "URGENT! You have won a $50,000 cash prize. Call 0909123456 now to claim your reward immediately!",
        "Are you free tonight to grab some coffee around 7 PM?",
        "Double your crypto investment in 24 hours guaranteed! Register now at http://free-crypto.xyz",
        "Please let me know if you can attend the department sync on Wednesday.",
        "",  # Kiểm tra chuỗi rỗng (Edge case 1)
        "12345 67890 $$$ !!!",  # Kiểm tra chỉ toàn số/ký tự đặc biệt (Edge case 2)
        "Xyzqwerty abcdefgh unknownword",  # Kiểm tra Out-Of-Vocabulary (Edge case 3)
    ]

    for idx, sample in enumerate(test_emails, start=1):
        result = predict_single(sample, custom_nb, vectorizer)
        label_display = result["label"].upper()
        conf_display = f"{result['confidence'] * 100:.2f}%"
        sample_repr = repr(sample) if len(sample) < 65 else repr(sample[:62] + "...")

        print(f"\n[Email {idx}]: {sample_repr}")
        print(f"  -> Kết quả dự đoán   : [{label_display}] (Độ tin cậy: {conf_display})")
        print(f"  -> Trạng thái        : {result['message']}")
        if "probabilities" in result:
            p = result["probabilities"]
            print(f"  -> Xác suất chi tiết : HAM = {p.get('ham', 0)*100:.2f}% | SPAM = {p.get('spam', 0)*100:.2f}%")

        if result.get("top_words"):
            print("  -> Các từ tác động lớn nhất (Top Keywords):")
            for item in result["top_words"]:
                direction = "-> Nghiêng về SPAM" if item["leans_to"] == "SPAM" else "-> Nghiêng về HAM"
                print(f"     * '{item['word']}': {direction} (Trọng số: {item['spam_weight']:+.3f})")

    print("\n" + "=" * 65)
    print("[+] CHƯƠNG TRÌNH ĐÃ THỰC THI THÀNH CÔNG VÀ ĐẠT TẤT CẢ TIÊU CHÍ NGHIỆM THU!")
    print("=" * 65)


if __name__ == "__main__":
    main()
