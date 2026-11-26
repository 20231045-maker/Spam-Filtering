"""
=============================================================================
WEB APPLICATION SERVER - SPAM EMAIL CLASSIFIER (NAÏVE BAYES)
=============================================================================
Hệ thống Web Server nhẹ (Zero-dependency Web Backend) dựa trên http.server chuẩn của Python.
Cung cấp API RESTful cho Frontend Dashboard:
- GET  /                  : Giao diện Web SPA tương tác
- GET  /api/stats         : Thống kê khám phá dữ liệu (EDA)
- GET  /api/metrics       : Bảng đánh giá đối chứng Custom vs Sklearn
- POST /api/predict       : Dự đoán văn bản & trích xuất từ khóa giải thích
- POST /api/retrain       : Huấn luyện lại mô hình với tham số tùy chỉnh
- POST /api/upload_csv    : Tải lên tập dữ liệu CSV/TSV/TXT từ trình duyệt
- POST /api/browse_laptop : Mở hộp thoại Windows để chọn file trực tiếp từ Laptop
=============================================================================
"""

import json
import os
import sys
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
from io import BytesIO, StringIO
from typing import Any, Dict, Optional
import urllib.parse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB as SklearnMultinomialNB

# Import các module từ spam_classifier.py
from spam_classifier import (
    CustomCountVectorizer,
    CustomMultinomialNB,
    clean_text,
    evaluate_predictions,
    get_builtin_mock_dataset,
    load_dataset,
    predict_single,
    select_file_from_laptop,
)


class ModelManager:
    """Quản lý trạng thái dữ liệu và các mô hình học máy trong bộ nhớ."""

    def __init__(self) -> None:
        self.df: pd.DataFrame = get_builtin_mock_dataset()
        self.alpha: float = 1.0
        self.test_size: float = 0.2
        self.random_state: int = 42
        self.current_filename: str = "Tập dữ liệu mẫu tích hợp (60 mẫu)"

        self.vectorizer: Optional[CustomCountVectorizer] = None
        self.custom_model: Optional[CustomMultinomialNB] = None
        self.sklearn_model: Optional[SklearnMultinomialNB] = None

        self.X_train_raw: list = []
        self.X_test_raw: list = []
        self.y_train: np.ndarray = np.array([])
        self.y_test: np.ndarray = np.array([])
        self.X_train_counts: np.ndarray = np.array([])
        self.X_test_counts: np.ndarray = np.array([])

        self.metrics_custom: Dict[str, Any] = {}
        self.metrics_sklearn: Dict[str, Any] = {}
        self.agreement_rate: float = 100.0

        # Huấn luyện lần đầu
        self.train_pipeline(self.df, self.alpha, self.test_size)

    def train_pipeline(self, df: pd.DataFrame, alpha: float = 1.0, test_size: float = 0.2, filename: Optional[str] = None) -> None:
        """Thực hiện toàn bộ quy trình tiền xử lý, phân chia và huấn luyện."""
        self.df = df.copy()
        self.alpha = float(alpha)
        self.test_size = float(test_size)
        if filename:
            self.current_filename = filename

        # 1. Tiền xử lý
        self.df["cleaned_text"] = self.df["text"].apply(clean_text)
        valid_df = self.df[self.df["cleaned_text"] != ""].reset_index(drop=True)

        if len(valid_df) < 10:
            raise ValueError("Dữ liệu quá nhỏ sau khi làm sạch (< 10 mẫu).")

        X = valid_df["cleaned_text"].values
        y = valid_df["label"].values

        # 2. Stratified Split
        self.X_train_raw, self.X_test_raw, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        # 3. Vectorization (Chỉ fit trên Train)
        self.vectorizer = CustomCountVectorizer(min_df=1)
        self.X_train_counts = self.vectorizer.fit_transform(self.X_train_raw)
        self.X_test_counts = self.vectorizer.transform(self.X_test_raw)

        # 4. Huấn luyện Custom Naive Bayes
        self.custom_model = CustomMultinomialNB(alpha=self.alpha)
        self.custom_model.fit(self.X_train_counts, self.y_train)

        # 5. Huấn luyện Sklearn Naive Bayes
        self.sklearn_model = SklearnMultinomialNB(alpha=self.alpha)
        self.sklearn_model.fit(self.X_train_counts, self.y_train)

        # 6. Đánh giá
        y_pred_custom = self.custom_model.predict(self.X_test_counts)
        y_pred_sklearn = self.sklearn_model.predict(self.X_test_counts)

        self.metrics_custom = evaluate_predictions(self.y_test, y_pred_custom, model_name="Custom")
        self.metrics_sklearn = evaluate_predictions(self.y_test, y_pred_sklearn, model_name="Sklearn")
        self.agreement_rate = float(np.mean(y_pred_custom == y_pred_sklearn)) * 100.0

        # Tính Confusion Matrix
        from sklearn.metrics import confusion_matrix
        cm_custom = confusion_matrix(self.y_test, y_pred_custom, labels=["ham", "spam"]).tolist()
        cm_sklearn = confusion_matrix(self.y_test, y_pred_sklearn, labels=["ham", "spam"]).tolist()

        self.metrics_custom["confusion_matrix"] = cm_custom
        self.metrics_sklearn["confusion_matrix"] = cm_sklearn

    def get_eda_stats(self) -> Dict[str, Any]:
        """Trả về dữ liệu thống kê khám phá (EDA)."""
        counts = self.df["label"].value_counts().to_dict()
        total = len(self.df)

        char_lens = self.df["text"].apply(len)
        word_counts = self.df["text"].apply(lambda x: len(x.split()))

        ham_mask = self.df["label"] == "ham"
        spam_mask = self.df["label"] == "spam"

        # Mẫu xem trước (tối đa 20 dòng)
        samples_preview = self.df[["label", "text"]].head(20).to_dict(orient="records")

        return {
            "current_filename": self.current_filename,
            "total_samples": total,
            "ham_count": int(counts.get("ham", 0)),
            "spam_count": int(counts.get("spam", 0)),
            "ham_pct": round(float(counts.get("ham", 0) / total * 100), 1) if total else 0,
            "spam_pct": round(float(counts.get("spam", 0) / total * 100), 1) if total else 0,
            "vocab_size": len(self.vectorizer.vocabulary_) if self.vectorizer else 0,
            "train_size": len(self.X_train_raw),
            "test_size": len(self.X_test_raw),
            "avg_char_ham": round(float(char_lens[ham_mask].mean()), 1) if any(ham_mask) else 0,
            "avg_char_spam": round(float(char_lens[spam_mask].mean()), 1) if any(spam_mask) else 0,
            "avg_word_ham": round(float(word_counts[ham_mask].mean()), 1) if any(ham_mask) else 0,
            "avg_word_spam": round(float(word_counts[spam_mask].mean()), 1) if any(spam_mask) else 0,
            "samples_preview": samples_preview,
            "alpha": self.alpha,
            "test_split_ratio": self.test_size,
        }

    def predict_text(self, text: str) -> Dict[str, Any]:
        """Thực hiện suy luận dự đoán với cả hai mô hình."""
        if not self.custom_model or not self.vectorizer:
            raise RuntimeError("Mô hình chưa được khởi tạo!")

        # Dự đoán qua Custom
        custom_res = predict_single(text, self.custom_model, self.vectorizer, top_k_words=10)

        # Dự đoán qua Sklearn
        cleaned = clean_text(text)
        if cleaned:
            vec = self.vectorizer.transform([cleaned])
            sk_pred = str(self.sklearn_model.predict(vec)[0])
            sk_probs = self.sklearn_model.predict_proba(vec)[0]
            class_map = {cls: idx for idx, cls in enumerate(self.sklearn_model.classes_)}
            sk_conf = float(sk_probs[class_map[sk_pred]])
            sk_prob_dict = {str(c): float(sk_probs[i]) for c, i in class_map.items()}
        else:
            sk_pred = "ham"
            sk_conf = 1.0
            sk_prob_dict = {"ham": 1.0, "spam": 0.0}

        return {
            "custom": custom_res,
            "sklearn": {
                "label": sk_pred,
                "confidence": sk_conf,
                "probabilities": sk_prob_dict,
            },
            "raw_text": text,
            "cleaned_text": cleaned,
        }


# Khởi tạo singleton ModelManager
MANAGER = ModelManager()


class SpamClassifierHTTPRequestHandler(SimpleHTTPRequestHandler):
    """Bộ xử lý HTTP Request phục vụ API REST và Frontend UI."""

    def __init__(self, *args, **kwargs) -> None:
        web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
        super().__init__(*args, directory=web_dir, **kwargs)

    def _send_json(self, data: Any, status_code: int = 200) -> None:
        """Gửi phản hồi JSON về client."""
        response_bytes = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(response_bytes)

    def do_OPTIONS(self) -> None:
        """Xử lý CORS preflight request."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        """Xử lý GET requests."""
        parsed_url = urllib.parse.urlparse(self.path)

        if parsed_url.path == "/api/stats":
            stats = MANAGER.get_eda_stats()
            self._send_json({"status": "success", "data": stats})
        elif parsed_url.path == "/api/metrics":
            data = {
                "custom": MANAGER.metrics_custom,
                "sklearn": MANAGER.metrics_sklearn,
                "agreement_rate": MANAGER.agreement_rate,
                "alpha": MANAGER.alpha,
                "test_size": MANAGER.test_size,
                "vocab_size": len(MANAGER.vectorizer.vocabulary_) if MANAGER.vectorizer else 0,
            }
            self._send_json({"status": "success", "data": data})
        else:
            # Phục vụ file tĩnh từ thư mục web/
            super().do_GET()

    def do_POST(self) -> None:
        """Xử lý POST requests (Predict, Retrain, Upload, Browse)."""
        parsed_url = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else ""

        if parsed_url.path == "/api/predict":
            try:
                payload = json.loads(body) if body else {}
                text = payload.get("text", "")
                result = MANAGER.predict_text(text)
                self._send_json({"status": "success", "data": result})
            except Exception as e:
                self._send_json({"status": "error", "message": str(e)}, status_code=400)

        elif parsed_url.path == "/api/retrain":
            try:
                payload = json.loads(body) if body else {}
                alpha = float(payload.get("alpha", 1.0))
                test_size = float(payload.get("test_size", 0.2))
                MANAGER.train_pipeline(MANAGER.df, alpha=alpha, test_size=test_size)
                self._send_json({
                    "status": "success",
                    "message": f"Huấn luyện lại thành công với alpha={alpha}, test_size={test_size}!",
                    "stats": MANAGER.get_eda_stats(),
                    "metrics": {
                        "custom": MANAGER.metrics_custom,
                        "sklearn": MANAGER.metrics_sklearn,
                        "agreement_rate": MANAGER.agreement_rate,
                    }
                })
            except Exception as e:
                self._send_json({"status": "error", "message": str(e)}, status_code=400)

        elif parsed_url.path == "/api/browse_laptop":
            # Mở hộp thoại chọn file từ Laptop
            try:
                file_path = select_file_from_laptop()
                if not file_path:
                    self._send_json({"status": "cancel", "message": "Bạn đã hủy chọn file."})
                    return

                filename = os.path.basename(file_path)
                df_new = load_dataset(file_path)
                MANAGER.train_pipeline(df_new, alpha=MANAGER.alpha, test_size=MANAGER.test_size, filename=filename)

                self._send_json({
                    "status": "success",
                    "message": f"Đã nạp thành công file '{filename}' ({len(df_new)} mẫu) từ laptop!",
                    "stats": MANAGER.get_eda_stats(),
                })
            except Exception as e:
                self._send_json({"status": "error", "message": f"Lỗi đọc file từ laptop: {str(e)}"}, status_code=400)

        elif parsed_url.path == "/api/upload_csv":
            try:
                payload = json.loads(body) if body else {}
                csv_content = payload.get("csv_content", "")
                filename = payload.get("filename", "custom_uploaded_file.csv")

                if not csv_content.strip():
                    raise ValueError("Nội dung file rỗng.")

                # Thử đọc dạng CSV có header, nếu lỗi thử TSV
                try:
                    df_new = pd.read_csv(StringIO(csv_content))
                    if df_new.shape[1] == 1:
                        df_new = pd.read_csv(StringIO(csv_content), sep="\t", header=None, names=["label", "text"])
                except Exception:
                    df_new = pd.read_csv(StringIO(csv_content), sep="\t", header=None, names=["label", "text"])

                rename_map = {
                    "v1": "label", "v2": "text",
                    "Category": "label", "Message": "text",
                    "Class": "label", "Text": "text",
                    "type": "label", "content": "text",
                    0: "label", 1: "text"
                }
                df_new = df_new.rename(columns=rename_map)

                if "label" not in df_new.columns or "text" not in df_new.columns:
                    if df_new.shape[1] >= 2:
                        df_new.columns = ["label", "text"] + list(df_new.columns[2:])
                    else:
                        raise ValueError(f"File phải có cột nhãn và văn bản. Cột tìm thấy: {list(df_new.columns)}")

                df_new = df_new[["label", "text"]].dropna().reset_index(drop=True)
                MANAGER.train_pipeline(df_new, alpha=MANAGER.alpha, test_size=MANAGER.test_size, filename=filename)
                self._send_json({
                    "status": "success",
                    "message": f"Đã nạp {len(df_new)} mẫu từ '{filename}' và huấn luyện lại thành công!",
                    "stats": MANAGER.get_eda_stats(),
                })
            except Exception as e:
                self._send_json({"status": "error", "message": f"Lỗi nạp file: {str(e)}"}, status_code=400)

        elif parsed_url.path == "/api/reset_default":
            try:
                MANAGER.train_pipeline(get_builtin_mock_dataset(), alpha=1.0, test_size=0.2, filename="Tập dữ liệu mẫu tích hợp (60 mẫu)")
                self._send_json({
                    "status": "success",
                    "message": "Đã khôi phục dữ liệu mẫu mặc định (60 mẫu)!",
                    "stats": MANAGER.get_eda_stats(),
                })
            except Exception as e:
                self._send_json({"status": "error", "message": str(e)}, status_code=400)

        else:
            self._send_json({"status": "error", "message": "Endpoint không tồn tại."}, status_code=404)


def start_server(port: int = 5000, open_browser: bool = True) -> None:
    """Khởi chạy máy chủ HTTP."""
    server_address = ("127.0.0.1", port)
    try:
        httpd = HTTPServer(server_address, SpamClassifierHTTPRequestHandler)
    except OSError:
        port = 5050
        server_address = ("127.0.0.1", port)
        httpd = HTTPServer(server_address, SpamClassifierHTTPRequestHandler)

    url = f"http://127.0.0.1:{port}"
    print("=" * 65)
    print(f"[*] SPAM CLASSIFIER WEB APPLICATION ĐANG CHẠY TẠI:")
    print(f"    👉  {url}")
    print(f"[*] Nhấn Ctrl + C trong cửa sổ này để dừng máy chủ.")
    print("=" * 65)

    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Đang tắt máy chủ...")
        httpd.server_close()
        print("[+] Máy chủ đã dừng.")


if __name__ == "__main__":
    start_server(port=5000, open_browser=True)
