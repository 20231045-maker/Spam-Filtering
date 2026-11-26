"""
=============================================================================
DESKTOP GUI APPLICATION - SPAM EMAIL CLASSIFIER (TKINTER)
=============================================================================
Ứng dụng Desktop có giao diện đồ họa (GUI) sử dụng thư viện Tkinter chuẩn của Python.
Tính năng:
- Mở hộp thoại chọn file Dataset trực tiếp từ Laptop (.csv, .tsv, .txt)
- Tab 1: Phân loại Email/SMS trực tiếp, hiển thị xác suất & từ khóa ảnh hưởng
- Tab 2: Bảng so sánh đối chứng Custom vs Sklearn & Ma trận nhầm lẫn
- Tab 3: Khám phá tập dữ liệu & Nạp file CSV bên ngoài
=============================================================================
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB as SklearnMultinomialNB

from spam_classifier import (
    CustomCountVectorizer,
    CustomMultinomialNB,
    clean_text,
    evaluate_predictions,
    get_builtin_mock_dataset,
    load_dataset,
    predict_single,
)


class SpamClassifierGUI:
    """Giao diện đồ họa Desktop cho ứng dụng Phân loại Thư rác."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AI Spam Email Classifier - Multinomial Naïve Bayes")
        self.root.geometry("1000x700")
        self.root.minsize(850, 600)

        # Cấu hình Theme & Màu sắc
        self.style = ttk.Style()
        try:
            self.style.theme_use("clam")
        except Exception:
            pass

        # Quản lý Dữ liệu & Mô hình
        self.df = get_builtin_mock_dataset()
        self.current_filename = "Tập dữ liệu mẫu tích hợp (60 mẫu)"
        self.alpha = 1.0
        self.test_size = 0.2
        self.random_state = 42

        self.vectorizer: Optional[CustomCountVectorizer] = None
        self.custom_model: Optional[CustomMultinomialNB] = None
        self.sklearn_model: Optional[SklearnMultinomialNB] = None

        self.metrics_custom = {}
        self.metrics_sklearn = {}

        # Huấn luyện mô hình lần đầu
        self.train_pipeline()

        # Xây dựng giao diện
        self._create_header()
        self._create_tabs()
        self._create_footer()

    def train_pipeline(self) -> None:
        """Thực hiện quy trình huấn luyện và đánh giá."""
        self.df["cleaned_text"] = self.df["text"].apply(clean_text)
        valid_df = self.df[self.df["cleaned_text"] != ""].reset_index(drop=True)

        X = valid_df["cleaned_text"].values
        y = valid_df["label"].values

        X_train_raw, X_test_raw, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        self.vectorizer = CustomCountVectorizer(min_df=1)
        self.X_train_counts = self.vectorizer.fit_transform(X_train_raw)
        self.X_test_counts = self.vectorizer.transform(X_test_raw)

        self.custom_model = CustomMultinomialNB(alpha=self.alpha)
        self.custom_model.fit(self.X_train_counts, self.y_train)

        self.sklearn_model = SklearnMultinomialNB(alpha=self.alpha)
        self.sklearn_model.fit(self.X_train_counts, self.y_train)

        y_pred_custom = self.custom_model.predict(self.X_test_counts)
        y_pred_sklearn = self.sklearn_model.predict(self.X_test_counts)

        self.metrics_custom = evaluate_predictions(self.y_test, y_pred_custom, model_name="Custom")
        self.metrics_sklearn = evaluate_predictions(self.y_test, y_pred_sklearn, model_name="Sklearn")
        self.cm_custom = confusion_matrix(self.y_test, y_pred_custom, labels=["ham", "spam"])

    def _create_header(self) -> None:
        header_frame = tk.Frame(self.root, bg="#1e1e2e", height=60)
        header_frame.pack(fill=tk.X, side=tk.TOP)

        title_label = tk.Label(
            header_frame,
            text="🛡️ AI SPAM EMAIL CLASSIFIER - MULTINOMIAL NAÏVE BAYES",
            font=("Helvetica", 13, "bold"),
            bg="#1e1e2e",
            fg="#cdd6f4",
            pady=12,
        )
        title_label.pack(side=tk.LEFT, padx=15)

        btn_browse_top = tk.Button(
            header_frame,
            text="📂 Chọn File Từ Laptop",
            font=("Helvetica", 9, "bold"),
            bg="#a6e3a1",
            fg="#11111b",
            padx=10,
            pady=4,
            command=self._load_file_from_laptop,
        )
        btn_browse_top.pack(side=tk.RIGHT, padx=15)

    def _create_footer(self) -> None:
        footer_frame = tk.Frame(self.root, bg="#181825", height=25)
        footer_frame.pack(fill=tk.X, side=tk.BOTTOM)

        status_text = f"File: {self.current_filename} | Tổng mẫu: {len(self.df)} | Từ vựng: {len(self.vectorizer.vocabulary_)} từ | Laplace alpha={self.alpha}"
        self.footer_label = tk.Label(
            footer_frame,
            text=status_text,
            font=("Helvetica", 8),
            bg="#181825",
            fg="#a6adc8",
            pady=3,
        )
        self.footer_label.pack(side=tk.LEFT, padx=10)

    def _create_tabs(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Tab 1: Dự đoán trực tiếp
        self.tab_predict = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_predict, text=" 📧 Phân Loại Trực Tiếp ")
        self._build_tab_predict()

        # Tab 2: So sánh mô hình & Đánh giá
        self.tab_benchmark = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_benchmark, text=" 📊 Đánh Giá Đối Chứng ")
        self._build_tab_benchmark()

        # Tab 3: Dữ liệu & Huấn luyện lại
        self.tab_dataset = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_dataset, text=" 📁 Dữ Liệu & Tham Số ")
        self._build_tab_dataset()

    def _build_tab_predict(self) -> None:
        main_frame = tk.Frame(self.tab_predict, bg="#1e1e2e", padx=12, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Cột trái: Nhập liệu
        left_frame = tk.LabelFrame(main_frame, text="Nhập nội dung Email / Tin nhắn", bg="#181825", fg="#cdd6f4", font=("Helvetica", 10, "bold"), padx=10, pady=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        self.text_input = tk.Text(left_frame, wrap=tk.WORD, height=10, bg="#11111b", fg="#cdd6f4", insertbackground="white", font=("Consolas", 10))
        self.text_input.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        # Nút nạp mẫu thử
        preset_frame = tk.Frame(left_frame, bg="#181825")
        preset_frame.pack(fill=tk.X, pady=(0, 8))

        tk.Label(preset_frame, text="Mẫu thử:", bg="#181825", fg="#a6adc8", font=("Helvetica", 9)).pack(side=tk.LEFT, padx=(0, 5))
        btn_spam1 = tk.Button(preset_frame, text="Trúng $50,000", bg="#f38ba8", fg="#11111b", font=("Helvetica", 8, "bold"), command=lambda: self._set_text("WINNER! You won $50,000 cash prize! Call 1-800-555-0199 to claim prize now!"))
        btn_spam1.pack(side=tk.LEFT, padx=2)

        btn_spam2 = tk.Button(preset_frame, text="Khóa ngân hàng", bg="#f38ba8", fg="#11111b", font=("Helvetica", 8, "bold"), command=lambda: self._set_text("URGENT: Your bank account has been locked. Verify details at http://secure-bank.org now."))
        btn_spam2.pack(side=tk.LEFT, padx=2)

        btn_ham1 = tk.Button(preset_frame, text="Họp công ty", bg="#a6e3a1", fg="#11111b", font=("Helvetica", 8, "bold"), command=lambda: self._set_text("Hi team, please find attached the meeting slides and project report for tomorrow."))
        btn_ham1.pack(side=tk.LEFT, padx=2)

        btn_ham2 = tk.Button(preset_frame, text="Hẹn cafe", bg="#a6e3a1", fg="#11111b", font=("Helvetica", 8, "bold"), command=lambda: self._set_text("Hey, are you free tonight to grab some coffee around 7 PM?"))
        btn_ham2.pack(side=tk.LEFT, padx=2)

        btn_load_txt = tk.Button(preset_frame, text="📂 Chọn file .txt", bg="#fab387", fg="#11111b", font=("Helvetica", 8, "bold"), command=self._load_single_email_from_file)
        btn_load_txt.pack(side=tk.LEFT, padx=(6, 2))

        # Nút hành động
        action_btn_frame = tk.Frame(left_frame, bg="#181825")
        action_btn_frame.pack(fill=tk.X)

        btn_predict = tk.Button(action_btn_frame, text="⚡ PHÂN LOẠI NGAY", bg="#89b4fa", fg="#11111b", font=("Helvetica", 11, "bold"), pady=6, command=self._on_predict_click)
        btn_predict.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        btn_clear = tk.Button(action_btn_frame, text="Xóa", bg="#45475a", fg="#cdd6f4", font=("Helvetica", 10), pady=6, command=lambda: self.text_input.delete("1.0", tk.END))
        btn_clear.pack(side=tk.RIGHT, padx=(4, 0))

        # Cột phải: Kết quả & Giải thích
        right_frame = tk.LabelFrame(main_frame, text="Kết quả Phân loại & Giải thích", bg="#181825", fg="#cdd6f4", font=("Helvetica", 10, "bold"), padx=10, pady=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(6, 0))

        # Result Banner
        self.res_badge = tk.Label(right_frame, text="CHƯA PHÂN LOẠI", font=("Helvetica", 16, "bold"), bg="#313244", fg="#a6adc8", pady=10)
        self.res_badge.pack(fill=tk.X, pady=(0, 6))

        self.res_conf_label = tk.Label(right_frame, text="Độ tin cậy: --%", font=("Helvetica", 10), bg="#181825", fg="#cdd6f4")
        self.res_conf_label.pack(fill=tk.X, pady=(0, 4))

        self.res_probs_label = tk.Label(right_frame, text="Ham: --% | Spam: --%", font=("Helvetica", 9), bg="#181825", fg="#6c7086")
        self.res_probs_label.pack(fill=tk.X, pady=(0, 8))

        # Top Contributing Keywords Box
        tk.Label(right_frame, text="Top từ khóa tác động mạnh nhất (Log-Odds):", font=("Helvetica", 9, "bold"), bg="#181825", fg="#89b4fa", anchor="w").pack(fill=tk.X)
        self.keywords_text = tk.Text(right_frame, height=8, bg="#11111b", fg="#cdd6f4", font=("Consolas", 9), state=tk.DISABLED)
        self.keywords_text.pack(fill=tk.BOTH, expand=True, pady=(2, 0))

    def _set_text(self, text: str) -> None:
        self.text_input.delete("1.0", tk.END)
        self.text_input.insert(tk.END, text)
        self._on_predict_click()

    def _load_single_email_from_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn file email (.txt) từ máy tính để phân loại",
            filetypes=[
                ("File văn bản (*.txt;*.eml)", "*.txt;*.eml"),
                ("Tất cả các file (*.*)", "*.*"),
            ],
        )
        if not file_path:
            return
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            self.text_input.delete("1.0", tk.END)
            self.text_input.insert(tk.END, content)
            self._on_predict_click()
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể đọc file: {str(e)}")

    def _on_predict_click(self) -> None:
        raw_text = self.text_input.get("1.0", tk.END).strip()
        result = predict_single(raw_text, self.custom_model, self.vectorizer)

        is_spam = result["label"].lower() == "spam"
        conf_pct = result["confidence"] * 100

        if is_spam:
            self.res_badge.config(text="🚨 SPAM (THƯ RÁC)", bg="#f38ba8", fg="#11111b")
        else:
            self.res_badge.config(text="✅ HAM (HỢP LỆ)", bg="#a6e3a1", fg="#11111b")

        self.res_conf_label.config(text=f"Độ tin cậy: {conf_pct:.2f}% ({result['message']})")

        p = result.get("probabilities", {})
        self.res_probs_label.config(text=f"HAM: {p.get('ham', 0)*100:.2f}% | SPAM: {p.get('spam', 0)*100:.2f}%")

        # Cập nhật từ khóa giải thích
        self.keywords_text.config(state=tk.NORMAL)
        self.keywords_text.delete("1.0", tk.END)
        if result.get("top_words"):
            self.keywords_text.insert(tk.END, f"{'TỪ VỰNG':<15} | {'XU HƯỚNG':<12} | {'TRỌNG SỐ':<10}\n")
            self.keywords_text.insert(tk.END, "-" * 42 + "\n")
            for item in result["top_words"]:
                lean = "-> SPAM" if item["leans_to"] == "SPAM" else "-> HAM"
                self.keywords_text.insert(tk.END, f"{item['word']:<15} | {lean:<12} | {item['spam_weight']:+.3f}\n")
        else:
            self.keywords_text.insert(tk.END, "Không có từ khóa nổi bật trong từ điển.")
        self.keywords_text.config(state=tk.DISABLED)

    def _build_tab_benchmark(self) -> None:
        frame = tk.Frame(self.tab_benchmark, bg="#1e1e2e", padx=15, pady=15)
        frame.pack(fill=tk.BOTH, expand=True)

        header = tk.Label(frame, text="BẢNG SO SÁNH ĐỐI CHỨNG: CUSTOM NAÏVE BAYES VS SCIKIT-LEARN", font=("Helvetica", 11, "bold"), bg="#1e1e2e", fg="#89b4fa")
        header.pack(pady=(0, 10))

        columns = ("metric", "custom", "sklearn")
        self.tree_bench = ttk.Treeview(frame, columns=columns, show="headings", height=5)
        self.tree_bench.heading("metric", text="Chỉ Số Đánh Giá (Metric)")
        self.tree_bench.heading("custom", text="Custom Naïve Bayes (Tự Viết)")
        self.tree_bench.heading("sklearn", text="Scikit-Learn (Thư Viện)")

        self.tree_bench.column("metric", width=250, anchor="w")
        self.tree_bench.column("custom", width=180, anchor="center")
        self.tree_bench.column("sklearn", width=180, anchor="center")
        self.tree_bench.pack(fill=tk.X, pady=(0, 15))
        self._update_benchmark_table()

        # Confusion Matrix Display
        cm_frame = tk.LabelFrame(frame, text="Ma Trận Nhầm Lẫn (Confusion Matrix)", bg="#181825", fg="#cdd6f4", font=("Helvetica", 10, "bold"), padx=15, pady=10)
        cm_frame.pack(fill=tk.BOTH, expand=True)

        self.cm_label = tk.Label(cm_frame, text="", font=("Consolas", 10), bg="#11111b", fg="#a6e3a1", justify=tk.LEFT, padx=12, pady=12)
        self.cm_label.pack(fill=tk.BOTH, expand=True)
        self._update_confusion_matrix_label()

    def _update_benchmark_table(self) -> None:
        for item in self.tree_bench.get_children():
            self.tree_bench.delete(item)

        self.tree_bench.insert("", tk.END, values=("Accuracy (Độ chính xác toàn cục)", f"{self.metrics_custom['accuracy']*100:.2f}%", f"{self.metrics_sklearn['accuracy']*100:.2f}%"))
        self.tree_bench.insert("", tk.END, values=("Precision (Độ chuẩn xác - Spam)", f"{self.metrics_custom['precision']*100:.2f}%", f"{self.metrics_sklearn['precision']*100:.2f}%"))
        self.tree_bench.insert("", tk.END, values=("Recall (Độ nhạy / Bao phủ - Spam)", f"{self.metrics_custom['recall']*100:.2f}%", f"{self.metrics_sklearn['recall']*100:.2f}%"))
        self.tree_bench.insert("", tk.END, values=("F1-Score (Điểm F1 điều hòa - Spam)", f"{self.metrics_custom['f1_score']*100:.2f}%", f"{self.metrics_sklearn['f1_score']*100:.2f}%"))

    def _update_confusion_matrix_label(self) -> None:
        cm = self.cm_custom
        cm_text = (
            f"                     Dự đoán HAM         Dự đoán SPAM\n"
            f"  Thực tế HAM   :        {cm[0][0]:<10}          {cm[0][1]:<10}    (TN, FP)\n"
            f"  Thực tế SPAM  :        {cm[1][0]:<10}          {cm[1][1]:<10}    (FN, TP)\n\n"
            f"  [*] TN = {cm[0][0]} (Ham đúng) | FP = {cm[0][1]} (Ham bị nhầm) | FN = {cm[1][0]} (Spam bị lọt) | TP = {cm[1][1]} (Spam bắt chuẩn)"
        )
        self.cm_label.config(text=cm_text)

    def _build_tab_dataset(self) -> None:
        frame = tk.Frame(self.tab_dataset, bg="#1e1e2e", padx=15, pady=15)
        frame.pack(fill=tk.BOTH, expand=True)

        ctrl_frame = tk.Frame(frame, bg="#181825", padx=10, pady=10)
        ctrl_frame.pack(fill=tk.X, pady=(0, 10))

        btn_load_csv = tk.Button(ctrl_frame, text="📂 Chọn File Từ Laptop...", bg="#89b4fa", fg="#11111b", font=("Helvetica", 9, "bold"), command=self._load_file_from_laptop)
        btn_load_csv.pack(side=tk.LEFT, padx=5)

        btn_reset = tk.Button(ctrl_frame, text="🔄 Khôi Phục Mặc Định", bg="#45475a", fg="#cdd6f4", font=("Helvetica", 9), command=self._reset_mock_data)
        btn_reset.pack(side=tk.LEFT, padx=5)

        self.ds_info_label = tk.Label(ctrl_frame, text=f"Tổng số mẫu: {len(self.df)} | Ham: {(self.df['label']=='ham').sum()} | Spam: {(self.df['label']=='spam').sum()}", bg="#181825", fg="#a6adc8", font=("Helvetica", 9))
        self.ds_info_label.pack(side=tk.RIGHT, padx=5)

        table_frame = tk.Frame(frame, bg="#181825")
        table_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("idx", "label", "text")
        self.tree_ds = ttk.Treeview(table_frame, columns=cols, show="headings")
        self.tree_ds.heading("idx", text="#")
        self.tree_ds.heading("label", text="Nhãn (Label)")
        self.tree_ds.heading("text", text="Nội dung Email / SMS")

        self.tree_ds.column("idx", width=40, anchor="center")
        self.tree_ds.column("label", width=80, anchor="center")
        self.tree_ds.column("text", width=650, anchor="w")

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree_ds.yview)
        self.tree_ds.configure(yscroll=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree_ds.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._populate_dataset_table()

    def _populate_dataset_table(self) -> None:
        for item in self.tree_ds.get_children():
            self.tree_ds.delete(item)
        for i, row in self.df.iterrows():
            self.tree_ds.insert("", tk.END, values=(i + 1, row["label"].upper(), row["text"]))

    def _load_file_from_laptop(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chọn file tập dữ liệu Email / SMS từ laptop của bạn",
            filetypes=[
                ("Tất cả Dataset", "*.csv;*.tsv;*.txt"),
                ("File CSV (*.csv)", "*.csv"),
                ("File TSV / Text (*.tsv;*.txt)", "*.tsv;*.txt"),
                ("Tất cả các file (*.*)", "*.*"),
            ]
        )
        if not file_path:
            return

        try:
            new_df = load_dataset(file_path)
            self.df = new_df
            self.current_filename = os.path.basename(file_path)
            self.train_pipeline()
            self._populate_dataset_table()
            self._update_benchmark_table()
            self._update_confusion_matrix_label()

            self.ds_info_label.config(text=f"Tổng số mẫu: {len(self.df)} | Ham: {(self.df['label']=='ham').sum()} | Spam: {(self.df['label']=='spam').sum()}")
            self.footer_label.config(text=f"File: {self.current_filename} | Tổng mẫu: {len(self.df)} | Từ vựng: {len(self.vectorizer.vocabulary_)} từ | Laplace alpha={self.alpha}")
            messagebox.showinfo("Thành Công", f"Đã nạp {len(self.df)} mẫu dữ liệu từ file '{self.current_filename}' và huấn luyện lại thành công!")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể đọc file: {str(e)}")

    def _reset_mock_data(self) -> None:
        self.df = get_builtin_mock_dataset()
        self.current_filename = "Tập dữ liệu mẫu tích hợp (60 mẫu)"
        self.train_pipeline()
        self._populate_dataset_table()
        self._update_benchmark_table()
        self._update_confusion_matrix_label()

        self.ds_info_label.config(text=f"Tổng số mẫu: {len(self.df)} | Ham: {(self.df['label']=='ham').sum()} | Spam: {(self.df['label']=='spam').sum()}")
        self.footer_label.config(text=f"File: {self.current_filename} | Tổng mẫu: {len(self.df)} | Từ vựng: {len(self.vectorizer.vocabulary_)} từ | Laplace alpha={self.alpha}")
        messagebox.showinfo("Thông Báo", "Đã khôi phục bộ dữ liệu mẫu mặc định (60 mẫu)!")


def start_gui() -> None:
    root = tk.Tk()
    app = SpamClassifierGUI(root)
    root.mainloop()


if __name__ == "__main__":
    start_gui()
