=============================================================================
HƯỚNG DẪN SỬ DỤNG CÁC FILE TEST ĐỂ KIỂM THỬ TỪ MÁY TÍNH (LAPTOP)
Học phần: Trí tuệ Nhân tạo | Phân loại thư rác (Multinomial Naive Bayes)
=============================================================================

Các file test được tổ chức sẵn tại:
1. Thư mục: test_files/datasets/ (Dành cho Nạp tập dữ liệu & Huấn luyện lại mô hình)
   - dataset_emails_standard_100.csv  : 100 mẫu email chuẩn (50 Ham / 50 Spam).
   - dataset_kaggle_sms_spam.csv      : 80 mẫu chuẩn cấu trúc Kaggle (cột v1, v2).
   - dataset_uci_sms_collection.tsv   : 70 mẫu phân tách bằng dấu Tab (TSV) chuẩn UCI.
   - dataset_corporate_enron.csv      : 60 mẫu email doanh nghiệp (cột Category, Message).
   - dataset_bilingual_vietnam.csv    : 50 mẫu song ngữ Việt - Anh thực tế (Vietcombank, Shopee...).

2. Thư mục: test_files/single_emails/ (Dành cho thử nghiệm phân loại từng Email .txt)
   - spam_trung_thuong_xo_so.txt        : Email lừa đảo trúng thưởng $1,000,000
   - spam_khoa_tai_khoan_ngan_hang.txt: Email phishing ngân hàng Chase
   - spam_dau_tu_tien_ao_crypto.txt   : Email spam đầu tư Bitcoin lợi nhuận 500%
   - spam_viec_lam_online_1500usd.txt : Email tuyển dụng việc làm tại nhà lừa đảo
   - spam_vay_tien_nhanh_lai_suat_0.txt: Tin nhắn rác mời vay tiền online
   - ham_bien_ban_hop_du_an.txt       : Biên bản họp dự án sprint phần mềm
   - ham_xac_nhan_ve_may_bay.txt      : Xác nhận đặt vé máy bay Vietnam Airlines
   - ham_loi_chuc_sinh_nhat.txt       : Lời chúc sinh nhật đồng nghiệp
   - ham_ho_tro_khach_hang_ticket.txt : Thư phản hồi hỗ trợ kỹ thuật dịch vụ Cloud
   - ham_thong_bao_hoc_phi_lich_thi.txt: Thông báo lịch thi từ trường đại học

3. Các file copy nhanh ngay tại thư mục gốc của dự án:
   - test_dataset_standard_100.csv
   - test_dataset_kaggle_format.csv
   - test_dataset_uci_format.tsv
   - test_dataset_vietnam_bilingual.csv
   - test_email_spam_1.txt
   - test_email_spam_2.txt
   - test_email_ham_1.txt
   - test_email_ham_2.txt

-----------------------------------------------------------------------------
CÁCH SỬ DỤNG TRÊN GIAO DIỆN DESKTOP GUI (gui_app.py):
- Nạp Dataset: Bấm nút "📂 Chọn File Từ Laptop" ở góc phải phía trên (hoặc ở Tab 3),
  chọn bất kỳ file CSV/TSV nào ở trên để nạp và xem đánh giá đối chứng.
- Phân loại trực tiếp: Mở Tab 1, bấm "📂 Nạp File .txt", chọn file test email
  như 'test_email_spam_1.txt' để xem kết quả phân loại và các từ khóa giải thích!

CÁCH SỬ DỤNG TRÊN GIAO DIỆN WEB (run_app.py):
- Nạp Dataset: Ở thanh điều hướng trên cùng, bấm "📂 Chọn File Từ Laptop",
  chọn file CSV/TSV từ máy tính.
- Phân loại trực tiếp: Bấm "📂 Chọn file .txt từ máy" hoặc kéo thả file vào khung nhập liệu.
=============================================================================
