"""
=============================================================================
TRÌNH KHỞI CHẠY ỨNG DỤNG PHÂN LOẠI EMAIL SPAM (APPLICATION LAUNCHER)
=============================================================================
Lựa chọn chế độ chạy:
  1. Web Application (Khuyến nghị): Giao diện Web Dashboard hiện đại, biểu đồ trực quan.
  2. Desktop GUI: Cửa sổ đồ họa ứng dụng Desktop Tkinter.
  3. Terminal CLI: Chạy kiểm thử dòng lệnh với tính năng chọn file từ Laptop.
=============================================================================
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="AI Spam Email Classifier Launcher")
    parser.add_argument("--mode", choices=["web", "gui", "cli"], default="web", help="Chế độ chạy: web (mặc định), gui (Desktop), cli (Dòng lệnh)")
    parser.add_argument("-f", "--file", type=str, default=None, help="Đường dẫn file dataset từ laptop (CSV/TSV/TXT)")
    parser.add_argument("--choose-file", action="store_true", help="Mở hộp thoại chọn file từ laptop trước khi chạy")
    parser.add_argument("--port", type=int, default=5000, help="Cổng chạy Web server (mặc định: 5000)")

    args = parser.parse_args()

    if args.mode == "web":
        print("[*] Đang khởi chạy Giao diện Web Application Dashboard...")
        from app_server import start_server, MANAGER
        from spam_classifier import load_dataset, select_file_from_laptop
        import os

        # Nếu truyền file hoặc yêu cầu chọn file ngay khi bật server
        target_file = args.file
        if args.choose_file:
            print("[*] Đang mở hộp thoại chọn file từ laptop...")
            target_file = select_file_from_laptop()

        if target_file and os.path.exists(target_file):
            print(f"[*] Nạp file dữ liệu từ laptop: {target_file}")
            df_custom = load_dataset(target_file)
            MANAGER.train_pipeline(df_custom, filename=os.path.basename(target_file))

        start_server(port=args.port, open_browser=True)

    elif args.mode == "gui":
        print("[*] Đang khởi chạy Giao diện Desktop GUI (Tkinter)...")
        from gui_app import start_gui
        start_gui()

    elif args.mode == "cli":
        print("[*] Đang chạy kiểm thử dòng lệnh (CLI)...")
        from spam_classifier import main as run_cli
        run_cli()


if __name__ == "__main__":
    main()
