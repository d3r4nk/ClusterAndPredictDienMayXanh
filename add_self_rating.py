import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import re
import os

# Good and bad words for sentiment analysis
good_words = [
    "mát", "hài lòng", "rẻ", "ổn", "êm", "phù hợp", "ủng hộ", "nhiệt tình", "mạnh", "sang", "chu đáo",
    "tốt", "đẹp", "bền", "nhanh", "mạnh", "mượt", "êm", "sạch", "tiện", "hay", "ổn", "yêu", "đỉnh", "đáng", "ok",
    "xuất sắc", "tuyệt", "hiệu quả", "hoàn hảo", "tuyệt vời", "chất lượng", "tuyệt hảo", "xịn", "okela", "thích",
    "giá trị", "hợp lý", "ưu việt", "tuyệt đỉnh", "hoàn thiện", "tiện lợi", "ổn định", "nhẹ nhàng", "nhanh chóng",
    "bền bỉ", "tinh tế", "sang trọng", "hài lòng", "thông minh", "chất lượng cao", "chuyên nghiệp", "dễ dùng",
    "hữu ích", "mạnh mẽ", "ấn tượng", "đáng tiền", "nhạy", "đáng", "yên tâm", "nên mua", "good", "dễ sử dụng"
]
bad_words = [
    "nóng", "nực", "chán", "thất vọng", "bị bể", "khó", "mất thời gian", "kêu", "gỉ", "rỉ nước", "móp", "dở", "cháy",
    "kém", "tệ", "hỏng", "chậm", "ồn", "yếu", "dở", "xấu", "lỗi", "đơ", "khó", "mất", "bực", "hại", "phiền", "rối",
    "bẩn", "hư", "kém chất lượng", "khó chịu", "chập chờn", "giật", "lag", "mất điện", "quá tải", "tốn kém",
    "tồi tệ", "bất tiện", "khó dùng", "thiếu ổn định", "lởm", "rẻ tiền", "đắt đỏ", "gây ồn", "lâu", "loạn", "lung tung",
    "lộn xộn", "bực mình", "phiền phức", "mệt mỏi", "vướng víu", "nhức đầu", "khó chịu", "tràn nước", "chảy nước"
]

# Negations and intensifiers
negations = ["không", "chẳng", "chả", "chưa", "đâu", "không được"]
intensifiers = ["rất", "cực kỳ", "cực", "siêu", "vô cùng", "quá", "hết sức"]

def analyze_comment(comment):
    comment = comment.lower()
    score = 0

    for word in good_words + bad_words:
        pattern = r"(?:\b\w+\b\s+){0,2}" + re.escape(word)
        matches = re.findall(pattern, comment)

        for match in matches:
            weight = 1
            if any(neg in match for neg in negations):
                weight *= -1
            if any(intens in match for intens in intensifiers):
                weight *= 2

            if word in good_words:
                score += weight
            elif word in bad_words:
                score -= weight

    if score >= 2:
        return 5
    elif score == 1:
        return 4
    elif score == 0:
        return 3
    elif score == -1:
        return 2
    else:
        return 1

def process_file(file_path, mode):
    try:
        df = pd.read_csv(file_path)
        df['Self_Rating'] = df['Comment'].astype(str).apply(analyze_comment)

        # Check if the file is for training or testing
        if mode == "train":
            output_dir = "clean_data_train"
        else:
            output_dir = "clean_data_test"

        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Output file name
        base_name = os.path.basename(file_path)
        output_file = os.path.join(output_dir, os.path.splitext(base_name)[0] + "_with_self_rating.csv")

        df.to_csv(output_file, index=False)

        messagebox.showinfo("Hoàn tất", f"Đã xử lý file!\nFile kết quả: {output_file}")
    except Exception as e:
        messagebox.showerror("Lỗi", f"Đã xảy ra lỗi: {e}")

def select_file():
    mode = mode_var.get()
    file_path = filedialog.askopenfilename(initialdir=".", title="Chọn file CSV",
                                           filetypes=[("CSV files", "*.csv")])
    if file_path:
        process_file(file_path, mode)
    else:
        messagebox.showwarning("Cảnh báo", "Vui lòng chọn file CSV!")

root = tk.Tk()
root.title("Phân tích Self Rating từ bình luận")
root.geometry("400x250")

tk.Label(root, text="Chọn chế độ xử lý", pady=10).pack()

mode_var = tk.StringVar(value="train")
frame = tk.Frame(root)
frame.pack()

tk.Radiobutton(frame, text="Train", variable=mode_var, value="train").pack(side=tk.LEFT, padx=20)
tk.Radiobutton(frame, text="Test", variable=mode_var, value="test").pack(side=tk.LEFT, padx=20)

tk.Label(root, text="Chọn file .csv để xử lý", pady=20).pack()
tk.Button(root, text="Chọn file", command=select_file, height=2, width=20).pack()

root.mainloop()
