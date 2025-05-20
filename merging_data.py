import os
import pandas as pd
import tkinter as tk

# Merge All csv files in the specified folder
def merge_csv_files():
    mode = mode_var.get()
    if mode == 'train':
        input_folder = "raw_data_train"
        output_folder = "raw_data_train_merged"
    else:
        input_folder = "raw_data_test"
        output_folder = "raw_data_test_merged"

    output_file = file_name_entry.get().strip()

    if not output_file:
        result_label.config(text="Vui lòng nhập tên file để lưu!", fg="red")
        return
    if not output_file.endswith('.csv'):
        output_file += ".csv"

    if not os.path.exists(input_folder):
        result_label.config(text=f"Thư mục nguồn không tồn tại: {input_folder}", fg="red")
        return

    all_files = [f for f in os.listdir(input_folder) if f.endswith('.csv')]
    if not all_files:
        result_label.config(text=f"Không tìm thấy file .csv trong thư mục {input_folder}", fg="red")
        return

    df_list = []
    for file in all_files:
        file_path = os.path.join(input_folder, file)
        try:
            df = pd.read_csv(file_path)
            df_list.append(df)
        except Exception as e:
            result_label.config(text=f"Lỗi khi đọc file {file}: {e}", fg="red")
            return

    merged_df = pd.concat(df_list, ignore_index=True)

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    save_path = os.path.join(output_folder, output_file)
    merged_df.to_csv(save_path, index=False, encoding="utf-8")

    result_label.config(text=f"Đã gộp và lưu file: {save_path}", fg="green")

# Tkinter UI
root = tk.Tk()
root.title("Gộp các file CSV trong thư mục raw_data")

mode_var = tk.StringVar(value='train')  # Default to 'train'

frame_mode = tk.Frame(root)
frame_mode.pack(pady=5)

tk.Label(frame_mode, text="Chọn loại dữ liệu:").pack(side="left")

radio_train = tk.Radiobutton(frame_mode, text="Train", variable=mode_var, value='train')
radio_train.pack(side="left", padx=10)

radio_test = tk.Radiobutton(frame_mode, text="Test", variable=mode_var, value='test')
radio_test.pack(side="left", padx=10)

tk.Label(root, text="Nhập tên file sau khi gộp (vd: merged_data.csv):").pack(pady=5)
file_name_entry = tk.Entry(root, width=50)
file_name_entry.pack(pady=5)

merge_button = tk.Button(root, text="Gộp file CSV", command=merge_csv_files)
merge_button.pack(pady=10)

result_label = tk.Label(root, text="", width=80, height=4, fg="blue", anchor="w", justify="left")
result_label.pack(pady=5)

root.mainloop()
