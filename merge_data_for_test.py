import pandas as pd
import os

def merge_csv_files():
    file1 = 'clean_data_test/bep_gas_clean.csv'
    file2 = 'clean_data_test/quat_dieu_hoa_test_clean.csv'
    if not os.path.exists(file1):
        print(f"Error: {file1} không tồn tại!")
        return
    
    if not os.path.exists(file2):
        print(f"Error: {file2} không tồn tại!")
        return
    
    try:
        # Đọc file CSV
        print("Đang đọc file bep_gas_clean.csv...")
        df_bep_gas = pd.read_csv(file1, encoding='utf-8')
        
        print("Đang đọc file quat_dieu_hoa_test_clean.csv...")
        df_quat_dieu_hoa = pd.read_csv(file2, encoding='utf-8')
        
        # Thêm cột Product_Type để phân biệt loại sản phẩm
        df_bep_gas['Product_Type'] = 'Bep_Gas'
        df_quat_dieu_hoa['Product_Type'] = 'Quat_Dieu_Hoa'
        
        # Merge hai dataframe
        print("Đang merge dữ liệu...")
        merged_df = pd.concat([df_bep_gas, df_quat_dieu_hoa], ignore_index=True)
        
        # Reset index để có index liên tục từ 0
        merged_df.reset_index(drop=True, inplace=True)
        
        # Tạo Index mới liên tục
        merged_df['Index'] = range(1, len(merged_df) + 1)
        
        # Sắp xếp lại thứ tự cột
        columns_order = ['Index', 'Author', 'Shop', 'Rating', 'Time', 'Comment', 'Product_Type']
        merged_df = merged_df[columns_order]
        
        # Lưu file merged
        output_file = 'clean_data_test/merged_data_for_test.csv' 
        merged_df.to_csv(output_file, index=False, encoding='utf-8')
        
        
        return merged_df
        
    except Exception as e:
        print(f" Lỗi khi merge file: {str(e)}")
        return None

def analyze_merged_data(df):
    """
    Phân tích dữ liệu đã merge
    """
    if df is None:
        return
    
    
    
    
# Chạy chương trình chính
if __name__ == "__main__":
    print(" BẮT ĐẦU MERGE CSV FILES")
    print("=" * 50)
    
    # Merge files
    merged_data = merge_csv_files()
    
    # Phân tích dữ liệu nếu merge thành công
    if merged_data is not None:
        analyze_merged_data(merged_data)
        
        # Lưu thêm file Excel nếu muốn
        try:
            excel_file = 'merged_data.xlsx'
            merged_data.to_excel(excel_file, index=False)
            print(f"\n Đã lưu thêm file Excel: {excel_file}")
        except Exception as e:
            print(f"  Không thể lưu file Excel: {str(e)}")
    
    print(f"\n HOÀN THÀNH!")