import time
import tkinter as tk
from tkinter import messagebox
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.service import Service
from selenium.webdriver.edge.options import Options
from selenium.webdriver.common.keys import Keys
import os

# Sample : https://www.dienmayxanh.com/quat-dieu-hoa/sunhouse-shd7727-kg/danh-gia - 1084 cmt
#          https://www.dienmayxanh.com/quat-dieu-hoa/quat-dieu-hoa-sunhouse-shd7745/danh-gia - 144 cmt
#          https://www.dienmayxanh.com/quat-dieu-hoa/ava-rpd-80/danh-gia - 431 cmt
#          https://www.dienmayxanh.com/quat-dieu-hoa/quat-dieu-hoa-delites-rpd-30/danh-gia - 208 cmt
#          https://www.dienmayxanh.com/quat-dieu-hoa/may-lam-mat-khong-khi-kangaroo-kg50f62/danh-gia - 547 cmt
#          https://www.dienmayxanh.com/quat-dieu-hoa/may-lam-mat-khong-khi-kangaroo-kg50f79/danh-gia - 384 cmt

def scrape_comments():
    index = 1
    
    URL = url_entry.get().strip() # Get the stripped URL from URL_entry
    file_name = file_name_entry.get().strip() # Get the file name to save from file_name_entry
    mode = mode_var.get() # Get the radio button value (train or test)
    
    if not URL:
        result_label.config(text="Vui lòng nhập URL trang đánh giá của sản phẩm!", fg="red")
        return
    if not file_name:
        file_name = "comments.csv"  # Default csv file name
    if not file_name.endswith('.csv'):
        file_name += ".csv"

    result_label.config(text="Đang lấy dữ liệu...", fg="blue")
    root.update()
    
    # Init Edge Browser
    edge_options = Options()
    edge_options.add_argument("--start-maximized") # Maximize the window
    edge_options.add_argument("--ignore-certificate-errors")
    edge_options.add_argument("--ignore-ssl-errors")
    edge_options.add_argument("--disable-web-security")
    service = Service(r"C:\Users\torod\Downloads\edgedriver_win64 (2)\msedgedriver.exe")

    driver = webdriver.Edge(service=service, options=edge_options)
    
    data = []
    try:
        driver.get(URL)
        time.sleep(3)
        
        while True:
            for _ in range(5):  # Scroll down for more comments
                driver.find_element(By.TAG_NAME, "body").send_keys(Keys.SPACE)
                time.sleep(2)
                
            # Get the comment list
            comment_list = driver.find_elements(By.CSS_SELECTOR, "ul.comment-list li")
            if not comment_list:
                break
            
            for comment in comment_list:
                try:
                    author = comment.find_element(By.CLASS_NAME, "cmt-top-name").text # Author name
                    if author == "":
                        author = "N/A"
                except:
                    author = "N/A"
                
                try:
                    shop = comment.find_element(By.CLASS_NAME, "confirm-buy").text.strip() # Location of the shop
                    if shop:
                        shop = shop.replace("Đã mua tại ", "") # Delete the unnecessary words        
                except:
                    shop = "N/A"
                    
                try:
                    rating = len(comment.find_elements(By.CSS_SELECTOR, ".cmt-top-star .iconcmt-starbuy")) # Count the stars
                except:
                    rating = "N/A"
                    
                try:
                    text = comment.find_element(By.CLASS_NAME, "cmt-txt").text # Comment
                    if text == "":
                        text = "N/A"
                except:
                    text = "N/A"
                    
                try:    
                    used_time = comment.find_element(By.CSS_SELECTOR, "span.cmtd.dot-line").text.strip() # Time
                    used_time = used_time.replace("Đã dùng khoảng ", "")
                except:
                    used_time = "N/A"
                    
                    
                # Got the data
                data.append([index, author, shop, rating, used_time, text])
                index = index + 1
            
            # Check if there is any next page
            try:
                current_page = int(driver.find_element(By.XPATH, '//span[@class="active"]').text.strip())
                print(f" Đang ở trang: {current_page}")
            except:
                current_page = "1"
            
            page_links = driver.find_elements(By.XPATH, '//div[@class="pagcomment"]/a')

            next_page = None
            for page in page_links:
                try:
                    page_num = page.text.strip()
                    if page_num.isdigit() and int(page_num) == int(current_page) + 1:
                        next_page = page
                        break
                except:
                    continue

            if next_page:
                print(f"Chuyển sang trang {int(current_page) + 1}...")
                next_page.click()
                time.sleep(3)
            else:
                print("Đã đến trang cuối cùng.")
                break

        
        # Export data.csv file
        df = pd.DataFrame(data, columns=["Index", "Author", "Shop", "Rating", "Time","Comment"])
        
        # Create a folder to save the data if it doesn't exist
        folder_name = f"raw_data_{mode}"
        os.makedirs(folder_name, exist_ok=True)
        
        # Save the data to a CSV file
        df.to_csv(f"{folder_name}/{file_name}.csv", index=False, encoding="utf-8")

        # Update the result label
        result_label.config(text=f"Đã lưu dữ liệu vào file {file_name}.csv trong thư mục {folder_name}!", fg="green")
        driver.quit()

    except Exception as e:
        result_label.config(text=f"Error: {e}", fg="red")
        print(f"{result_label}")
        driver.quit()

# Create a simple UI with Tkinter
root = tk.Tk()
root.title("Cào dữ liệu bình luận từ Điện Máy Xanh...")

# URL's Label and Entry 
tk.Label(root, text="Nhập URL sản phẩm:").pack(pady=5)
url_entry = tk.Entry(root, width=50)
url_entry.pack(pady=5)

# File name 
tk.Label(root, text="Nhập tên file lưu định dạng .csv (mặc định: comments.csv):").pack(pady=5)
file_name_entry = tk.Entry(root, width=50)
file_name_entry.pack(pady=5)

# Radio buttons for mode train/test
mode_var = tk.StringVar(value="train")  # Default to 'train'
mode_frame = tk.Frame(root)
mode_frame.pack(pady=5)

tk.Label(mode_frame, text="Chọn chế độ lưu dữ liệu:").pack(side=tk.LEFT)
tk.Radiobutton(mode_frame, text="Train", variable=mode_var, value="train").pack(side=tk.LEFT, padx=10)
tk.Radiobutton(mode_frame, text="Test", variable=mode_var, value="test").pack(side=tk.LEFT)

# Scrape button
scrape_button = tk.Button(root, text="Lấy dữ liệu", command=scrape_comments)
scrape_button.pack(pady=10)

# Result label
result_label = tk.Label(root, text="", width=80, height=20, justify="left", anchor="w")
result_label.pack(pady=5)

root.mainloop()