import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.feature_selection import VarianceThreshold
import re
import warnings
import os
import joblib
import json
from collections import Counter
import matplotlib.patches as mpatches

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = ['DejaVu Sans', 'Tahoma']
plt.rcParams['axes.unicode_minus'] = False

def debug_environment():
    print("DEBUGGING ENVIRONMENT:")
    print("="*50)
    
    current_dir = os.getcwd()
    print(f"Thư mục hiện tại: {current_dir}")
    
    data_files = [
        'clean_data_train/quat_dieu_hoa_train_clean.csv',
        'quat_dieu_hoa_train_clean.csv',
        'data.csv'
    ]
    
    print(f"\nKiểm tra files dữ liệu:")
    for file_path in data_files:
        exists = os.path.exists(file_path)
        print(f"  {file_path}: {'Có' if exists else 'Không có'}")
        if exists:
            try:
                df = pd.read_csv(file_path)
                print(f"    Số dòng: {len(df)}")
                print(f"    Các cột: {list(df.columns)}")
                return file_path
            except Exception as e:
                print(f"    Lỗi đọc file: {e}")
    
    print(f"\nTất cả files trong thư mục hiện tại:")
    for item in os.listdir('.'):
        if os.path.isfile(item) and item.endswith('.csv'):
            print(f"  {item}")
    
    print(f"\nTất cả folders:")
    for item in os.listdir('.'):
        if os.path.isdir(item):
            print(f"  {item}/")
            try:
                for subitem in os.listdir(item):
                    if subitem.endswith('.csv'):
                        full_path = os.path.join(item, subitem)
                        print(f"    {full_path}")
            except:
                pass
    
    return None

class CommentRatingClusterer:
    def __init__(self):
        self.vectorizer = None
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.kmeans = None
        self.gmm = None
        self.data = None
        self.results = None
        self.cluster_clarity_threshold = 0.7
        
        self.positive_words = [
            "tốt", "đẹp", "bền", "mát", "hài lòng", "rẻ", "ổn", "êm", "mạnh", "sang",
            "nhanh", "mượt", "sạch", "tiện", "hay", "yêu", "đỉnh", "ok", "xuất sắc", 
            "tuyệt", "hiệu quả", "hoàn hảo", "tuyệt vời", "chất lượng", "xịn", "thích",
            "hợp lý", "ưu việt", "tiện lợi", "ổn định", "nhẹ nhàng", "nhanh chóng",
            "bền bỉ", "sang trọng", "thông minh", "dễ dùng", "hữu ích", "ấn tượng", 
            "đáng tiền", "yên tâm", "nên mua", "good", "dễ sử dụng", "ngon", "cool"
        ]
        
        self.negative_words = [
            "tệ", "hỏng", "chậm", "ồn", "yếu", "dở", "xấu", "lỗi", "khó", "mất", "bực", 
            "phiền", "rối", "bẩn", "hư", "kém", "khó chịu", "giật", "lag", "tồi tệ", 
            "bất tiện", "khó dùng", "lởm", "đắt đỏ", "gây ồn", "loạn", "bực mình", 
            "mệt mỏi", "nhức đầu", "nóng", "nực", "chán", "thất vọng", "bị bể", 
            "mất thời gian", "kêu", "gỉ", "móp", "cháy", "không tốt", "không mát"
        ]    
        
        self.negations = [
            "không", "chẳng", "chả", "chưa", "đâu", "không được", "ko", "k"
        ]
        
        self.intensifiers = [
            "rất", "cực", "siêu", "quá", "hết sức", "vô cùng", "cực kỳ", "đặc biệt"
        ]
    
    def load_data(self, file_path):
        print(f"Đang tải dữ liệu từ: {file_path}")
        
        if not os.path.exists(file_path):
            print(f"File không tồn tại: {file_path}")
            return False
            
        try:
            self.data = pd.read_csv(file_path)
            print(f"Đã tải dữ liệu: {len(self.data)} dòng")
            print(f"Cột có sẵn: {list(self.data.columns)}")
            
            required_columns = ['Comment', 'Rating']
            missing_columns = [col for col in required_columns if col not in self.data.columns]
            
            if missing_columns:
                print(f"Thiếu các cột cần thiết: {missing_columns}")
                return False
            
            for col in ['Comment', 'Rating']:
                null_count = self.data[col].isnull().sum()
                if null_count > 0:
                    print(f"  {col}: {null_count} null values")
            
            return True
            
        except Exception as e:
            print(f"Lỗi khi tải dữ liệu: {e}")
            return False
    
    def preprocess_text(self, text):
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
        
    def create_visualizations(self):
        print("Tạo biểu đồ so sánh trực quan cho KMeans và GMM...")
        # Vẽ biểu đồ cho cả 2 mô hình cùng lúc
        
        fig, axs = plt.subplots(4, 3, figsize=(24, 20))
        axs = axs.flatten()
        
        def plot_for_model(results, model_idx):
            # Biểu đồ phân cụm PCA
            axs[model_idx*6].scatter(results['pca_1'], results['pca_2'], c=results['cluster'], cmap='tab10', alpha=0.7, s=60)
            axs[model_idx*6].set_title(f"{results['model'].iloc[0]}: Phân cụm PCA")
            axs[model_idx*6].set_xlabel("PCA 1")
            axs[model_idx*6].set_ylabel("PCA 2")
            
            # Biểu đồ tính nhất quán
            consistency_colors = {'Nhất quán tích cực': 'green', 'Nhất quán tiêu cực': 'red', 'Mâu thuẫn': 'orange', 'Không rõ': 'gray'}
            for label, color in consistency_colors.items():
                mask = results['consistency_label'] == label
                if mask.any():
                    axs[model_idx*6+1].scatter(results.loc[mask, 'pca_1'], results.loc[mask, 'pca_2'], c=color, label=label, alpha=0.7, s=60)
            axs[model_idx*6+1].set_title(f"{results['model'].iloc[0]}: Tính nhất quán")
            axs[model_idx*6+1].legend()
            axs[model_idx*6+1].set_xlabel("PCA 1")
            axs[model_idx*6+1].set_ylabel("PCA 2")
            
            # Histogram rating theo cluster
            clusters = sorted(results['cluster'].unique())
            for cluster in clusters:
                cluster_data = results[results['cluster'] == cluster]
                axs[model_idx*6+2].hist(cluster_data['Rating'], alpha=0.6, label=f'Cluster {cluster}', bins=[0.5,1.5,2.5,3.5,4.5,5.5], density=True, edgecolor='black', linewidth=0.5)
            axs[model_idx*6+2].set_title(f"{results['model'].iloc[0]}: Phân bố Rating")
            axs[model_idx*6+2].legend()
            axs[model_idx*6+2].set_xlabel("Rating")
            axs[model_idx*6+2].set_ylabel("Density")
            
            # Boxplot sentiment theo cluster
            cluster_sentiments = [results[results['cluster'] == c]['sentiment_score'] for c in clusters]
            axs[model_idx*6+3].boxplot(cluster_sentiments, labels=[f"C{c}" for c in clusters], patch_artist=True)
            axs[model_idx*6+3].set_title(f"{results['model'].iloc[0]}: Sentiment theo Cluster")
            axs[model_idx*6+3].set_ylabel("Sentiment Score")
            axs[model_idx*6+3].axhline(0, color='red', linestyle='--', alpha=0.7)
            
            # Heatmap ma trận confusion cluster vs consistency label
            confusion_data = pd.crosstab(results['cluster'], results['consistency_label'])
            sns.heatmap(confusion_data, annot=True, fmt='d', cmap='Blues', ax=axs[model_idx*6+4], cbar_kws={'label': 'Count'}, square=True)
            axs[model_idx*6+4].set_title(f"{results['model'].iloc[0]}: Ma trận Cluster vs Consistency")
            axs[model_idx*6+4].set_ylabel("Cluster")
            axs[model_idx*6+4].set_xlabel("Consistency Label")
            
            # Pie chart phân bố nhãn nhất quán
            consistency_counts = results['consistency_label'].value_counts()
            colors = ['green', 'red', 'orange', 'gray'][:len(consistency_counts)]
            axs[model_idx*6+5].pie(consistency_counts.values, labels=consistency_counts.index, autopct='%1.1f%%', colors=colors, startangle=90, explode=[0.05]*len(consistency_counts))
            axs[model_idx*6+5].set_title(f"{results['model'].iloc[0]}: Phân bố nhãn tính nhất quán")
        
        # Vẽ cho KMeans
        plot_for_model(self.results_kmeans, 0)
        # Vẽ cho GMM (bắt đầu từ cột thứ 6)
        plot_for_model(self.results_gmm, 1)
        
        plt.tight_layout()
        os.makedirs('cluster_result', exist_ok=True)
        plt.savefig('cluster_result/comparison_clustering.png', dpi=300, bbox_inches='tight')
        print("Đã lưu biểu đồ so sánh: cluster_result/comparison_clustering.png")
        plt.show()
    
    def calculate_sentiment_score(self, text):
        text = self.preprocess_text(text)
        words = text.split()
        
        positive_count = 0
        negative_count = 0
        
        for i, word in enumerate(words):
            if word in self.positive_words:
                weight = 1
                if i > 0 and words[i-1] in self.intensifiers:
                    weight = 1.3
                
                negated = False
                for j in range(max(0, i-2), i):
                    if words[j] in self.negations:
                        negated = True
                        break
                
                if negated:
                    negative_count += weight
                else:
                    positive_count += weight
                    
            elif word in self.negative_words:
                weight = 1
                if i > 0 and words[i-1] in self.intensifiers:
                    weight = 1.3
                
                negated = False
                for j in range(max(0, i-2), i):
                    if words[j] in self.negations:
                        negated = True
                        break
                
                if negated:
                    positive_count += weight
                else:
                    negative_count += weight
        
        total_sentiment_words = positive_count + negative_count
        if total_sentiment_words == 0:
            return 0
        
        raw_score = (positive_count - negative_count) / total_sentiment_words
        smoothed_score = raw_score * 0.6
        
        return smoothed_score
    
    def create_features(self):
        print("Tạo đặc trưng...")
        
        self.data['processed_comment'] = self.data['Comment'].apply(self.preprocess_text)
        self.data['sentiment_score'] = self.data['Comment'].apply(self.calculate_sentiment_score)
        
        self.data['comment_length'] = self.data['Comment'].str.len()
        self.data['word_count'] = self.data['processed_comment'].str.split().str.len()
        
        self.vectorizer = TfidfVectorizer(
            max_features=50,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 1),
            stop_words=None
        )
        
        try:
            tfidf_features = self.vectorizer.fit_transform(self.data['processed_comment'])
            tfidf_df = pd.DataFrame(tfidf_features.toarray(), 
                                   columns=self.vectorizer.get_feature_names_out())
        except Exception as e:
            print(f"Lỗi TF-IDF: {e}")
            tfidf_df = pd.DataFrame(np.random.random((len(self.data), 10)))
        
        features = pd.DataFrame({
            'rating': self.data['Rating'] * 2,
            'sentiment_score': self.data['sentiment_score'] * 3,
            'comment_length': np.log1p(self.data['comment_length']) / 4,
            'word_count': np.log1p(self.data['word_count']) / 3,
        })
        
        n_tfidf_features = min(10, tfidf_df.shape[1])
        for i in range(n_tfidf_features):
            features[f'tfidf_{i}'] = tfidf_df.iloc[:, i]
        
        features_scaled = self.scaler.fit_transform(features)
        
        print(f"Đã tạo {features_scaled.shape[1]} đặc trưng")
        return features_scaled, features
    
    def determine_consistency_labels(self):
        consistency_labels = []
        
        for _, row in self.data.iterrows():
            rating = row['Rating']
            sentiment = row['sentiment_score']
            
            if rating >= 4:
                if sentiment > 0.05:
                    consistency_labels.append('Nhất quán tích cực')
                elif sentiment < -0.15:
                    consistency_labels.append('Mâu thuẫn')
                else:
                    consistency_labels.append('Không rõ')
            elif rating <= 2:
                if sentiment < -0.05:
                    consistency_labels.append('Nhất quán tiêu cực')
                elif sentiment > 0.15:
                    consistency_labels.append('Mâu thuẫn')
                else:
                    consistency_labels.append('Không rõ')
            else:
                if abs(sentiment) <= 0.1:
                    consistency_labels.append('Không rõ')
                else:
                    consistency_labels.append('Mâu thuẫn')
        
        return consistency_labels
    
    def perform_kmeans_clustering(self, features_scaled, n_clusters=4):
        print(f"Chạy KMeans phân cụm với {n_clusters} cụm...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features_scaled)
        try:
            silhouette = silhouette_score(features_scaled, labels)
            ch_score = calinski_harabasz_score(features_scaled, labels)
            db_score = davies_bouldin_score(features_scaled, labels)
            print(f"KMeans - Silhouette: {silhouette:.3f}, Calinski-Harabasz: {ch_score:.3f}, Davies-Bouldin: {db_score:.3f}")
        except Exception as e:
            print(f"Lỗi tính chỉ số phân cụm KMeans: {e}")
            silhouette, ch_score, db_score = 0, 0, 0
        return kmeans, labels, silhouette, ch_score, db_score

    def perform_gmm_clustering(self, features_scaled, n_clusters=4):
        print(f"Chạy Gaussian Mixture Model phân cụm với {n_clusters} cụm...")
        gmm = GaussianMixture(n_components=n_clusters, covariance_type='full', random_state=42)
        labels = gmm.fit_predict(features_scaled)
        try:
            silhouette = silhouette_score(features_scaled, labels)
            ch_score = calinski_harabasz_score(features_scaled, labels)
            db_score = davies_bouldin_score(features_scaled, labels)
            print(f"GMM - Silhouette: {silhouette:.3f}, Calinski-Harabasz: {ch_score:.3f}, Davies-Bouldin: {db_score:.3f}")
        except Exception as e:
            print(f"Lỗi tính chỉ số phân cụm GMM: {e}")
            silhouette, ch_score, db_score = 0, 0, 0
        return gmm, labels, silhouette, ch_score, db_score

    def generate_results_dataframe(self, labels, features_scaled, pca_features, model_name):
        results = self.data.copy()
        results['cluster'] = labels
        results['pca_1'] = pca_features[:, 0]
        results['pca_2'] = pca_features[:, 1]
        results['model'] = model_name
        results['sentiment_score'] = self.data['sentiment_score']
        results['Rating'] = self.data['Rating']
        results['consistency_label'] = self.determine_consistency_labels()
        return results
    
    def perform_clustering(self, n_clusters=4):
        print(f"Thực hiện phân cụm cho KMeans và GMM với {n_clusters} cụm...")
        features_scaled, _ = self.create_features()
        
        # PCA để giảm chiều dữ liệu trực quan
        self.pca = PCA(n_components=2)
        pca_features = self.pca.fit_transform(features_scaled)
        
        # KMeans
        self.kmeans, k_labels, k_sil, k_ch, k_db = self.perform_kmeans_clustering(features_scaled, n_clusters)
        self.results_kmeans = self.generate_results_dataframe(k_labels, features_scaled, pca_features, "KMeans")
        
        # GMM
        self.gmm, g_labels, g_sil, g_ch, g_db = self.perform_gmm_clustering(features_scaled, n_clusters)
        self.results_gmm = self.generate_results_dataframe(g_labels, features_scaled, pca_features, "GMM")
        
        # Trả về chỉ số và kết quả
        metrics = {
            "KMeans": {"silhouette": k_sil, "calinski_harabasz": k_ch, "davies_bouldin": k_db},
            "GMM": {"silhouette": g_sil, "calinski_harabasz": g_ch, "davies_bouldin": g_db}
        }
        return metrics
    
    def save_model_and_results(self, output_dir='cluster_result'):
        print(f"Lưu mô hình và kết quả vào {output_dir}/...")
        try:
            os.makedirs(output_dir, exist_ok=True)
            model_dir = os.path.join(output_dir, 'models')
            os.makedirs(model_dir, exist_ok=True)

            # Lưu KMeans
            if self.kmeans is not None:
                joblib.dump(self.kmeans, os.path.join(model_dir, 'kmeans_model.pkl'))
                print("Đã lưu model KMeans")

            # Lưu GMM
            if self.gmm is not None:
                joblib.dump(self.gmm, os.path.join(model_dir, 'gmm_model.pkl'))
                print("Đã lưu model GMM")

            # Lưu vectorizer, scaler, PCA
            if self.vectorizer is not None:
                joblib.dump(self.vectorizer, os.path.join(model_dir, 'vectorizer.pkl'))
                print("Đã lưu TF-IDF vectorizer")
            if self.scaler is not None:
                joblib.dump(self.scaler, os.path.join(model_dir, 'scaler.pkl'))
                print("Đã lưu scaler")
            if self.pca is not None:
                joblib.dump(self.pca, os.path.join(model_dir, 'pca.pkl'))
                print("Đã lưu PCA")

            # Lưu kết quả phân cụm cho cả 2 mô hình
            self.results_kmeans.to_csv(os.path.join(output_dir, 'kmeans_results.csv'), index=False, encoding='utf-8')
            self.results_gmm.to_csv(os.path.join(output_dir, 'gmm_results.csv'), index=False, encoding='utf-8')
            print("Đã lưu kết quả phân cụm KMeans và GMM")

            # Lưu báo cáo tổng hợp chỉ số
            report_path = os.path.join(output_dir, 'clustering_comparison_report.txt')
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("BÁO CÁO SO SÁNH PHÂN CỤM KMEANS VÀ GMM\n")
                f.write("="*50 + "\n\n")
                f.write(f"Số cụm: {len(self.results_kmeans['cluster'].unique())}\n\n")
                for model_name, res in zip(["KMeans", "GMM"], [self.results_kmeans, self.results_gmm]):
                    f.write(f"Mô hình: {model_name}\n")
                    f.write(f"Số mẫu: {len(res)}\n")
                    f.write(f"Phân bố nhãn tính nhất quán:\n")
                    counts = res['consistency_label'].value_counts()
                    for label, count in counts.items():
                        f.write(f"  {label}: {count} ({count/len(res)*100:.2f}%)\n")
                    f.write("\n")
            print(f"Đã lưu báo cáo: {report_path}")

        except Exception as e:
            print(f"Lỗi khi lưu: {e}")
        
    def get_cluster_descriptions(self):
        descriptions = {}
        
        for cluster in sorted(self.results['cluster'].unique()):
            cluster_data = self.results[self.results['cluster'] == cluster]
            
            if len(cluster_data) == 0:
                descriptions[cluster] = "Cluster rỗng"
                continue
            
            avg_rating = cluster_data['Rating'].mean()
            avg_sentiment = cluster_data['sentiment_score'].mean()
            
            consistency_counts = cluster_data['consistency_label'].value_counts()
            dominant_label = consistency_counts.index[0] if len(consistency_counts) > 0 else 'Unknown'
            
            if avg_rating >= 4.0 and avg_sentiment > 0.1:
                base_desc = "Hài lòng"
            elif avg_rating >= 3.0 and avg_sentiment > -0.1:
                base_desc = "Trung tính tích cực"
            elif avg_rating >= 2.0 and avg_sentiment < -0.1:
                base_desc = "Không hài lòng"
            elif avg_rating < 2.0:
                base_desc = "Rất không hài lòng"
            else:
                base_desc = "Hỗn hợp"
            
            descriptions[cluster] = f"{base_desc} - chủ yếu {dominant_label}"
        
        return descriptions
    
    def analyze_clusters(self):
        print("Phân tích kết quả phân cụm...")
        
        cluster_stats = self.results.groupby('cluster').agg({
            'Rating': ['mean', 'std', 'count'],
            'sentiment_score': ['mean', 'std'],
            'consistency_label': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown'
        }).round(3)
        
        print("Thống kê theo cụm:")
        print(cluster_stats)
        
        consistency_stats = self.results['consistency_label'].value_counts()
        print(f"Phân bố nhãn nhất quán:")
        for label, count in consistency_stats.items():
            percentage = (count / len(self.results)) * 100
            print(f"  {label}: {count} ({percentage:.1f}%)")
        
        return cluster_stats, consistency_stats
    
    def run_complete_analysis(self, file_path, n_clusters=4):
        print("BẮT ĐẦU PHÂN TÍCH PHÂN CỤM VỚI 2 MÔ HÌNH KMEANS & GMM")
        print("="*60)
        if not self.load_data(file_path):
            print("Không thể load dữ liệu")
            return None

        metrics = self.perform_clustering(n_clusters)
        self.create_visualizations()
        self.save_model_and_results()
        self.save_detailed_cluster_report()
        print("Phân tích hoàn tất!")
        # Vẽ biểu đồ so sánh các chỉ số phân cụm
        print("Vẽ biểu đồ so sánh các chỉ số phân cụm...")
        metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={'index': 'Model'})
        metrics_df_melted = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Score')

        plt.figure(figsize=(10, 6))
        ax = sns.barplot(data=metrics_df_melted, x='Metric', y='Score', hue='Model')
        plt.title("So sánh các chỉ số phân cụm giữa KMeans và GMM", fontsize=14)
        plt.ylabel("Giá trị")
        plt.xlabel("Chỉ số đánh giá")
        plt.legend(title="Mô hình")

        # Thêm số lên đầu cột
        for p in ax.patches:
            height = p.get_height()
            if height > 0.001:
                ax.text(p.get_x() + p.get_width()/2, height + 0.02 * height, f'{height:.3f}', 
                        ha='center', va='bottom', fontsize=10, fontweight='bold')


        plt.tight_layout()
        os.makedirs('cluster_result', exist_ok=True)
        plt.savefig('cluster_result/cluster_metrics_comparison.png', dpi=300)
        print("Đã lưu biểu đồ: cluster_result/cluster_metrics_comparison.png")
        plt.show()

        return metrics
    
    def save_detailed_cluster_report(self, output_dir='cluster_result'):
        try:
            os.makedirs(output_dir, exist_ok=True)
            report_path = os.path.join(output_dir, 'cluster_detailed_report.txt')
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("BÁO CÁO CHI TIẾT PHÂN TÍCH CÁC CLUSTER THEO MÔ HÌNH\n")
                f.write("="*70 + "\n\n")
                
                for model_name, results in zip(["KMeans", "GMM"], [self.results_kmeans, self.results_gmm]):
                    f.write(f"--- MÔ HÌNH: {model_name} ---\n")
                    f.write(f"Tổng số mẫu: {len(results)}\n")
                    f.write(f"Số cluster: {len(results['cluster'].unique())}\n\n")
                    
                    clusters = sorted(results['cluster'].unique())
                    for c in clusters:
                        cluster_data = results[results['cluster'] == c]
                        size = len(cluster_data)
                        avg_rating = cluster_data['Rating'].mean()
                        avg_sentiment = cluster_data['sentiment_score'].mean()
                        dominant_consistency = cluster_data['consistency_label'].mode().iloc[0] if not cluster_data['consistency_label'].mode().empty else 'Unknown'
                        
                        f.write(f"Cluster {c}:\n")
                        f.write(f"  - Kích thước: {size}\n")
                        f.write(f"  - Rating trung bình: {avg_rating:.3f}\n")
                        f.write(f"  - Sentiment trung bình: {avg_sentiment:.3f}\n")
                        f.write(f"  - Nhãn tính nhất quán chủ đạo: {dominant_consistency}\n\n")
                    
                    # Phân bố nhãn tính nhất quán toàn bộ
                    f.write(f"Phân bố nhãn tính nhất quán toàn bộ:\n")
                    counts = results['consistency_label'].value_counts()
                    for label, count in counts.items():
                        f.write(f"  {label}: {count} ({count/len(results)*100:.2f}%)\n")
                    f.write("\n" + ("-"*70) + "\n\n")
            
            print(f"Đã lưu báo cáo chi tiết phân cụm: {report_path}")
        
        except Exception as e:
            print(f"Lỗi khi lưu báo cáo chi tiết: {e}")

def run_clustering_analysis_debug(csv_file_path=None, n_clusters=4):
    if csv_file_path is None:
        csv_file_path = debug_environment()
        if csv_file_path is None:
            print("Không tìm thấy file dữ liệu phù hợp")
            return None, None

    print(f"Sử dụng file: {csv_file_path}")

    clusterer = CommentRatingClusterer()
    metrics = clusterer.run_complete_analysis(csv_file_path, n_clusters)

    if metrics is not None:
        print("THÀNH CÔNG!")
        print("Chỉ số phân cụm:")
        for model_name, m in metrics.items():
            print(f"  {model_name}: Silhouette={m['silhouette']:.3f}, Calinski-Harabasz={m['calinski_harabasz']:.3f}, Davies-Bouldin={m['davies_bouldin']:.3f}")

    return clusterer, metrics

if __name__ == "__main__":
    clusterer, results = run_clustering_analysis_debug()