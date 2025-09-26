import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os
import re
import warnings
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = ['DejaVu Sans', 'Tahoma']
plt.rcParams['axes.unicode_minus'] = False

class ClusteringModelTester:
    def __init__(self):
        self.kmeans_model = None
        self.vectorizer = None
        self.scaler = None
        self.pca_model = None
        
        self.test_data = None
        self.test_results = None
        
        # Giữ nguyên từ khóa tích cực, tiêu cực, phủ định, tăng cường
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
    
    def load_models(self, model_dir='cluster_result/models'):
        print(f"Loading models from {model_dir} ...")
        try:
            kmeans_path = os.path.join(model_dir, 'kmeans_model.pkl')
            vectorizer_path = os.path.join(model_dir, 'vectorizer.pkl')
            scaler_path = os.path.join(model_dir, 'scaler.pkl')
            pca_path = os.path.join(model_dir, 'pca.pkl')
            
            self.kmeans_model = joblib.load(kmeans_path)
            self.vectorizer = joblib.load(vectorizer_path)
            self.scaler = joblib.load(scaler_path)
            self.pca_model = joblib.load(pca_path)
            
            print("Models loaded successfully.")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False

    def load_test_data(self, test_csv):
        print(f"Loading test data from {test_csv} ...")
        try:
            self.test_data = pd.read_csv(test_csv)
            print(f"Loaded {len(self.test_data)} rows with columns: {list(self.test_data.columns)}")
            # Drop rows with missing Comment or Rating
            self.test_data.dropna(subset=['Comment', 'Rating'], inplace=True)
            return True
        except Exception as e:
            print(f"Error loading test data: {e}")
            return False

    def preprocess_text(self, text):
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def calculate_sentiment_score(self, text):
        text = self.preprocess_text(text)
        words = text.split()
        positive_count, negative_count = 0, 0
        
        for i, word in enumerate(words):
            if word in self.positive_words:
                weight = 1.3 if (i > 0 and words[i-1] in self.intensifiers) else 1
                negated = any(words[j] in self.negations for j in range(max(0,i-2), i))
                if negated:
                    negative_count += weight
                else:
                    positive_count += weight
            elif word in self.negative_words:
                weight = 1.3 if (i > 0 and words[i-1] in self.intensifiers) else 1
                negated = any(words[j] in self.negations for j in range(max(0,i-2), i))
                if negated:
                    positive_count += weight
                else:
                    negative_count += weight
        
        total = positive_count + negative_count
        if total == 0:
            return 0
        raw_score = (positive_count - negative_count) / total
        return raw_score * 0.6

    def create_features(self):
        print("Creating test features ...")
        self.test_data['processed_comment'] = self.test_data['Comment'].apply(self.preprocess_text)
        self.test_data['sentiment_score'] = self.test_data['Comment'].apply(self.calculate_sentiment_score)
        self.test_data['comment_length'] = self.test_data['Comment'].str.len()
        self.test_data['word_count'] = self.test_data['processed_comment'].str.split().str.len()
        
        tfidf_features = self.vectorizer.transform(self.test_data['processed_comment'])
        tfidf_df = pd.DataFrame(tfidf_features.toarray(), columns=self.vectorizer.get_feature_names_out())
        
        features = pd.DataFrame({
            'rating': self.test_data['Rating'] * 2,
            'sentiment_score': self.test_data['sentiment_score'] * 3,
            'comment_length': np.log1p(self.test_data['comment_length']) / 4,
            'word_count': np.log1p(self.test_data['word_count']) / 3,
        })
        
        n_tfidf = min(10, tfidf_df.shape[1])
        for i in range(n_tfidf):
            features[f'tfidf_{i}'] = tfidf_df.iloc[:, i]
        
        features_scaled = self.scaler.transform(features)
        print(f"Created features shape: {features_scaled.shape}")
        return features_scaled

    def predict_and_analyze(self):
        features_scaled = self.create_features()
        labels = self.kmeans_model.predict(features_scaled)
        
        try:
            silhouette = silhouette_score(features_scaled, labels)
            print(f"Silhouette score on test set: {silhouette:.3f}")
        except Exception as e:
            print(f"Could not calculate silhouette score: {e}")
        
        pca_features = self.pca_model.transform(features_scaled)
        
        self.test_data['cluster'] = labels
        self.test_data['pca_1'] = pca_features[:, 0]
        self.test_data['pca_2'] = pca_features[:, 1]
        
        print(f"Clusters found: {len(np.unique(labels))}")
        print("Cluster distribution:")
        for c in np.unique(labels):
            count = np.sum(labels == c)
            print(f"  Cluster {c}: {count} samples ({count / len(labels) * 100:.1f}%)")
        
        return self.test_data

    def plot_results(self, output_dir='test_cluster_results'):
        os.makedirs(output_dir, exist_ok=True)
        df = self.test_data
        
        plt.style.use('default')
        sns.set_palette("husl")
        fig = plt.figure(figsize=(20, 16))
        
        # 1. PCA scatter cluster
        plt.subplot(3, 3, 1)
        plt.scatter(df['pca_1'], df['pca_2'], c=df['cluster'], cmap='tab10', s=50, alpha=0.7)
        plt.title('Test Data Clusters PCA')
        plt.xlabel('PCA 1')
        plt.ylabel('PCA 2')
        plt.colorbar()
        plt.grid(True, alpha=0.3)
        
        # 2. Rating vs Sentiment
        plt.subplot(3, 3, 2)
        plt.scatter(df['Rating'], df['sentiment_score'], c=df['cluster'], cmap='tab10', s=50, alpha=0.7)
        plt.title('Rating vs Sentiment Score')
        plt.xlabel('Rating')
        plt.ylabel('Sentiment Score')
        plt.colorbar()
        plt.axhline(0, color='black', linestyle='--', alpha=0.5)
        plt.axvline(3, color='black', linestyle='--', alpha=0.5)
        plt.grid(True, alpha=0.3)
        
        # 3. Histogram rating by cluster
        plt.subplot(3, 3, 3)
        for c in sorted(df['cluster'].unique()):
            plt.hist(df[df['cluster'] == c]['Rating'], alpha=0.6, label=f'Cluster {c}', bins=[0.5,1.5,2.5,3.5,4.5,5.5], density=True, edgecolor='black')
        plt.title('Rating Distribution by Cluster')
        plt.xlabel('Rating')
        plt.ylabel('Density')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Boxplot sentiment by cluster
        plt.subplot(3, 3, 4)
        cluster_sentiments = [df[df['cluster'] == c]['sentiment_score'] for c in sorted(df['cluster'].unique())]
        plt.boxplot(cluster_sentiments, labels=[f'C{c}' for c in sorted(df['cluster'].unique())], patch_artist=True)
        plt.title('Sentiment Score Distribution by Cluster')
        plt.ylabel('Sentiment Score')
        plt.axhline(0, color='red', linestyle='--', alpha=0.7)
        plt.grid(True, alpha=0.3)
        
        # 5. Cluster sizes bar
        plt.subplot(3, 3, 5)
        cluster_sizes = df['cluster'].value_counts().sort_index()
        bars = plt.bar(range(len(cluster_sizes)), cluster_sizes.values, color=plt.cm.tab10(np.linspace(0,1,len(cluster_sizes))), alpha=0.7)
        plt.title('Cluster Sizes')
        plt.xlabel('Cluster')
        plt.ylabel('Number of Samples')
        plt.xticks(range(len(cluster_sizes)), [f'C{i}' for i in cluster_sizes.index])
        plt.grid(True, alpha=0.3)
        for bar, count in zip(bars, cluster_sizes.values):
            plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(cluster_sizes)*0.01, str(count), ha='center', va='bottom')
        
        # 6. Heatmap cluster vs consistency label
        plt.subplot(3, 3, 6)
        
        # Calculate consistency labels on test data
        consistency_labels = []
        for _, row in df.iterrows():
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
        
        df['consistency_label'] = consistency_labels
        confusion_data = pd.crosstab(df['cluster'], df['consistency_label'])
        sns.heatmap(confusion_data, annot=True, fmt='d', cmap='Blues', square=True)
        plt.title('Cluster vs Consistency Label')
        plt.ylabel('Cluster')
        plt.xlabel('Consistency Label')
        
        # 7. Consistency label pie chart
        plt.subplot(3, 3, 7)
        counts = pd.Series(consistency_labels).value_counts()
        colors = ['green', 'red', 'orange', 'gray'][:len(counts)]
        plt.pie(counts.values, labels=counts.index, autopct='%1.1f%%', colors=colors, startangle=90, explode=[0.05]*len(counts))
        plt.title('Consistency Label Distribution')
        
        # 8. PCA with consistency label scatter
        plt.subplot(3, 3, 8)
        for label, color in {'Nhất quán tích cực':'green', 'Nhất quán tiêu cực':'red', 'Mâu thuẫn':'orange', 'Không rõ':'gray'}.items():
            mask = df['consistency_label'] == label
            if mask.any():
                plt.scatter(df.loc[mask, 'pca_1'], df.loc[mask, 'pca_2'], c=color, label=label, alpha=0.7, s=60)
        plt.title('PCA with Consistency Labels')
        plt.xlabel('PCA 1')
        plt.ylabel('PCA 2')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 9. Summary statistics text box
        plt.subplot(3, 3, 9)
        plt.axis('off')
        total_samples = len(df)
        n_clusters = len(df['cluster'].unique())
        cluster_sizes = df['cluster'].value_counts()
        balance_ratio = cluster_sizes.min() / cluster_sizes.max()
        consistency_counts = pd.Series(consistency_labels).value_counts()
        
        summary_text = f"""
        CLUSTERING TEST SUMMARY
        
        Total samples: {total_samples}
        Clusters found: {n_clusters}
        
        Cluster distribution:
        """
        for c, count in cluster_sizes.items():
            summary_text += f"\n  Cluster {c}: {count} ({count/total_samples*100:.1f}%)"
        summary_text += f"\n\nConsistency distribution:"
        for label, count in consistency_counts.items():
            summary_text += f"\n  {label}: {count} ({count/total_samples*100:.1f}%)"
        summary_text += f"\n\nBalance ratio: {balance_ratio:.3f}\n"
        
        plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes,
                 fontsize=9, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='lightcyan', alpha=0.8))
        
        plt.tight_layout()
        
        viz_path = os.path.join(output_dir, 'test_clustering_visualization.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization: {viz_path}")
        plt.show()
    
    def save_test_results(self, output_dir='test_cluster_results'):
        os.makedirs(output_dir, exist_ok=True)
        df = self.test_data
        
        output_columns = ['Comment', 'Rating']
        if 'Index' in df.columns:
            output_columns = ['Index'] + output_columns
        else:
            df['Index'] = range(1, len(df)+1)
            output_columns = ['Index'] + output_columns
        
        for col in ['Author', 'Shop', 'Time']:
            if col in df.columns:
                output_columns.append(col)
            else:
                df[col] = 'N/A'
                output_columns.append(col)
        
        output_columns += ['cluster', 'sentiment_score', 'consistency_label']
        
        cluster_descriptions = self.get_cluster_descriptions()
        df['cluster_description'] = df['cluster'].map(cluster_descriptions)
        output_columns.append('cluster_description')
        
        output_data = df[output_columns].copy()
        output_data = output_data.sort_values(['cluster', 'Rating'])
        
        output_path = os.path.join(output_dir, 'test_clustering_results.csv')
        output_data.to_csv(output_path, index=False, encoding='utf-8')
        
        print(f"Saved test results: {output_path} with {len(output_data)} rows")
        
        self.create_performance_report(output_dir)
        return output_data
    
    def get_cluster_descriptions(self):
        df = self.test_data
        descriptions = {}
        for c in sorted(df['cluster'].unique()):
            cluster_data = df[df['cluster'] == c]
            avg_rating = cluster_data['Rating'].mean()
            avg_sentiment = cluster_data['sentiment_score'].mean()
            if avg_rating >= 4.0 and avg_sentiment > 0.1:
                desc = "Hài lòng - Rating cao, sentiment tích cực"
            elif avg_rating >= 3.0 and avg_sentiment > -0.1:
                desc = "Trung tính tích cực - Rating trung bình"
            elif avg_rating >= 2.0 and avg_sentiment < -0.1:
                desc = "Không hài lòng - Rating thấp"
            elif avg_rating < 2.0:
                desc = "Rất không hài lòng - Rating rất thấp"
            else:
                desc = "Hỗn hợp - Rating và sentiment không rõ ràng"
            descriptions[c] = desc
        return descriptions
    
    def create_performance_report(self, output_dir='test_cluster_results'):
        report_path = os.path.join(output_dir, 'test_performance_report.txt')
        df = self.test_data
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("BÁO CÁO HIỆU SUẤT PHÂN CỤM\n")
            f.write("="*60 + "\n\n")
            f.write(f"Tổng số mẫu test: {len(df)}\n")
            f.write(f"Số clusters: {len(df['cluster'].unique())}\n")
            f.write(f"Rating trung bình: {df['Rating'].mean():.2f}\n")
            f.write(f"Sentiment trung bình: {df['sentiment_score'].mean():.3f}\n\n")
            
            cluster_sizes = df['cluster'].value_counts().sort_index()
            min_size = cluster_sizes.min()
            max_size = cluster_sizes.max()
            balance_ratio = min_size / max_size
            
            f.write(f"Balance ratio: {balance_ratio:.3f}\n")
            f.write(f"Cluster nhỏ nhất: {min_size} mẫu ({min_size/len(df)*100:.1f}%)\n")
            f.write(f"Cluster lớn nhất: {max_size} mẫu ({max_size/len(df)*100:.1f}%)\n\n")
            
            f.write("Chi tiết từng cluster:\n")
            for c in sorted(df['cluster'].unique()):
                cluster_data = df[df['cluster'] == c]
                f.write(f"Cluster {c}:\n")
                f.write(f"  Số mẫu: {len(cluster_data)}\n")
                f.write(f"  Rating trung bình: {cluster_data['Rating'].mean():.2f}\n")
                f.write(f"  Sentiment trung bình: {cluster_data['sentiment_score'].mean():.3f}\n")
                f.write(f"  Mô tả: {self.get_cluster_descriptions()[c]}\n\n")
        
        print(f"Saved performance report: {report_path}")

def run_clustering_model_test(test_csv='clean_data_test/merged_data_for_test.csv',
                              model_dir='cluster_result/models'):
    tester = ClusteringModelTester()
    if not tester.load_models(model_dir):
        print("Model loading failed!")
        return None
    if not tester.load_test_data(test_csv):
        print("Test data loading failed!")
        return None
    tester.predict_and_analyze()
    tester.plot_results()
    tester.save_test_results()
    print("Test complete!")
    return tester.test_results

if __name__ == "__main__":
    run_clustering_model_test()
