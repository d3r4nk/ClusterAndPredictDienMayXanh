import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, confusion_matrix, classification_report
import joblib
import re
import os
import warnings
from scipy import stats

warnings.filterwarnings('ignore')

class RatingPredictor:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.results = None
        self.positive_words = [
            "tốt", "đẹp", "bền", "mát", "hài lòng", "rẻ", "ổn", "êm", "mạnh", "sang", "chu đáo",
            "nhanh", "mượt", "sạch", "tiện", "hay", "yêu", "đỉnh", "đáng", "ok", "xuất sắc", 
            "tuyệt", "hiệu quả", "hoàn hảo", "tuyệt vời", "chất lượng", "xịn", "okela", "thích",
            "hợp lý", "ưu việt", "hoàn thiện", "tiện lợi", "ổn định", "nhẹ nhàng", "nhanh chóng",
            "bền bỉ", "tinh tế", "sang trọng", "thông minh", "chuyên nghiệp", "dễ dùng", "hữu ích",
            "ấn tượng", "đáng tiền", "yên tâm", "nên mua", "good", "dễ sử dụng", "ngon", "cool",
            "mát mẻ", "thoáng mát", "dễ chịu", "thư giãn", "yên tĩnh", "an toàn", "tiết kiệm"
        ]
        
        self.negative_words = [
            "tệ", "hỏng", "chậm", "ồn", "yếu", "dở", "xấu", "lỗi", "khó", "mất", "bực", "hại", 
            "phiền", "rối", "bẩn", "hư", "kém", "khó chịu", "giật", "lag", "tồi tệ", "bất tiện", 
            "khó dùng", "lởm", "đắt đỏ", "gây ồn", "loạn", "bực mình", "mệt mỏi", "nhức đầu", 
            "nóng", "nực", "chán", "thất vọng", "bị bể", "mất thời gian", "kêu", "gỉ", "móp", 
            "cháy", "không tốt", "không mát", "nóng bức", "ngột ngạt", "oi bức", "không thoáng"
        ]
        
        self.negations = [
            "không", "chẳng", "chả", "chưa", "đâu", "không được", "ko", "k", "kg", "kh", "khg"
        ]
        
        self.intensifiers = [
            "rất", "cực", "siêu", "quá", "hết sức", "vô cùng", "cực kỳ", "đặc biệt", "khá", "khá là"
        ]
        
    def load_trained_model(self):
        try:
            self.model = joblib.load('excepted_result/best_model.pkl')
            self.vectorizer = joblib.load('excepted_result/vectorizer.pkl')
            print(" Model và vectorizer đã được tải thành công")
            print(f" Model type: {type(self.model).__name__}")
            print(f" Expected features: {getattr(self.model, 'n_features_in_', 'Unknown')}")
            return True
        except FileNotFoundError as e:
            print(f" Không tìm thấy file model: {e}")
            print(" Vui lòng chạy prediction.py trước để train model")
            return False
        except Exception as e:
            print(f" Lỗi khi tải model: {e}")
            return False
    
    def preprocess_text(self, text):
        if pd.isna(text):
            return ""
        
        text = str(text).lower().strip()
        # bỏ các ký tự đặc biệt 
        text = re.sub(r'[^\w\sáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        return text
    
    def calculate_sentiment_score(self, text):
        text = self.preprocess_text(text)
        words = text.split()
        
        positive_count = 0
        negative_count = 0
        
        for i, word in enumerate(words):
            # Check for positive words
            if word in self.positive_words:
                weight = 1
                if i > 0 and words[i-1] in self.intensifiers:
                    weight = 1.5  # Conservative intensifier weight
                
                # Check for negation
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
                    weight = 1.5  # Conservative intensifier weight
                
                # Check for negation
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
        
        # công thức tính sentiment_score 
        sentiment_score = (positive_count - negative_count) / total_sentiment_words
        return sentiment_score * 0.6  # nhân để làm mượt và tránh overfitting     
    def create_sentiment_features(self, data):
        features = []
        
        for _, row in data.iterrows():
            comment = str(row['Comment']).lower()
            sentiment_score = self.calculate_sentiment_score(comment)
            words = comment.split()
            word_count = len(words)
            
            # Count positive and negative words
            positive_word_count = sum(1 for word in words if word in self.positive_words)
            negative_word_count = sum(1 for word in words if word in self.negative_words)
            
            # Calculate ratios with smoothing
            positive_ratio = positive_word_count / (word_count + 1)  # Add 1 for smoothing
            negative_ratio = negative_word_count / (word_count + 1)
            
            # Basic punctuation features
            exclamation_count = min(comment.count('!'), 3)  # Cap at 3 to prevent outliers
            question_count = min(comment.count('?'), 3)
            
            # Create 6 sentiment features
            feature_vector = [
                sentiment_score,
                np.log1p(word_count) / 5,  # Log transform and scale down
                positive_ratio,
                negative_ratio,
                exclamation_count / 10,  # Scale down to avoid over-influence
                question_count / 10       # Scale down to avoid over-influence
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def load_test_data(self, file_path):
        print(f"\n Đang tải dữ liệu test từ: {file_path}")
        
        try:
            test_data = pd.read_csv(file_path)
            print(f" Đã tải dữ liệu: {len(test_data)} dòng")
            print(f" Các cột có sẵn: {list(test_data.columns)}")
            
            # Check required columns
            required_columns = ['Comment']
            missing_columns = [col for col in required_columns if col not in test_data.columns]
            
            if missing_columns:
                print(f" Thiếu các cột bắt buộc: {missing_columns}")
                return None
            
            # Check for null comments
            null_comments = test_data['Comment'].isnull().sum()
            if null_comments > 0:
                print(f" Có {null_comments} comment null, sẽ được xử lý")
            
            # Basic statistics
            print(f" Số comment hợp lệ: {len(test_data) - null_comments}")
            
            # Show Rating distribution if available
            if 'Rating' in test_data.columns:
                rating_dist = test_data['Rating'].value_counts().sort_index()
                print(f" Phân bố Rating:")
                for rating, count in rating_dist.items():
                    percentage = count / len(test_data) * 100
                    print(f"   {rating} sao: {count} ({percentage:.1f}%)")
            else:
                print(" Không có cột Rating - chỉ thực hiện dự đoán")
            
            return test_data
            
        except FileNotFoundError:
            print(f" Không tìm thấy file: {file_path}")
            print(" Vui lòng kiểm tra đường dẫn file")
            return None
        except Exception as e:
            print(f" Lỗi khi tải dữ liệu: {e}")
            return None
    
    def make_predictions(self, test_data):
        """Make predictions on test data with enhanced features"""
        print("\n Đang thực hiện dự đoán...")
        
        # Preprocess comments
        test_comments = test_data['Comment'].apply(self.preprocess_text)
        
        # Transform comments using the trained vectorizer (300 TF-IDF features)
        X_test_tfidf = self.vectorizer.transform(test_comments)
        X_test_dense = X_test_tfidf.toarray()
        
        # Create sentiment features (6 features)
        sentiment_features = self.create_sentiment_features(test_data)
        
        # Combine features (300 + 6 = 306 features - matching training)
        X_test = np.hstack([X_test_dense, sentiment_features])
        
        print(f"   Feature shape check:")
        print(f"   TF-IDF features: {X_test_dense.shape[1]}")
        print(f"   Sentiment features: {sentiment_features.shape[1]}")
        print(f"   Total features: {X_test.shape[1]}")
        print(f"   Expected by model: {getattr(self.model, 'n_features_in_', 'Unknown')}")
        
        # Make predictions
        predictions = self.model.predict(X_test)
        
        # Clip predictions to valid rating range
        predictions_clipped = np.clip(predictions, 1, 5)
        
        # Round to nearest integer for star ratings
        predictions_rounded = np.round(predictions_clipped).astype(int)
        
        # Create results dataframe
        results_df = test_data.copy()
        results_df['Predicted_Rating_Raw'] = predictions
        results_df['Predicted_Rating'] = predictions_clipped
        results_df['Predicted_Rating_Stars'] = predictions_rounded
        
        # Calculate prediction confidence (distance from boundaries)
        confidence_scores = []
        for pred in predictions_clipped:
            # Calculate distance from nearest integer rating
            nearest_int = round(pred)
            distance_from_int = abs(pred - nearest_int)
            # Convert to confidence (closer to integer = higher confidence)
            confidence = 1 - (distance_from_int * 2)  # Scale to 0-1
            confidence_scores.append(max(0, confidence))
        
        results_df['Prediction_Confidence'] = confidence_scores
        
        # Calculate prediction error if actual ratings are available
        if 'Rating' in results_df.columns:
            results_df['Prediction_Error'] = results_df['Rating'] - results_df['Predicted_Rating']
            results_df['Absolute_Error'] = abs(results_df['Prediction_Error'])
            results_df['Within_1_Star'] = (abs(results_df['Prediction_Error']) <= 1).astype(int)
        
        self.results = results_df
        
        print(f" Hoàn thành dự đoán cho {len(results_df)} comment")
        print(f" Rating trung bình dự đoán: {predictions_clipped.mean():.2f}")
        print(f" Độ tin cậy trung bình: {np.mean(confidence_scores):.3f}")
        
        return results_df
    
    def evaluate_model(self, results_df):
        """Evaluate model performance on test data"""
        print("\n Đánh giá hiệu suất mô hình...")
        
        evaluation_results = {}
        
        # Check if true ratings are available
        if 'Rating' in results_df.columns:
            true_ratings = results_df['Rating']
            predicted_ratings = results_df['Predicted_Rating']
            predicted_stars = results_df['Predicted_Rating_Stars']
            
            # Regression metrics
            r2 = r2_score(true_ratings, predicted_ratings)
            mse = mean_squared_error(true_ratings, predicted_ratings)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(true_ratings, predicted_ratings)
            
            # Classification metrics (treating as star ratings)
            accuracy = (true_ratings == predicted_stars).mean()
            
            # Within 1 star accuracy
            within_1_star = (np.abs(true_ratings - predicted_stars) <= 1).mean()
            
            evaluation_results = {
                'R²': r2,
                'RMSE': rmse,
                'MAE': mae,
                'Accuracy (exact stars)': accuracy,
                'Within 1 star accuracy': within_1_star,
                'Mean true rating': true_ratings.mean(),
                'Mean predicted rating': predicted_ratings.mean(),
                'Std true rating': true_ratings.std(),
                'Std predicted rating': predicted_ratings.std()
            }
            
            print(" KẾT QUẢ ĐÁNH GIÁ TỔNG THỂ:")
            for metric, value in evaluation_results.items():
                print(f"  {metric}: {value:.4f}")
            
            # Detailed classification report
            print(f"\n BÁO CÁO PHÂN LOẠI CHI TIẾT:")
            class_report = classification_report(true_ratings, predicted_stars, 
                                               labels=[1, 2, 3, 4, 5], 
                                               target_names=['1 sao', '2 sao', '3 sao', '4 sao', '5 sao'],
                                               zero_division=0)
            print(class_report)
            
        else:
            print(" Không có true ratings để đánh giá - chỉ tạo dự đoán")
            evaluation_results = {
                'Mean predicted rating': results_df['Predicted_Rating'].mean(),
                'Std predicted rating': results_df['Predicted_Rating'].std(),
                'Mean confidence': results_df['Prediction_Confidence'].mean()
            }
        
        return evaluation_results
    
    def create_visualizations(self, results_df, evaluation_results):
        """Create visualizations for prediction results"""
        print("\n Tạo biểu đồ trực quan...")
        
        # Create results folder if it doesn't exist
        os.makedirs('prediction_result', exist_ok=True)
        
        # Determine if we have true ratings
        has_true_ratings = 'Rating' in results_df.columns
        
        # Create a 2x3 grid
        fig = plt.figure(figsize=(18, 12))
        
        if has_true_ratings:
            # 1. Actual vs Predicted Scatter Plot
            plt.subplot(2, 3, 1)
            plt.scatter(results_df['Rating'], results_df['Predicted_Rating'], 
                       c='blue', alpha=0.6, s=30)
            plt.plot([1, 5], [1, 5], 'r--', lw=2, label='Perfect Prediction')
            plt.xlabel('Actual Rating')
            plt.ylabel('Predicted Rating')
            plt.title('Actual vs Predicted Ratings', fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            r2_score_plot = evaluation_results['R²']
            plt.text(0.05, 0.95, f'R² = {r2_score_plot:.3f}', transform=plt.gca().transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            # 2. Confusion Matrix
            plt.subplot(2, 3, 2)
            cm = confusion_matrix(results_df['Rating'], results_df['Predicted_Rating_Stars'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=[1, 2, 3, 4, 5], yticklabels=[1, 2, 3, 4, 5])
            plt.title('Confusion Matrix', fontweight='bold')
            plt.xlabel('Predicted Stars')
            plt.ylabel('Actual Stars')
            
            # 3. Error Distribution
            plt.subplot(2, 3, 3)
            residuals = results_df['Rating'] - results_df['Predicted_Rating']
            plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black', color='lightblue')
            plt.xlabel('Prediction Error')
            plt.ylabel('Frequency')
            plt.title('Error Distribution', fontweight='bold')
            plt.grid(axis='y', alpha=0.3)
            
            mean_error = np.mean(residuals)
            plt.axvline(mean_error, color='red', linestyle='--', label=f'Mean: {mean_error:.3f}')
            plt.legend()
            
            subplot_start = 4
        else:
            subplot_start = 1
        
        # 4. Predicted Rating Distribution
        plt.subplot(2, 3, subplot_start)
        plt.hist(results_df['Predicted_Rating'], bins=20, alpha=0.7, edgecolor='black', color='skyblue')
        plt.xlabel('Predicted Rating')
        plt.ylabel('Frequency')
        plt.title('Predicted Rating Distribution', fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        
        # 5. Predicted Stars Distribution
        plt.subplot(2, 3, subplot_start + 1)
        star_counts = results_df['Predicted_Rating_Stars'].value_counts().sort_index()
        bars = plt.bar(star_counts.index, star_counts.values, alpha=0.7, color='lightgreen', edgecolor='black')
        plt.xlabel('Predicted Stars')
        plt.ylabel('Count')
        plt.title('Predicted Stars Distribution', fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, count in zip(bars, star_counts.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(star_counts)*0.01, 
                    str(count), ha='center', va='bottom', fontweight='bold')
        
        # 6. Summary Statistics
        plt.subplot(2, 3, subplot_start + 2)
        plt.axis('off')
        
        if has_true_ratings:
            summary_text = f"""
    RATING PREDICTION SUMMARY

    Model Features:
    • TF-IDF: 300 features
    • Sentiment: 6 features
    • Total: 306 features ✓

    Dataset:
    • Total Samples: {len(results_df)}
    • Has True Ratings: ✓

    Performance:
    • R²: {evaluation_results['R²']:.4f}
    • RMSE: {evaluation_results['RMSE']:.4f}
    • MAE: {evaluation_results['MAE']:.4f}
    • Exact Accuracy: {evaluation_results['Accuracy (exact stars)']:.4f}
    • Within 1 Star: {evaluation_results['Within 1 star accuracy']:.4f}

    Prediction Quality:
    • Mean Predicted: {evaluation_results['Mean predicted rating']:.2f}
    • Avg Confidence: {results_df['Prediction_Confidence'].mean():.3f}

    Enhanced Features:
    • Sentiment analysis: Active ✓
    • Vietnamese processing: ✓
    • Conservative approach: ✓
            """
        else:
            summary_text = f"""
    RATING PREDICTION SUMMARY

    Model Features:
    • TF-IDF: 300 features
    • Sentiment: 6 features  
    • Total: 306 features ✓

    Dataset:
    • Total Predictions: {len(results_df)}
    • Prediction Only Mode

    Results:
    • Mean Predicted: {evaluation_results['Mean predicted rating']:.2f}
    • Std Predicted: {evaluation_results['Std predicted rating']:.2f}
    • Mean Confidence: {evaluation_results['Mean confidence']:.3f}

    Prediction Distribution:
    • 1 Star: {(results_df['Predicted_Rating_Stars'] == 1).sum()}
    • 2 Stars: {(results_df['Predicted_Rating_Stars'] == 2).sum()}
    • 3 Stars: {(results_df['Predicted_Rating_Stars'] == 3).sum()}
    • 4 Stars: {(results_df['Predicted_Rating_Stars'] == 4).sum()}
    • 5 Stars: {(results_df['Predicted_Rating_Stars'] == 5).sum()}

    Enhanced Features:
    • Sentiment analysis: Active ✓
    • Vietnamese support: ✓
    • Conservative approach: ✓
            """
        
        plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightcyan', alpha=0.8))
        
        plt.tight_layout()
        viz_path = 'prediction_result/prediction_evaluation.png'
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f" Đã lưu biểu đồ: {viz_path}")
        plt.show()
        
        return viz_path
    
    def save_results(self, results_df, evaluation_results):
        """Save prediction results"""
        print(f"\n Lưu kết quả dự đoán...")
        
        # Ensure output directory exists
        os.makedirs('prediction_result', exist_ok=True)
        
        # Prepare output data with proper column order
        output_columns = []
        
        # Start with identification columns
        if 'Index' in results_df.columns:
            output_columns.append('Index')
        
        # Add original data columns
        for col in ['Author', 'Shop', 'Comment', 'Rating', 'Time']:
            if col in results_df.columns:
                output_columns.append(col)
        
        # Add prediction results
        prediction_columns = ['Predicted_Rating_Raw', 'Predicted_Rating', 'Predicted_Rating_Stars', 'Prediction_Confidence']
        output_columns.extend(prediction_columns)
        
        # Add error analysis if available
        if 'Prediction_Error' in results_df.columns:
            error_columns = ['Prediction_Error', 'Absolute_Error', 'Within_1_Star']
            output_columns.extend(error_columns)
        
        # Create final output dataframe
        output_df = results_df[output_columns].copy()
        
        # Sort by confidence (highest first) and then by predicted rating
        output_df = output_df.sort_values(['Prediction_Confidence', 'Predicted_Rating'], ascending=[False, True])
        
        # Reset index
        output_df = output_df.reset_index(drop=True)
        
        # Save main results file
        output_path = 'prediction_result/test_predictions.csv'
        output_df.to_csv(output_path, index=False, encoding='utf-8')
        print(f" Đã lưu kết quả dự đoán: {output_path}")
        print(f"    Số dòng: {len(output_df)}")
        print(f"    Các cột: {len(output_df.columns)}")
        
        # Save evaluation metrics
        eval_df = pd.DataFrame([evaluation_results])
        eval_path = 'prediction_result/prediction_metrics.csv'
        eval_df.to_csv(eval_path, index=False)
        print(f" Đã lưu metrics đánh giá: {eval_path}")
        
        return output_path, eval_path, output_df
    
    def run_complete_prediction(self, file_path):
        
        
        # Step 1: Load model
        if not self.load_trained_model():
            print(" Không thể tải model. Kết thúc quá trình.")
            return None, None, None
        
        # Step 2: Load test data
        test_data = self.load_test_data(file_path)
        if test_data is None:
            print(" Không thể tải dữ liệu test. Kết thúc quá trình.")
            return None, None, None
        
        # Step 3: Make predictions with enhanced features
        results_df = self.make_predictions(test_data)
        
        # Step 4: Evaluate model performance
        evaluation_results = self.evaluate_model(results_df)
        
        # Step 5: Create visualizations
        try:
            viz_path = self.create_visualizations(results_df, evaluation_results)
        except Exception as e:
            print(f" Lỗi tạo biểu đồ: {e}")
            viz_path = None
        
        # Step 6: Save results
        try:
            output_path, eval_path, output_df = self.save_results(results_df, evaluation_results)
        except Exception as e:
            print(f" Lỗi lưu kết quả: {e}")
            return None, None, None
        
        # Step 7: Print final summary
        self.print_final_summary(results_df, evaluation_results, output_df)
        
        return results_df, evaluation_results, output_df
    
    def print_final_summary(self, results_df, evaluation_results, output_df):
        
        
        print("\n MODEL FEATURES:")
        print(" TF-IDF: 300 features")
        print(" Sentiment: 6 features (Vietnamese optimized)")
        print(" Total: 306 features (matching training)")
        print(" Conservative Gradient Boosting")
        print("\n TÓM TẮT KẾT QUẢ:")
        print(f" Đã dự đoán cho {len(results_df)} comment")
        print(f" Rating dự đoán trung bình: {results_df['Predicted_Rating'].mean():.2f}")
        print(f" Độ tin cậy trung bình: {results_df['Prediction_Confidence'].mean():.3f}")
        
        # Show prediction distribution
        star_dist = results_df['Predicted_Rating_Stars'].value_counts().sort_index()
        print(f"\n PHÂN BỐ DỰ ĐOÁN:")
        for star, count in star_dist.items():
            percentage = (count / len(results_df)) * 100
            print(f"  {star} sao: {count} comment ({percentage:.1f}%)")
        
        # Model performance summary (if true ratings available)
        if 'Rating' in results_df.columns:
            print(f"\n HIỆU SUẤT MODEL:")
            print(f"  R² Score: {evaluation_results['R²']:.4f}")
            print(f"  RMSE: {evaluation_results['RMSE']:.4f}")
            print(f"  MAE: {evaluation_results['MAE']:.4f}")
            print(f"  Accuracy (exact): {evaluation_results['Accuracy (exact stars)']:.4f}")
            print(f"  Within 1 star: {evaluation_results['Within 1 star accuracy']:.4f}")
            
            # Performance assessment
            r2 = evaluation_results['R²']
            within_1_acc = evaluation_results['Within 1 star accuracy']
            
            if r2 > 0.6 and within_1_acc > 0.8:
                performance_status = " XUẤT SẮC"
                performance_desc = "Model hoạt động tuyệt vời với sentiment features"
            elif r2 > 0.4 and within_1_acc > 0.7:
                performance_status = " TỐT"
                performance_desc = "Enhanced features cải thiện đáng kể performance"
            elif r2 > 0.2 and within_1_acc > 0.6:
                performance_status = " TRUNG BÌNH"
                performance_desc = "Model hoạt động ở mức chấp nhận được"
            else:
                performance_status = " CẦN CẢI THIỆN"
                performance_desc = "Cần fine-tuning thêm features"
            
            print(f"\n ĐÁNH GIÁ TỔNG QUAN: {performance_status}")
            print(f"    {performance_desc}")
        
        # Confidence analysis
        high_conf = (results_df['Prediction_Confidence'] > 0.7).sum()
        medium_conf = ((results_df['Prediction_Confidence'] > 0.4) & 
                      (results_df['Prediction_Confidence'] <= 0.7)).sum()
        low_conf = (results_df['Prediction_Confidence'] <= 0.4).sum()
        
        print(f"\n PHÂN TÍCH ĐỘ TIN CẬY:")
        print(f"   Cao (>0.7): {high_conf} ({high_conf/len(results_df)*100:.1f}%)")
        print(f"   Trung bình (0.4-0.7): {medium_conf} ({medium_conf/len(results_df)*100:.1f}%)")
        print(f"   Thấp (≤0.4): {low_conf} ({low_conf/len(results_df)*100:.1f}%)")
        
        # Quality recommendations
        data_quality = high_conf / len(results_df)
        if data_quality > 0.7:
            print("   Model có độ tin cậy cao - Ready for production")
        elif data_quality > 0.5:
            print("   Model có độ tin cậy trung bình - Monitor closely")
        else:
            print("   Cần fine-tuning thêm features")
        
        # Model performance recommendations
        if 'Rating' in results_df.columns:
            if evaluation_results['Within 1 star accuracy'] > 0.8:
                print("   Model dự đoán rất chính xác (±1 sao)")
            elif evaluation_results['Within 1 star accuracy'] > 0.6:
                print("   Model có độ chính xác chấp nhận được")
            else:
                print("   Cần fine-tuning hyperparameters")
        
        print(f"\n CÁC FILE ĐÃ TẠO:")
        print("   test_predictions.csv - Kết quả dự đoán chi tiết")
        print("   prediction_metrics.csv - Metrics đánh giá")
        print("   prediction_evaluation.png - Biểu đồ tổng quan")
        
        if 'Rating' in results_df.columns and evaluation_results['R²'] > 0.4:
            print("   Sentiment features đóng góp đáng kể vào độ chính xác")
        else:
            print("   Model cần được cải thiện thêm hoặc cần thêm dữ liệu")
        


def predict_on_csv_data(file_path):
    """Predict ratings on any CSV file with Comment column"""
    predictor = RatingPredictor()
    return predictor.run_complete_prediction(file_path)

def test_feature_compatibility():
    """Test feature compatibility between model and predictor"""
    print(" TESTING FEATURE COMPATIBILITY")
    print("-" * 50)
    
    try:
        # Load model to check expected features
        model = joblib.load('excepted_result/best_model.pkl')
        vectorizer = joblib.load('excepted_result/vectorizer.pkl')
        print(f" Model loaded: {type(model).__name__}")
        print(f" Expected features: {getattr(model, 'n_features_in_', 'Unknown')}")
        print(f" Vectorizer vocabulary size: {len(vectorizer.vocabulary_)}")
        # Test with sample data to detect issues early
        test_data = pd.DataFrame({
            'Comment': ['Quạt này rất tốt, mát lạnh', 'Sản phẩm dở tệ, không mát']
        })
        predictor = RatingPredictor()
        
        processed = test_data['Comment'].apply(predictor.preprocess_text)
        print(f" Text preprocessing: OK")
        
        tfidf_features = vectorizer.transform(processed)
        print(f" TF-IDF features: {tfidf_features.shape[1]}")
        
        sentiment_features = predictor.create_sentiment_features(test_data)
        print(f" Sentiment features: {sentiment_features.shape[1]}")
        
        combined = np.hstack([tfidf_features.toarray(), sentiment_features])
        print(f" Combined features: {combined.shape[1]}")
        
        prediction = model.predict(combined)
        print(f" Prediction test: {prediction}")
        
        return True
        
    except Exception as e:
        print(f" Compatibility test failed: {e}")
        return False

def predict_single_comment(comment_text, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        try:
            model = joblib.load('excepted_result/best_model.pkl')
            vectorizer = joblib.load('excepted_result/vectorizer.pkl')
        except:
            print(" Không thể load model. Vui lòng train model trước.")
            return None
    
    # Create predictor instance
    predictor = RatingPredictor()
    
    # Create test dataframe
    test_df = pd.DataFrame({'Comment': [comment_text]})
    
    # Preprocess
    processed = predictor.preprocess_text(comment_text)
    
    # TF-IDF
    tfidf_features = vectorizer.transform([processed])
    
    # Sentiment features
    sentiment_features = predictor.create_sentiment_features(test_df)
    
    # Combine
    combined_features = np.hstack([tfidf_features.toarray(), sentiment_features])
    
    # Predict
    prediction = model.predict(combined_features)[0]
    prediction_clipped = np.clip(prediction, 1, 5)
    prediction_stars = round(prediction_clipped)
    
    # Calculate confidence
    distance_from_int = abs(prediction_clipped - prediction_stars)
    confidence = max(0, 1 - (distance_from_int * 2))
    return {
        'raw_prediction': prediction,
        'clipped_prediction': prediction_clipped,
        'star_rating': prediction_stars,
        'confidence': confidence,
        'sentiment_score': predictor.calculate_sentiment_score(comment_text)
    }

if __name__ == "__main__":
    if test_feature_compatibility():
        print(" Feature compatibility confirmed!")
        
        # Example usage
        print("\n Example single comment prediction:")
        example_comment = "Quạt này rất tốt, mát lạnh, giá cả hợp lý"
        result = predict_single_comment(example_comment)
        if result:
            print(f"Comment: {example_comment}")
            print(f"Predicted rating: {result['star_rating']} sao ({result['clipped_prediction']:.2f})")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"Sentiment score: {result['sentiment_score']:.3f}")
        
        # Check for CSV file to predict
        test_file = 'clean_data_test/bep_gas_clean.csv' 
        if os.path.exists(test_file):
            print(f"\n Running prediction on {test_file}...")
            results, evaluation, output_data = predict_on_csv_data(test_file)
            
            if results is not None:
                print(f" Đã dự đoán cho {len(results)} comment")
                print(" Kiểm tra thư mục 'prediction_result' để xem kết quả chi tiết")
                
                if 'Rating' in results.columns:
                    r2_score = evaluation['R²']
                    within_1_acc = evaluation['Within 1 star accuracy']
                    print(f"\n Model Performance:")
                    print(f"   R² Score: {r2_score:.4f}")
                    print(f"   Within 1 star accuracy: {within_1_acc:.4f}")
                    
                    if r2_score > 0.6 and within_1_acc > 0.8:
                        performance = "XUẤT SẮC - Model hoạt động tuyệt vời!"
                    elif r2_score > 0.4 and within_1_acc > 0.7:
                        performance = "TỐT - Enhanced sentiment analysis giúp ích đáng kể"
                    else:
                        performance = "TRUNG BÌNH - Cần cải thiện thêm"
                    
                    print(f"   Assessment: {performance}")
                    
                    # Show confidence distribution
                    high_conf = (results['Prediction_Confidence'] > 0.7).sum()
                    total = len(results)
                    confidence_rate = high_conf / total * 100
                    print(f"   High confidence predictions: {confidence_rate:.1f}%")
    else:
        print(" Feature compatibility failed. Vui lòng kiểm tra lại model và vectorizer.")