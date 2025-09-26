import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE
import warnings
import os
import joblib
import re
from scipy import stats

warnings.filterwarnings('ignore')

class RatingPredictor:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = float('-inf')
        self.vectorizer = None
        self.scaler = StandardScaler()
        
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
        
    def load_and_check_data(self):
        try:
            try:
                train_data = pd.read_csv('clean_data_train/quat_dieu_hoa_train_clean.csv')
                test_data = pd.read_csv('clean_data_test/quat_dieu_hoa_test_clean.csv')
                separate_files = True
            except:
                train_data = pd.read_csv('clean_data_train/quat_dieu_hoa_train_clean.csv')
                test_data = None
                separate_files = False
            
            print(f"Training data: {train_data.shape}")
            if test_data is not None:
                print(f"Test data: {test_data.shape}")
                
            if separate_files and test_data is not None:
                train_data, test_data = self.detect_data_leakage(train_data, test_data)
                return train_data, test_data, separate_files
            else:
                return train_data, test_data, separate_files
                
        except FileNotFoundError as e:
            print(f"Error loading data: {e}")
            return None, None, False
    
    def detect_data_leakage(self, train_data, test_data):
        print("Checking for data leakage...")
        
        original_train_size = len(train_data)
        original_test_size = len(test_data)
        
        train_comments = set(train_data['Comment'].dropna().str.strip())
        test_comments = set(test_data['Comment'].dropna().str.strip())
        duplicates = train_comments.intersection(test_comments)
        
        if len(duplicates) > 0:
            print(f"Found {len(duplicates)} duplicate comments - removing from test set")
            
            test_duplicate_mask = test_data['Comment'].str.strip().isin(duplicates)
            test_data_cleaned = test_data[~test_duplicate_mask].copy()
            
            train_internal_duplicates = train_data.duplicated(subset=['Comment'], keep='first').sum()
            test_internal_duplicates = test_data_cleaned.duplicated(subset=['Comment'], keep='first').sum()
            
            if train_internal_duplicates > 0:
                train_data_cleaned = train_data.drop_duplicates(subset=['Comment'], keep='first')
            else:
                train_data_cleaned = train_data.copy()
                
            if test_internal_duplicates > 0:
                test_data_cleaned = test_data_cleaned.drop_duplicates(subset=['Comment'], keep='first')
            
            train_data_cleaned = train_data_cleaned.reset_index(drop=True)
            test_data_cleaned = test_data_cleaned.reset_index(drop=True)
            
            if 'Index' in train_data_cleaned.columns:
                train_data_cleaned['Index'] = range(1, len(train_data_cleaned) + 1)
            if 'Index' in test_data_cleaned.columns:
                test_data_cleaned['Index'] = range(1, len(test_data_cleaned) + 1)
            
            print(f"After cleaning - Train: {len(train_data_cleaned)}, Test: {len(test_data_cleaned)}")
            
            final_train_comments = set(train_data_cleaned['Comment'].dropna().str.strip())
            final_test_comments = set(test_data_cleaned['Comment'].dropna().str.strip())
            final_duplicates = final_train_comments.intersection(final_test_comments)
            
            if len(final_duplicates) == 0:
                print("Data leakage successfully prevented")
            else:
                print(f"Warning: {len(final_duplicates)} duplicates remain")
            
            train_data = train_data_cleaned
            test_data = test_data_cleaned
        else:
            print("No duplicate comments found")
            
            train_internal_duplicates = train_data.duplicated(subset=['Comment'], keep='first').sum()
            test_internal_duplicates = test_data.duplicated(subset=['Comment'], keep='first').sum()
            
            if train_internal_duplicates > 0 or test_internal_duplicates > 0:
                if train_internal_duplicates > 0:
                    train_data = train_data.drop_duplicates(subset=['Comment'], keep='first').reset_index(drop=True)
                    if 'Index' in train_data.columns:
                        train_data['Index'] = range(1, len(train_data) + 1)
                
                if test_internal_duplicates > 0:
                    test_data = test_data.drop_duplicates(subset=['Comment'], keep='first').reset_index(drop=True)
                    if 'Index' in test_data.columns:
                        test_data['Index'] = range(1, len(test_data) + 1)
                
                print(f"Removed internal duplicates - Train: {len(train_data)}, Test: {len(test_data)}")
        
        train_authors = set(train_data['Author'].dropna())
        test_authors = set(test_data['Author'].dropna())
        author_overlap = len(train_authors.intersection(test_authors))
        
        if author_overlap > 100:
            print(f"High author overlap: {author_overlap} common authors")
        
        remaining_duplicates = len(set(train_data['Comment'].dropna().str.strip()).intersection(
                                set(test_data['Comment'].dropna().str.strip())))
        
        if remaining_duplicates == 0 and author_overlap < 100:
            print("Clean datasets ready for training")
        elif remaining_duplicates > 0:
            print(f"Warning: {remaining_duplicates} duplicate comments still exist")
        
        return train_data, test_data
    
    def create_proper_train_test_split(self, combined_data):
        print("Creating proper train/test split...")
        
        combined_clean = combined_data.drop_duplicates(subset=['Comment'], keep='first')
        print(f"Removed {len(combined_data) - len(combined_clean)} duplicates")
        
        X = combined_clean['Comment'].fillna('')
        y = combined_clean['Rating']
        
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, combined_clean.index, 
            test_size=0.25, 
            random_state=42, 
            stratify=y
        )
        
        train_data = combined_clean.loc[idx_train].reset_index(drop=True)
        test_data = combined_clean.loc[idx_test].reset_index(drop=True)
        
        print(f"Train: {len(train_data)}, Test: {len(test_data)} samples")
        
        train_comments = set(train_data['Comment'].dropna())
        test_comments = set(test_data['Comment'].dropna())
        overlap = len(train_comments.intersection(test_comments))
        print(f"Comment overlap: {overlap} (should be 0)")
        
        return train_data, test_data
    
    def preprocess_text(self, text):
        if pd.isna(text):
            return ""
        text = str(text).lower().strip()
        text = re.sub(r'[^\w\sáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text
    
    def calculate_sentiment_score(self, text):
        text = self.preprocess_text(text)
        words = text.split()
        
        positive_count = 0
        negative_count = 0
        
        for i, word in enumerate(words):
            if word in self.positive_words:
                weight = 1
                if i > 0 and words[i-1] in self.intensifiers:
                    weight = 1.5  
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
                    weight = 1.5  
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
            
        sentiment_score = (positive_count - negative_count) / total_sentiment_words
        return sentiment_score * 0.6
    
    def create_sentiment_features(self, data):
        features = []
        for _, row in data.iterrows():
            comment = str(row['Comment']).lower()
            
            sentiment_score = self.calculate_sentiment_score(comment)
            
            words = comment.split()
            word_count = len(words)
            char_count = len(comment)
            
            positive_word_count = sum(1 for word in words if word in self.positive_words)
            negative_word_count = sum(1 for word in words if word in self.negative_words)
            
            positive_ratio = positive_word_count / (word_count + 1)
            negative_ratio = negative_word_count / (word_count + 1)
            
            exclamation_count = min(comment.count('!'), 3)
            question_count = min(comment.count('?'), 3)
            
            feature_vector = [
                sentiment_score,
                np.log1p(word_count) / 5,  
                positive_ratio,
                negative_ratio,
                exclamation_count / 10,  
                question_count / 10       
            ]
            features.append(feature_vector)
        
        return np.array(features)
    
    def create_features(self, train_data, test_data):
        print("Creating features...")
        
        train_comments = train_data['Comment'].apply(self.preprocess_text)
        test_comments = test_data['Comment'].apply(self.preprocess_text)
        
        self.vectorizer = TfidfVectorizer(
            max_features=300,         
            min_df=3,              
            max_df=0.7,             
            ngram_range=(1, 2),   
            lowercase=True,
            sublinear_tf=True,      
            stop_words=None,
            analyzer='word',        
            token_pattern=r'\b\w+\b'  
        )
        
        X_train_tfidf = self.vectorizer.fit_transform(train_comments)
        X_test_tfidf = self.vectorizer.transform(test_comments)
        
        X_train_dense = X_train_tfidf.toarray()
        X_test_dense = X_test_tfidf.toarray()
        
        sentiment_features_train = self.create_sentiment_features(train_data)
        sentiment_features_test = self.create_sentiment_features(test_data)
        
        X_train = np.hstack([X_train_dense, sentiment_features_train])
        X_test = np.hstack([X_test_dense, sentiment_features_test])
        
        y_train = train_data['Rating'].values
        y_test = test_data['Rating'].values
        
        print(f"Feature matrix: {X_train.shape} (TF-IDF: {X_train_dense.shape[1]}, Sentiment: {sentiment_features_train.shape[1]})")
        
        return X_train, X_test, y_train, y_test

    def train_models(self, X_train, y_train):
        print("Training models...")
        
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        sample_weights = compute_sample_weight('balanced', y_train_split)
        
        model_configs = {
            'Ridge': {
                'model': Ridge(),
                'params': {
                    'alpha': [50.0, 100.0, 200.0, 500.0, 1000.0],  
                    'solver': ['auto']
                },
                'use_weights': False
            },
            'RandomForest': {
                'model': RandomForestRegressor(random_state=42),
                'params': {
                    'n_estimators': [30, 50, 100],         
                    'max_depth': [3, 5, 7],               
                    'min_samples_split': [20, 50, 100],  
                    'min_samples_leaf': [10, 20, 30],    
                    'max_features': [0.3, 0.5, 'sqrt']   
                },
                'use_weights': True
            },
            'GradientBoosting': {
                'model': GradientBoostingRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 150],       
                    'max_depth': [3, 4, 5],               
                    'learning_rate': [0.05, 0.08, 0.1],   
                    'subsample': [0.8, 0.85, 0.9],        
                    'max_features': [0.6, 0.8, 'sqrt'],   
                    'min_samples_split': [10, 20, 30],    
                    'min_samples_leaf': [5, 10, 15],      
                    'validation_fraction': [0.1],          
                    'n_iter_no_change': [10],              
                    'tol': [1e-4]                          
                },
                'use_weights': False
            }
        }
        
        for name, config in model_configs.items():
            print(f"Training {name}...")
            cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=cv_strategy,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=0
            )
            
            if config['use_weights']:
                try:
                    grid_search.fit(X_train_split, y_train_split, sample_weight=sample_weights)
                except:
                    grid_search.fit(X_train_split, y_train_split)
            else:
                grid_search.fit(X_train_split, y_train_split)
            
            best_model = grid_search.best_estimator_
            
            val_predictions = best_model.predict(X_val_split)
            val_r2 = r2_score(y_val_split, val_predictions)
            val_rmse = np.sqrt(mean_squared_error(y_val_split, val_predictions))
            
            cv_scores = cross_val_score(
                best_model, X_train, y_train, 
                cv=3,
                scoring='r2'
            )
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            self.models[name] = {
                'model': best_model,
                'best_params': grid_search.best_params_,
                'val_r2': val_r2,
                'val_rmse': val_rmse,
                'cv_r2_mean': cv_mean,
                'cv_r2_std': cv_std
            }
            
            overfitting_score = abs(val_r2 - cv_mean)
            
            print(f"  Validation R²: {val_r2:.4f}, CV R²: {cv_mean:.4f} ± {cv_std:.4f}")
            
            if name == 'GradientBoosting':
                n_estimators = best_model.n_estimators
                max_depth = best_model.max_depth
                learning_rate = best_model.learning_rate
                
                if n_estimators > 100 and learning_rate > 0.08:
                    print(f"  Warning: High learning rate with many estimators")
                if max_depth > 4 and n_estimators > 100:
                    print(f"  Warning: Deep trees with many estimators")
                    
                if hasattr(best_model, 'n_estimators_'):
                    actual_estimators = best_model.n_estimators_
                    if actual_estimators < n_estimators:
                        print(f"  Early stopping: {actual_estimators}/{n_estimators} estimators")
            
            if overfitting_score > 0.15:
                print(f"  High overfitting risk!")
            elif overfitting_score > 0.08:
                print(f"  Moderate overfitting risk")
            
            if cv_mean > self.best_score:
                self.best_score = cv_mean
                self.best_model = best_model
                self.best_model_name = name
    
    def evaluate_with_generalization_focus(self, X_test, y_test):
        print("Evaluating models...")
        
        results = []
        
        for name, model_info in self.models.items():
            model = model_info['model']
            
            y_pred = model.predict(X_test)
            y_pred_clipped = np.clip(y_pred, 1, 5)
            
            test_r2 = r2_score(y_test, y_pred_clipped)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_clipped))
            test_mae = mean_absolute_error(y_test, y_pred_clipped)
            
            val_r2 = model_info['val_r2']
            cv_mean = model_info['cv_r2_mean']
            cv_std = model_info['cv_r2_std']
            
            val_test_gap = abs(val_r2 - test_r2)
            cv_test_gap = abs(cv_mean - test_r2)
            
            generalization_penalty = val_test_gap + cv_test_gap + cv_std
            adjusted_score = test_r2 - generalization_penalty * 0.5
            
            results.append({
                'Model': name,
                'Test_R2': test_r2,
                'Test_RMSE': test_rmse,
                'Test_MAE': test_mae,
                'CV_R2_Mean': cv_mean,
                'CV_R2_Std': cv_std,
                'Val_Test_Gap': val_test_gap,
                'CV_Test_Gap': cv_test_gap,
                'Generalization_Penalty': generalization_penalty,
                'Adjusted_Score': adjusted_score,
                'Predictions': y_pred_clipped
            })
            
            print(f"{name}: Test R²={test_r2:.4f}, Adjusted Score={adjusted_score:.4f}")
            
            if name == 'GradientBoosting':
                if hasattr(model, 'feature_importances_'):
                    feature_importance_sum = np.sum(model.feature_importances_[-6:])
                    print(f"  Sentiment features importance: {feature_importance_sum:.3f}")
        
        results_df = pd.DataFrame(results)
        
        best_idx = results_df['Adjusted_Score'].idxmax()
        best_model_info = results_df.iloc[best_idx]
        
        print(f"Best model: {best_model_info['Model']} (Adjusted Score: {best_model_info['Adjusted_Score']:.4f})")
        
        return results_df, best_model_info
    
    def save_results(self, results_df, best_model_info, test_data):
        os.makedirs('excepted_result', exist_ok=True)
        
        results_summary = results_df[[
            'Model', 'Test_R2', 'Test_RMSE', 'Test_MAE', 
            'CV_R2_Mean', 'CV_R2_Std', 'Val_Test_Gap', 
            'Generalization_Penalty', 'Adjusted_Score'
        ]].copy()
        results_summary.to_csv('excepted_result/model_comparison.csv', index=False)
        
        best_model_name = best_model_info['Model']
        best_model = self.models[best_model_name]['model']
        
        joblib.dump(best_model, 'excepted_result/best_model.pkl')
        joblib.dump(self.vectorizer, 'excepted_result/vectorizer.pkl')
        
        predictions_df = test_data.copy()
        predictions_df['Predicted_Rating'] = best_model_info['Predictions']
        predictions_df['Actual_Rating'] = test_data['Rating']
        predictions_df['Prediction_Error'] = predictions_df['Actual_Rating'] - predictions_df['Predicted_Rating']
        predictions_df['Absolute_Error'] = abs(predictions_df['Prediction_Error'])
        
        predictions_df.to_csv('excepted_result/detailed_predictions.csv', index=False)
        
        print("Results saved to 'excepted_result/' folder")
        
        return predictions_df
    
    def create_feature(self, results_df, predictions_df, best_model_info):
        plt.style.use('default')
        fig = plt.figure(figsize=(18, 12))
        
        plt.subplot(3, 3, 1)
        models = results_df['Model']
        test_r2 = results_df['Test_R2']
        cv_r2 = results_df['CV_R2_Mean']
        
        x = np.arange(len(models))
        width = 0.35
        
        plt.bar(x - width/2, test_r2, width, label='Test R²', alpha=0.8)
        plt.bar(x + width/2, cv_r2, width, label='CV R²', alpha=0.8)
        
        plt.xlabel('Models')
        plt.ylabel('R² Score')
        plt.title('Test vs CV R² - Generalization Check', fontweight='bold')
        plt.xticks(x, models, rotation=45)
        plt.legend()
        plt.grid(axis='y', alpha=0.3)
        
        plt.subplot(3, 3, 2)
        penalties = results_df['Generalization_Penalty']
        colors = ['green' if p < 0.1 else 'orange' if p < 0.2 else 'red' for p in penalties]
        
        bars = plt.bar(models, penalties, color=colors, alpha=0.7)
        plt.xlabel('Models')
        plt.ylabel('Generalization Penalty')
        plt.title('Generalization Penalty (Lower = Better)', fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        plt.axhline(y=0.1, color='orange', linestyle='--', alpha=0.7, label='Moderate')
        plt.axhline(y=0.2, color='red', linestyle='--', alpha=0.7, label='Poor')
        plt.legend()
        
        plt.subplot(3, 3, 3)
        adjusted_scores = results_df['Adjusted_Score']
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(adjusted_scores)))
        
        bars = plt.bar(models, adjusted_scores, color=colors)
        plt.xlabel('Models')
        plt.ylabel('Adjusted Score')
        plt.title('Adjusted Score (Performance - Penalty)', fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        best_idx = results_df['Adjusted_Score'].idxmax()
        bars[best_idx].set_edgecolor('red')
        bars[best_idx].set_linewidth(3)
        
        plt.subplot(3, 3, 4)
        actual = predictions_df['Actual_Rating']
        predicted = predictions_df['Predicted_Rating']
        
        plt.scatter(actual, predicted, alpha=0.6, s=30)
        plt.plot([1, 5], [1, 5], 'r--', lw=2, label='Perfect Prediction')
        plt.xlabel('Actual Rating')
        plt.ylabel('Predicted Rating')
        plt.title(f'Actual vs Predicted\n{best_model_info["Model"]}', fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        r2_score_plot = best_model_info['Test_R2']
        plt.text(0.05, 0.95, f'R² = {r2_score_plot:.3f}', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.subplot(3, 3, 5)
        residuals = predictions_df['Prediction_Error']
        plt.scatter(predicted, residuals, alpha=0.6, s=30)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Rating')
        plt.ylabel('Residuals')
        plt.title('Residuals Plot', fontweight='bold')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(3, 3, 6)
        plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title('Error Distribution', fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        
        mean_error = np.mean(residuals)
        plt.axvline(mean_error, color='red', linestyle='--', label=f'Mean: {mean_error:.3f}')
        plt.legend()
        
        plt.subplot(3, 3, 7)
        cv_stds = results_df['CV_R2_Std']
        colors = ['green' if s < 0.05 else 'orange' if s < 0.1 else 'red' for s in cv_stds]
        
        plt.bar(models, cv_stds, color=colors, alpha=0.7)
        plt.xlabel('Models')
        plt.ylabel('CV Standard Deviation')
        plt.title('Model Consistency (Lower = Better)', fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        plt.subplot(3, 3, 8)
        best_model_name = best_model_info['Model']
        best_model = self.models[best_model_name]['model']
        
        if hasattr(best_model, 'feature_importances_'):
            importances = best_model.feature_importances_
            
            feature_names = []
            tfidf_features = self.vectorizer.get_feature_names_out()
            feature_names.extend(tfidf_features)
            
            sentiment_feature_names = [
                'sentiment_score', 'log_word_count', 'positive_ratio', 
                'negative_ratio', 'exclamation_ratio', 'question_ratio'
            ]
            feature_names.extend(sentiment_feature_names)
            
            top_indices = np.argsort(importances)[-10:]
            top_importances = importances[top_indices]
            top_feature_names = [feature_names[i] if i < len(feature_names) else f'Feature_{i}' 
                            for i in top_indices]
            
            display_names = []
            for name in top_feature_names:
                if len(name) > 15:
                    display_names.append(name[:12] + '...')
                else:
                    display_names.append(name)
            
            bars = plt.barh(range(len(top_indices)), top_importances, alpha=0.8)
            plt.yticks(range(len(top_indices)), display_names)
            plt.xlabel('Feature Importance')
            plt.title('Top 10 Feature Importance', fontweight='bold')
            plt.grid(axis='x', alpha=0.3)
            
            for i, (bar, name) in enumerate(zip(bars, top_feature_names)):
                if any(sentiment in name for sentiment in sentiment_feature_names):
                    bar.set_color('lightcoral')
                else:
                    bar.set_color('skyblue')
            
            for i, (bar, val) in enumerate(zip(bars, top_importances)):
                plt.text(bar.get_width() + max(top_importances) * 0.01, 
                        bar.get_y() + bar.get_height()/2, 
                        f'{val:.3f}', ha='left', va='center', fontsize=8)
            
            sentiment_patch = plt.Rectangle((0, 0), 1, 1, facecolor='lightcoral', alpha=0.8)
            tfidf_patch = plt.Rectangle((0, 0), 1, 1, facecolor='skyblue', alpha=0.8)
            plt.legend([sentiment_patch, tfidf_patch], 
                    ['Sentiment Features', 'TF-IDF Features'], 
                    loc='lower right', fontsize=8)
                            
        elif hasattr(best_model, 'coef_'):
            coef = np.abs(best_model.coef_)
            
            feature_names = []
            tfidf_features = self.vectorizer.get_feature_names_out()
            feature_names.extend(tfidf_features)
            sentiment_feature_names = [
                'sentiment_score', 'log_word_count', 'positive_ratio', 
                'negative_ratio', 'exclamation_ratio', 'question_ratio'
            ]
            feature_names.extend(sentiment_feature_names)
            
            top_indices = np.argsort(coef)[-10:]
            top_coef = coef[top_indices]
            top_feature_names = [feature_names[i] if i < len(feature_names) else f'Feature_{i}' 
                            for i in top_indices]
            
            display_names = []
            for name in top_feature_names:
                if len(name) > 15:
                    display_names.append(name[:12] + '...')
                else:
                    display_names.append(name)
            
            bars = plt.barh(range(len(top_indices)), top_coef, alpha=0.8)
            plt.yticks(range(len(top_indices)), display_names)
            plt.xlabel('|Coefficient|')
            plt.title('Top 10 Feature Coefficients', fontweight='bold')
            plt.grid(axis='x', alpha=0.3)
            
            for i, (bar, name) in enumerate(zip(bars, top_feature_names)):
                if any(sentiment in name for sentiment in sentiment_feature_names):
                    bar.set_color('lightcoral')
                else:
                    bar.set_color('skyblue')
            
            for i, (bar, val) in enumerate(zip(bars, top_coef)):
                plt.text(bar.get_width() + max(top_coef) * 0.01, 
                        bar.get_y() + bar.get_height()/2, 
                        f'{val:.3f}', ha='left', va='center', fontsize=8)
            
        else:
            plt.text(0.5, 0.5, 'Feature importance\nnot available',
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Feature Importance', fontweight='bold')
        
        plt.subplot(3, 3, 9)
        plt.axis('off')
        
        gb_info = ""
        if best_model_name == 'GradientBoosting':
            gb_model = self.models['GradientBoosting']['model']
            gb_info = f"""
        
         GRADIENT BOOSTING DETAILS:
        • N-estimators: {gb_model.n_estimators}
        • Max depth: {gb_model.max_depth}
        • Learning rate: {gb_model.learning_rate}
        • Subsample: {gb_model.subsample}
        • Max features: {gb_model.max_features}
        """
            if hasattr(gb_model, 'n_estimators_'):
                gb_info += f"\n    • Early stop at: {gb_model.n_estimators_}"
        
        summary_text = f"""
        MODEL SUMMARY
        
        Best Model: {best_model_info['Model']}
        
        Performance:
        • Test R²: {best_model_info['Test_R2']:.4f}
        • Test RMSE: {best_model_info['Test_RMSE']:.4f}
        • Test MAE: {best_model_info['Test_MAE']:.4f}
        
        Generalization:
        • CV R²: {best_model_info['CV_R2_Mean']:.4f} ± {best_model_info['CV_R2_Std']:.4f}
        • Val-Test Gap: {best_model_info['Val_Test_Gap']:.4f}
        • Penalty: {best_model_info['Generalization_Penalty']:.4f}
        • Adjusted Score: {best_model_info['Adjusted_Score']:.4f}
        
        Features:
        • TF-IDF features: {len(self.vectorizer.get_feature_names_out())}
        • Sentiment features: 6
        • Test Samples: {len(predictions_df)}{gb_info}
        """
        
        plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes,
                fontsize=8, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('excepted_result/comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        self.create_additional_plots(predictions_df, results_df)
    
    def create_additional_plots(self, predictions_df, results_df):
        plt.figure(figsize=(12, 5))  
        plt.subplot(1, 2, 1)  
        rating_comparison = pd.crosstab(predictions_df['Actual_Rating'], 
                                    pd.cut(predictions_df['Predicted_Rating'], 
                                        bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], 
                                        labels=[1, 2, 3, 4, 5]))
        
        sns.heatmap(rating_comparison, annot=True, fmt='d', cmap='Blues', 
                cbar_kws={'label': 'Count'})
        plt.title('Actual vs Predicted Rating Heatmap', fontweight='bold')
        plt.xlabel('Predicted Rating')
        plt.ylabel('Actual Rating')
        plt.subplot(1, 2, 2)  
        error_data = []
        rating_labels = []
        for rating in sorted(predictions_df['Actual_Rating'].unique()):
            errors = predictions_df[predictions_df['Actual_Rating'] == rating]['Prediction_Error']
            error_data.append(errors)
            rating_labels.append(f'Rating {rating}')
        
        plt.boxplot(error_data, labels=rating_labels)
        plt.title('Prediction Error Distribution by Actual Rating', fontweight='bold')
        plt.ylabel('Prediction Error')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig('excepted_result/additional_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def run_complete_analysis(self):
        train_data, test_data, separate_files = self.load_and_check_data()
        if train_data is None:
            print("Failed to load data.")
            return None, None
            
        if not separate_files or test_data is None:
            print("Creating proper train/test split from combined data...")
            combined_data = train_data
            train_data, test_data = self.create_proper_train_test_split(combined_data)
        
        X_train, X_test, y_train, y_test = self.create_features(train_data, test_data)
        
        self.train_models(X_train, y_train)
        
        results_df, best_model_info = self.evaluate_with_generalization_focus(X_test, y_test)
        
        predictions_df = self.save_results(results_df, best_model_info, test_data)
        
        self.create_feature(results_df, predictions_df, best_model_info)
        
        self.print_final_summary(results_df, best_model_info)
        
        return results_df, predictions_df
    
    def print_final_summary(self, results_df, best_model_info):
        print("\nAnalysis Complete!")
        print("="*40)
        
        print(f"Best model: {best_model_info['Model']}")
        print(f"Test R²: {best_model_info['Test_R2']:.4f}")
        print(f"Adjusted Score: {best_model_info['Adjusted_Score']:.4f}")
        
        if best_model_info['Model'] == 'GradientBoosting':
            gb_model = self.models['GradientBoosting']['model']
            print(f"GB details: {gb_model.n_estimators} estimators, depth {gb_model.max_depth}, lr {gb_model.learning_rate}")
            
            if hasattr(gb_model, 'feature_importances_'):
                n_tfidf = len(self.vectorizer.get_feature_names_out())
                sentiment_importance = np.sum(gb_model.feature_importances_[n_tfidf:])
                print(f"Sentiment features importance: {sentiment_importance:.3f}")
        
        penalty = best_model_info['Generalization_Penalty']
        if penalty < 0.1:
            quality = "Excellent"
        elif penalty < 0.2:
            quality = "Good"
        else:
            quality = "Poor"
        
        print(f"Generalization Quality: {quality}")
        
        print("\nAll Models:")
        display_cols = ['Model', 'Test_R2', 'CV_R2_Mean', 'Generalization_Penalty', 'Adjusted_Score']
        print(results_df[display_cols].round(4).to_string(index=False))
        
        print("\nOutput files saved to 'excepted_result/' folder")
        
        return True


def load_trained_model():
    try:
        model = joblib.load('excepted_result/best_model.pkl')
        vectorizer = joblib.load('excepted_result/vectorizer.pkl')
        print("Model loaded successfully")
        return model, vectorizer
    except FileNotFoundError:
        print("Model files not found. Run training first.")
        return None, None

def predict_rating(comment, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        model, vectorizer = load_trained_model()
        if model is None:
            return None
    processed_comment = str(comment).lower().strip()
    processed_comment = re.sub(r'[^\w\sáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]', ' ', processed_comment)
    processed_comment = re.sub(r'\s+', ' ', processed_comment)
    
    comment_vector = vectorizer.transform([processed_comment])
    predicted_rating = model.predict(comment_vector)[0]
    predicted_rating = np.clip(predicted_rating, 1, 5)
    return predicted_rating

if __name__ == "__main__":
    predictor = RatingPredictor()
    results, predictions = predictor.run_complete_analysis()