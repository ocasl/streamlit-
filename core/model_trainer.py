# XGBoost 模型训练
import xgboost as xgb
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef

class XGBoostTrainer:
    def __init__(self, params=None):
        from config.config import XGBOOST_PARAMS, MODEL_PATH, FEATURE_NAMES_PATH
        self.params = params or XGBOOST_PARAMS
        self.model = None
        self.feature_names = None
        self.MODEL_PATH = MODEL_PATH
        self.FEATURE_NAMES_PATH = FEATURE_NAMES_PATH
    
    def train(self, X, y, feature_names=None):
        print("开始训练 XGBoost 模型...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        self.model = xgb.XGBClassifier(**self.params)
        self.feature_names = feature_names
        self.model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=True)
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1': f1_score(y_test, y_pred),
            'AUC': roc_auc_score(y_test, y_pred_proba),
            'MCC': matthews_corrcoef(y_test, y_pred)
        }
        
        print("\n训练完成！模型性能：")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
        
        return metrics
    
    def cross_validate(self, X, y, cv=5):
        print(f"执行 {cv} 折交叉验证...")
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='roc_auc')
        print(f"交叉验证 AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")
        return scores
    
    def predict(self, X):
        if self.model is None:
            raise ValueError("模型未训练")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        if self.model is None:
            raise ValueError("模型未训练")
        return self.model.predict_proba(X)[:, 1]
    
    def save(self, model_path=None):
        model_path = model_path or self.MODEL_PATH
        self.model.save_model(model_path)
        if self.feature_names:
            with open(self.FEATURE_NAMES_PATH, 'w', encoding='utf-8') as f:
                f.write('\n'.join(self.feature_names))
        print(f"模型已保存: {model_path}")
    
    def load(self, model_path=None):
        model_path = model_path or self.MODEL_PATH
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)
        try:
            with open(self.FEATURE_NAMES_PATH, 'r', encoding='utf-8') as f:
                self.feature_names = [line.strip() for line in f]
        except:
            pass
        print(f"模型已加载: {model_path}")
