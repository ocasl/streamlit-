# 检测服务
import numpy as np
import pandas as pd
from datetime import datetime
import json
import os
from core.feature_extractor import URLFeatureExtractor
from core.model_trainer import XGBoostTrainer
from core.shap_explainer import SHAPExplainer
from config.config import MODEL_PATH, RISK_THRESHOLDS, HISTORY_DIR

class PhishingDetector:
    def __init__(self):
        self.feature_extractor = URLFeatureExtractor()
        self.model = XGBoostTrainer()
        self.shap_explainer = None
        self.is_loaded = False
    
    def load_model(self, model_path=None):
        model_path = model_path or MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        self.model.load(model_path)
        self.shap_explainer = SHAPExplainer(self.model.model, self.feature_extractor.feature_names)
        self.shap_explainer.initialize()
        self.is_loaded = True
        print("检测器加载完成")
    
    def detect_single(self, url):
        if not self.is_loaded:
            raise ValueError("模型未加载")
        
        features = self.feature_extractor.extract(url)
        X = np.array([features])
        
        prob = self.model.predict_proba(X)[0]
        label = int(self.model.predict(X)[0])
        risk_level = self._get_risk_level(prob)
        
        shap_values = self.shap_explainer.explain_instance(X)[0]
        top_features = self.shap_explainer.get_top_features(shap_values, top_k=5)
        
        result = {
            'url': url,
            'probability': float(prob),
            'label': label,
            'risk_level': risk_level,
            'conclusion': '钓鱼网站' if label == 1 else '合法网站',
            'top_features': top_features,
            'shap_values': shap_values.tolist(),
            'features': features,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self._save_history(result)
        return result
    
    def _get_risk_level(self, prob):
        if prob < RISK_THRESHOLDS['low']:
            return '低危'
        elif prob < RISK_THRESHOLDS['high']:
            return '中危'
        else:
            return '高危'
    
    def _save_history(self, result):
        history_file = os.path.join(HISTORY_DIR, 'detection_history.jsonl')
        with open(history_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
    
    def load_history(self, limit=100):
        history_file = os.path.join(HISTORY_DIR, 'detection_history.jsonl')
        if not os.path.exists(history_file):
            return []
        
        history = []
        with open(history_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines[-limit:]:
                try:
                    history.append(json.loads(line))
                except:
                    pass
        return history[::-1]
    
    def export_results(self, results, format='csv', output_path=None):
        if format == 'csv':
            df = pd.DataFrame([{
                'URL': r['url'],
                '钓鱼概率': f"{r['probability']:.2%}",
                '风险等级': r['risk_level'],
                '检测结果': r['conclusion'],
                '检测时间': r['timestamp']
            } for r in results if 'error' not in r])
            
            output_path = output_path or os.path.join(HISTORY_DIR, f'results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
            return output_path
        return None
