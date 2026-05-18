# SHAP 可解释性分析
import shap
import numpy as np

class SHAPExplainer:
    def __init__(self, model, feature_names=None):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
    
    def initialize(self):
        print("初始化 SHAP 解释器...")
        self.explainer = shap.TreeExplainer(self.model)
        print("SHAP 解释器初始化完成")
    
    def explain_instance(self, X):
        if self.explainer is None:
            self.initialize()
        return self.explainer.shap_values(X)
    
    def get_top_features(self, shap_values_single, top_k=5):
        abs_shap = np.abs(shap_values_single)
        indices = np.argsort(abs_shap)[::-1][:top_k]
        
        features = []
        for idx in indices:
            feature_name = self.feature_names[idx] if self.feature_names else f"Feature_{idx}"
            features.append({
                'name': feature_name,
                'shap_value': float(shap_values_single[idx]),
                'contribution': '推高风险' if shap_values_single[idx] > 0 else '降低风险'
            })
        return features
