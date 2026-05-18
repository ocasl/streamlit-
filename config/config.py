# 系统配置
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
HISTORY_DIR = os.path.join(BASE_DIR, 'history')

MODEL_PATH = os.path.join(MODEL_DIR, 'xgboost_model.json')
FEATURE_NAMES_PATH = os.path.join(MODEL_DIR, 'feature_names.txt')

XGBOOST_PARAMS = {
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'scale_pos_weight': 1,
    'random_state': 42
}

RISK_THRESHOLDS = {
    'low': 0.3,
    'medium': 0.7,
    'high': 0.7
}

for dir_path in [DATA_DIR, MODEL_DIR, HISTORY_DIR]:
    os.makedirs(dir_path, exist_ok=True)
