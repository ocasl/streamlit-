# 基于 XGBoost+SHAP 的钓鱼网站检测系统

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 训练模型
python scripts/train.py

# 3. 启动系统
streamlit run app.py
```

或直接运行：`run.bat`

## 项目结构

```
phishing_detector/
├── app.py                  # Streamlit 主界面
├── requirements.txt        # 依赖包
├── run.bat                 # 启动脚本
├── config/                 # 配置文件
│   └── config.py
├── core/                   # 核心模块
│   ├── feature_extractor.py
│   ├── model_trainer.py
│   ├── shap_explainer.py
│   └── detector.py
├── scripts/                # 脚本
│   └── train.py
├── data/                   # 数据集
├── models/                 # 模型文件
└── history/                # 历史记录
```
