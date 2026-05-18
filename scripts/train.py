# 模型训练脚本
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import DATA_DIR, MODEL_PATH
from core.feature_extractor import URLFeatureExtractor
from core.model_trainer import XGBoostTrainer
from scripts.build_dataset import build_dataset


def ensure_dataset(data_path: str, rebuild: bool = False, samples: int = 8000):
    if rebuild or (not os.path.exists(data_path)):
        print("构建可学习数据集...")
        corpus_path = os.path.join(DATA_DIR, "url_corpus.csv")
        benign_file = os.path.join(DATA_DIR, "benign_urls.txt")
        phishing_file = os.path.join(DATA_DIR, "phishing_urls.txt")
        build_dataset(
            output_path=data_path,
            corpus_path=corpus_path,
            n_samples=samples,
            benign_file=benign_file,
            phishing_file=phishing_file,
            seed=42,
        )


def load_dataset(rebuild: bool = False, samples: int = 8000):
    data_path = os.path.join(DATA_DIR, "phishing_dataset.csv")
    ensure_dataset(data_path, rebuild=rebuild, samples=samples)

    df = pd.read_csv(data_path)
    if "label" not in df.columns:
        raise ValueError("数据集必须包含 label 列")

    extractor = URLFeatureExtractor()
    feature_names = extractor.feature_names

    # 对齐32维特征列，缺失列补0
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_names].values
    y = df["label"].values

    print(f"数据集: {X.shape[0]} 样本, {X.shape[1]} 特征")
    print(f"钓鱼: {(y==1).sum()}, 合法: {(y==0).sum()}")
    return X, y, feature_names


def main():
    parser = argparse.ArgumentParser(description="Train XGBoost phishing detector")
    parser.add_argument("--rebuild-data", action="store_true", help="Rebuild dataset before training")
    parser.add_argument("--samples", type=int, default=8000, help="Dataset samples when rebuilding")
    args = parser.parse_args()

    print("=" * 50)
    print("钓鱼网站检测模型训练")
    print("=" * 50)

    X, y, feature_names = load_dataset(rebuild=args.rebuild_data, samples=args.samples)
    trainer = XGBoostTrainer()

    print("\n开始训练...")
    trainer.train(X, y, feature_names)

    print("\n交叉验证...")
    trainer.cross_validate(X, y, cv=5)

    print("\n保存模型...")
    trainer.save()

    print("\n" + "=" * 50)
    print("训练完成！")
    print(f"模型已保存: {MODEL_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    main()
