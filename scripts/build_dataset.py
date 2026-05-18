# 构建可学习的 URL 数据集（含真实URL文件接入能力）
import argparse
import os
import random
import sys
from typing import List, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.feature_extractor import URLFeatureExtractor
from config.config import DATA_DIR


BENIGN_DOMAINS = [
    "google.com", "github.com", "microsoft.com", "apple.com", "amazon.com", "wikipedia.org",
    "stackoverflow.com", "openai.com", "qq.com", "taobao.com", "tmall.com", "jd.com",
    "alipay.com", "bilibili.com", "weibo.com", "163.com", "sina.com.cn", "chinadaily.com.cn",
]

BENIGN_PATHS = [
    "", "products", "about", "account/profile", "docs", "help/contact", "blog/latest",
    "search", "news", "support/tickets", "store/cart", "user/settings",
]

BENIGN_QUERY = [
    "", "ref=home", "lang=zh-CN", "page=1", "utm_source=organic", "tab=overview",
]

PHISH_BRANDS = [
    "paypal", "appleid", "microsoft", "amazon", "chase", "bankofamerica", "alipay", "wechat", "github",
]

PHISH_WORDS = [
    "verify", "secure", "login", "update", "confirm", "unlock", "billing", "recover", "auth", "account",
]

SHORTENERS = ["bit.ly", "tinyurl.com", "cutt.ly", "ow.ly", "is.gd"]


def _ensure_http(url: str) -> str:
    if url.startswith(("http://", "https://")):
        return url
    return f"http://{url}"


def _read_url_file(path: str) -> List[str]:
    if not path or not os.path.exists(path):
        return []
    urls = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            urls.append(_ensure_http(line))
    return urls


def _gen_benign_url() -> str:
    scheme = "https" if random.random() < 0.9 else "http"
    sub = random.choice(["", "www.", "docs.", "help.", "shop.", "mail."])
    domain = random.choice(BENIGN_DOMAINS)
    path = random.choice(BENIGN_PATHS)
    query = random.choice(BENIGN_QUERY)

    base = f"{scheme}://{sub}{domain}"
    if path:
        base += f"/{path}"
    if query:
        base += f"?{query}"
    return base


def _gen_ip_host() -> str:
    return ".".join(str(random.randint(10, 239)) for _ in range(4))


def _gen_phish_url() -> str:
    pattern = random.choice(["typo", "ip", "subdomain", "shortener", "at_symbol"])
    brand = random.choice(PHISH_BRANDS)
    word = random.choice(PHISH_WORDS)
    token = random.choice(["session", "token", "security", "verify", "auth", "billing"])

    if pattern == "typo":
        domain = f"{brand}-{word}-secure.com"
        return f"http://{domain}/signin/{token}/update-account?confirm=true"

    if pattern == "ip":
        ip = _gen_ip_host()
        return f"http://{ip}/login/{brand}/verify?session={random.randint(1000,9999)}"

    if pattern == "subdomain":
        domain = f"{brand}.secure.{word}.account-check.net"
        return f"https://{domain}/webscr/cmd/login?redirect=auth"

    if pattern == "shortener":
        short = random.choice(SHORTENERS)
        return f"https://{short}/{brand}-{word}-{random.randint(100,999)}"

    # at_symbol
    return f"http://{brand}.com@{word}-auth-security.net/confirm/login"


def _gen_hard_benign_url() -> str:
    brand = random.choice(PHISH_BRANDS)
    word = random.choice(PHISH_WORDS)
    domain = random.choice(BENIGN_DOMAINS)
    return f"https://www.{domain}/account/{word}?ref={brand}&page={random.randint(1,5)}"


def _gen_hard_phish_url() -> str:
    brand = random.choice(PHISH_BRANDS)
    tld = random.choice(["com", "net", "org"])
    domain = f"{brand}{random.randint(100,999)}.{tld}"
    return f"https://{domain}/home"


def build_dataset(
    output_path: str,
    corpus_path: str,
    n_samples: int = 8000,
    benign_file: str = "",
    phishing_file: str = "",
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    random.seed(seed)

    benign_urls = _read_url_file(benign_file)
    phishing_urls = _read_url_file(phishing_file)

    target_each = max(n_samples // 2, 1000)

    if len(benign_urls) < target_each:
        benign_urls.extend(_gen_benign_url() for _ in range(target_each - len(benign_urls)))
    if len(phishing_urls) < target_each:
        phishing_urls.extend(_gen_phish_url() for _ in range(target_each - len(phishing_urls)))

    benign_urls = benign_urls[:target_each]
    phishing_urls = phishing_urls[:target_each]

    # 注入困难样本，避免过于理想化的可分性
    hard_ratio = 0.38
    hard_n = int(target_each * hard_ratio)
    for i in range(hard_n):
        benign_urls[i] = _gen_hard_benign_url()
        phishing_urls[i] = _gen_hard_phish_url()

    corpus = pd.DataFrame(
        {
            "url": benign_urls + phishing_urls,
            "label": [0] * len(benign_urls) + [1] * len(phishing_urls),
            "source": ["benign"] * len(benign_urls) + ["phishing"] * len(phishing_urls),
        }
    )

    # 注入少量标签噪声，模拟真实标注误差与边界样本
    noise_ratio = 0.08
    noise_n = int(len(corpus) * noise_ratio)
    noisy_idx = random.sample(range(len(corpus)), noise_n)
    corpus.loc[noisy_idx, "label"] = 1 - corpus.loc[noisy_idx, "label"]

    extractor = URLFeatureExtractor()
    feature_rows = extractor.extract_batch(corpus["url"].tolist())

    feature_df = pd.DataFrame(feature_rows, columns=extractor.feature_names)
    feature_df["label"] = corpus["label"].values

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    feature_df.to_csv(output_path, index=False)
    corpus.to_csv(corpus_path, index=False, encoding="utf-8-sig")

    return feature_df, corpus


def main():
    parser = argparse.ArgumentParser(description="Build phishing dataset from URL corpus")
    parser.add_argument("--samples", type=int, default=8000, help="Total samples to build")
    parser.add_argument("--output", type=str, default=os.path.join(DATA_DIR, "phishing_dataset.csv"))
    parser.add_argument("--corpus", type=str, default=os.path.join(DATA_DIR, "url_corpus.csv"))
    parser.add_argument("--benign-file", type=str, default=os.path.join(DATA_DIR, "benign_urls.txt"))
    parser.add_argument("--phishing-file", type=str, default=os.path.join(DATA_DIR, "phishing_urls.txt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    feature_df, corpus = build_dataset(
        output_path=args.output,
        corpus_path=args.corpus,
        n_samples=args.samples,
        benign_file=args.benign_file,
        phishing_file=args.phishing_file,
        seed=args.seed,
    )

    print(f"dataset saved: {args.output}")
    print(f"corpus saved: {args.corpus}")
    print(f"shape: {feature_df.shape}")
    print(f"label distribution: {feature_df['label'].value_counts().to_dict()}")
    print(f"raw url corpus size: {len(corpus)}")


if __name__ == "__main__":
    main()
