# URL 特征提取（32维）
import math
import re
from collections import Counter
from urllib.parse import parse_qs, urlparse


class URLFeatureExtractor:
    def __init__(self):
        self.feature_names = [
            "url_length",
            "has_ip",
            "has_at_symbol",
            "double_slash_redirecting",
            "prefix_suffix",
            "subdomain_count",
            "ssl_state",
            "domain_age",
            "dns_record",
            "web_traffic",
            "page_rank",
            "google_index",
            "links_pointing",
            "statistical_report",
            "url_depth",
            "has_https",
            "shortening_service",
            "abnormal_url",
            "iframe",
            "mouse_over",
            "right_click",
            "popup_window",
            "submit_to_email",
            "redirect",
            "on_mouseover",
            "status_bar_customization",
            "disable_right_click",
            "using_popup",
            "favicon",
            "port",
            "url_entropy",
            "ssl_time_mismatch",
        ]

        self.shortener_services = {
            "bit.ly",
            "tinyurl.com",
            "t.co",
            "goo.gl",
            "ow.ly",
            "is.gd",
            "buff.ly",
            "cutt.ly",
            "rebrand.ly",
        }

        self.trusted_domains = {
            "google.com",
            "microsoft.com",
            "apple.com",
            "amazon.com",
            "github.com",
            "wikipedia.org",
            "bankofamerica.com",
            "chase.com",
            "paypal.com",
            "icloud.com",
            "qq.com",
            "taobao.com",
            "tmall.com",
            "jd.com",
            "alipay.com",
            "bilibili.com",
            "weibo.com",
            "163.com",
            "sina.com.cn",
        }

        self.suspicious_keywords = {
            "login",
            "verify",
            "update",
            "security",
            "secure",
            "confirm",
            "account",
            "password",
            "signin",
            "unlock",
            "suspended",
            "billing",
            "payment",
            "recover",
            "otp",
            "token",
            "validate",
            "bank",
            "wallet",
            "auth",
            "refund",
        }

        self.blacklist_tokens = {
            "free-host",
            "000webhost",
            "duckdns",
            "hopto",
            "no-ip",
            "servehttp",
            "blogspot",
            "weebly",
            "tripod",
        }

    def extract(self, url):
        try:
            normalized = self._normalize_url(url)
            parsed = urlparse(normalized)
            domain = parsed.netloc.lower()
            path = parsed.path or ""
            query = parsed.query or ""
            full_text = f"{domain}{path}?{query}".lower()

            suspicious_hits = self._keyword_hits(full_text, self.suspicious_keywords)
            domain_root = self._root_domain(domain)
            subdomain_count = self._count_subdomains(domain)
            query_params = parse_qs(query)
            has_non_standard_port = self._has_non_standard_port(parsed)

            features = {
                "url_length": float(len(normalized)),
                "has_ip": float(self._is_ip_host(domain)),
                "has_at_symbol": float("@" in normalized),
                "double_slash_redirecting": float("//" in normalized.split("//", 1)[-1]),
                "prefix_suffix": float("-" in domain),
                "subdomain_count": float(subdomain_count),
                "ssl_state": float(parsed.scheme == "https"),
                "domain_age": float(self._domain_reputation_score(domain_root, suspicious_hits)),
                "dns_record": float(self._looks_like_valid_domain(domain)),
                "web_traffic": float(self._traffic_proxy_score(domain_root, suspicious_hits, subdomain_count)),
                "page_rank": float(self._pagerank_proxy_score(domain_root, suspicious_hits)),
                "google_index": float(self._google_index_proxy(domain_root, suspicious_hits)),
                "links_pointing": float(path.count("/") + path.count("=") + query.count("&")),
                "statistical_report": float(any(token in full_text for token in self.blacklist_tokens)),
                "url_depth": float(self._url_depth(path)),
                "has_https": float(parsed.scheme == "https"),
                "shortening_service": float(self._is_shortening_service(domain_root)),
                "abnormal_url": float(self._abnormal_url(parsed, domain)),
                "iframe": float("iframe" in full_text),
                "mouse_over": float("mouseover" in full_text),
                "right_click": float("rightclick" in full_text or "right-click" in full_text),
                "popup_window": float("popup" in full_text),
                "submit_to_email": float("mailto:" in normalized or "submit" in full_text and "email" in full_text),
                "redirect": float(any(k in query_params for k in ["redirect", "url", "next", "target"])),
                "on_mouseover": float("onmouseover" in full_text),
                "status_bar_customization": float("status" in full_text and "bar" in full_text),
                "disable_right_click": float("norightclick" in full_text or "disable-right-click" in full_text),
                "using_popup": float("window.open" in full_text or "popup" in full_text),
                "favicon": float("favicon" in full_text),
                "port": float(has_non_standard_port),
                "url_entropy": float(self._calculate_entropy(normalized)),
                "ssl_time_mismatch": float((parsed.scheme != "https") or suspicious_hits >= 2),
            }
        except Exception:
            features = {name: 0.0 for name in self.feature_names}

        return [float(features[name]) for name in self.feature_names]

    def extract_batch(self, urls):
        return [self.extract(url) for url in urls]

    def _normalize_url(self, url):
        text = (url or "").strip()
        if not text:
            return "http://invalid.local"
        if not re.match(r"^https?://", text, flags=re.I):
            return f"http://{text}"
        return text

    def _root_domain(self, domain):
        host = domain.split(":")[0]
        parts = [p for p in host.split(".") if p]
        if len(parts) >= 2:
            return f"{parts[-2]}.{parts[-1]}"
        return host

    def _is_ip_host(self, domain):
        host = domain.split(":")[0]
        return bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host))

    def _count_subdomains(self, domain):
        host = domain.split(":")[0]
        parts = [p for p in host.split(".") if p]
        return max(len(parts) - 2, 0)

    def _is_shortening_service(self, domain_root):
        return domain_root in self.shortener_services

    def _looks_like_valid_domain(self, domain):
        host = domain.split(":")[0]
        if self._is_ip_host(host):
            return False
        return bool(re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", host))

    def _domain_reputation_score(self, domain_root, suspicious_hits):
        if domain_root in self.trusted_domains:
            return 1.0
        return 0.2 if suspicious_hits >= 2 else 0.5

    def _traffic_proxy_score(self, domain_root, suspicious_hits, subdomain_count):
        if domain_root in self.trusted_domains:
            return 1.0
        penalty = min(0.7, suspicious_hits * 0.15 + subdomain_count * 0.08)
        return max(0.0, 0.7 - penalty)

    def _pagerank_proxy_score(self, domain_root, suspicious_hits):
        if domain_root in self.trusted_domains:
            return 1.0
        return max(0.0, 0.6 - suspicious_hits * 0.12)

    def _google_index_proxy(self, domain_root, suspicious_hits):
        if domain_root in self.trusted_domains:
            return 1.0
        return 0.0 if suspicious_hits >= 3 else 0.4

    def _abnormal_url(self, parsed, domain):
        if not domain:
            return True
        host = domain.split(":")[0]
        return parsed.scheme not in {"http", "https"} or ".." in host

    def _has_non_standard_port(self, parsed):
        if parsed.port is None:
            return False
        if parsed.scheme == "http":
            return parsed.port != 80
        if parsed.scheme == "https":
            return parsed.port != 443
        return True

    def _url_depth(self, path):
        return len([part for part in path.split("/") if part])

    def _keyword_hits(self, text, keywords):
        return sum(1 for kw in keywords if kw in text)

    def _calculate_entropy(self, text):
        if not text:
            return 0.0
        counter = Counter(text)
        length = len(text)
        return -sum((cnt / length) * math.log2(cnt / length) for cnt in counter.values())
