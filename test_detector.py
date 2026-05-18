# 快速测试检测器
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.detector import PhishingDetector
from config.config import MODEL_PATH

print("=" * 50)
print("测试钓鱼网站检测器")
print("=" * 50)

# 检查模型文件
print(f"\n1. 检查模型文件: {MODEL_PATH}")
if os.path.exists(MODEL_PATH):
    print("   ✅ 模型文件存在")
else:
    print("   ❌ 模型文件不存在")
    print("   请先运行: python scripts/train.py")
    sys.exit(1)

# 加载检测器
print("\n2. 加载检测器...")
try:
    detector = PhishingDetector()
    detector.load_model()
    print("   ✅ 检测器加载成功")
except Exception as e:
    print(f"   ❌ 加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 测试检测
print("\n3. 测试URL检测...")
test_urls = [
    "https://www.google.com",
    "http://192.168.1.1/login",
    "https://bit.ly/abc123"
]

for url in test_urls:
    print(f"\n   测试URL: {url}")
    try:
        result = detector.detect_single(url)
        print(f"   - 概率: {result['probability']:.2%}")
        print(f"   - 等级: {result['risk_level']}")
        print(f"   - 结论: {result['conclusion']}")
        print(f"   ✅ 检测成功")
    except Exception as e:
        print(f"   ❌ 检测失败: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 50)
print("测试完成！")
print("=" * 50)
