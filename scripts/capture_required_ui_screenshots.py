from pathlib import Path
import shutil
import subprocess
import sys
import time

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright


BASE = Path(__file__).resolve().parents[2]
PROJECT = BASE / "phishing_detector"
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
BROWSER = CHROME if CHROME.exists() else EDGE

TEST_URL = "http://secure-paypal-login.verify-account.ru/login.php"
BATCH_FILE = PROJECT / "data" / "_screenshot_batch_urls.csv"


def wait_for_streamlit(page, url: str):
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_selector("div[data-testid='stApp']", timeout=90000)
    page.add_style_tag(
        content="""
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"] {
            display: none !important;
            visibility: hidden !important;
        }
        """
    )
    page.wait_for_timeout(3500)


def click_sidebar(page, text: str):
    page.get_by_text(text, exact=True).click()
    page.wait_for_timeout(1500)


def click_first_button(page, text: str):
    page.locator("button").filter(has_text=text).first.click()


def screenshot(page, filename: str):
    # Let Streamlit finish chart/table layout before capturing.
    page.wait_for_timeout(1200)
    page.screenshot(path=str(OUT / filename), full_page=False)
    print(f"已保存: {OUT / filename}")


def fill_url_and_detect(page, url: str):
    page.get_by_label("请输入待检测 URL").fill(url)
    click_first_button(page, "开始检测")
    page.wait_for_selector("text=检测结果", timeout=90000)
    page.wait_for_timeout(2500)


def main():
    if not BROWSER.exists():
        raise FileNotFoundError("未找到 Chrome 或 Edge 浏览器，无法进行真实页面截图")

    BATCH_FILE.write_text(
        "url\n"
        "https://www.google.com\n"
        "http://secure-paypal-login.verify-account.ru/login.php\n"
        "https://example.com\n",
        encoding="utf-8",
    )

    port = "8508"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port",
        port,
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    print("启动 Streamlit:", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=str(BROWSER),
                headless=True,
                args=[
                    "--hide-scrollbars",
                    "--force-device-scale-factor=1",
                    "--font-render-hinting=medium",
                ],
            )
            page = browser.new_page(
                viewport={"width": 1800, "height": 1400},
                device_scale_factor=2,
                locale="zh-CN",
            )
            base_url = f"http://localhost:{port}"
            wait_for_streamlit(page, base_url)

            # 图2-1：主界面/整体功能页。
            page.get_by_label("请输入待检测 URL").fill(TEST_URL)
            screenshot(page, "fig2-1-可视化界面示意图.png")

            # 图4-8：首页截图。
            page.get_by_label("请输入待检测 URL").fill("")
            screenshot(page, "fig4-8-系统首页截图.png")

            # 图3-10：首页运行检测结果。
            page.get_by_label("请输入待检测 URL").fill(TEST_URL)
            click_first_button(page, "开始检测")
            page.wait_for_selector("text=检测结果", timeout=90000)
            page.wait_for_timeout(2500)
            screenshot(page, "fig3-10-可视化界面运行截图.png")

            # 图4-9：单 URL 检测结果页。
            click_sidebar(page, "单URL检测")
            fill_url_and_detect(page, TEST_URL)
            screenshot(page, "fig4-9-检测结果页截图.png")

            # 图4-10：批量检测页面。
            click_sidebar(page, "批量检测")
            page.set_input_files("input[type='file']", str(BATCH_FILE))
            page.wait_for_selector("text=共 3 个 URL 待检测", timeout=60000)
            click_first_button(page, "开始批量检测")
            page.wait_for_selector("text=检测完成", timeout=90000)
            page.wait_for_selector("text=钓鱼概率", state="attached", timeout=60000)
            screenshot(page, "fig4-10-批量检测页面截图.png")

            # 图4-11：历史记录页面。
            click_sidebar(page, "历史记录")
            page.wait_for_selector("text=检测历史记录", timeout=60000)
            page.wait_for_timeout(2000)
            screenshot(page, "fig4-11-历史记录页面截图.png")

            browser.close()
    except PlaywrightTimeoutError as exc:
        raise RuntimeError(f"截图等待页面超时: {exc}") from exc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        try:
            BATCH_FILE.unlink()
        except FileNotFoundError:
            pass

    print("真实界面截图完成")


if __name__ == "__main__":
    main()
