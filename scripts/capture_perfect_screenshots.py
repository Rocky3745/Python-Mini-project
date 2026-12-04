import shutil
import time
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path(r"C:\Users\Dell\.gemini\antigravity\brain\67098e4c-c6b2-47ff-a253-48bd0ff59aa2")

options = Options()
options.add_argument("--headless=new")
options.add_argument("--window-size=1440,1050")
options.add_argument("--disable-gpu")
options.add_argument("--no-sandbox")
options.add_argument("--disable-dev-shm-usage")

driver = webdriver.Chrome(options=options)

def wait_for_streamlit_ready(driver, max_wait=30):
    t0 = time.time()
    while time.time() - t0 < max_wait:
        # Check if running indicator exists
        status = driver.execute_script("""
            var running = document.querySelector('[data-testid="stStatusWidget"]') ||
                          document.querySelector('button[aria-label="Stop"]') ||
                          (document.body.innerText.indexOf("Stop") !== -1 && document.body.innerText.indexOf("Running") !== -1);
            var hasMain = document.querySelector('[data-testid="stMain"]') !== null;
            return {running: !!running, hasMain: hasMain, textLen: document.body.innerText.length};
        """)
        if status and status.get("hasMain") and not status.get("running") and status.get("textLen", 0) > 300:
            time.sleep(1.5)  # Let CSS animations settle
            return True
        time.sleep(1.0)
    return False

def scroll_container(driver, y):
    driver.execute_script(f"""
        window.scrollTo(0, {y});
        var c = document.querySelector('[data-testid="stAppViewContainer"]');
        if (c) c.scrollTop = {y};
        var m = document.querySelector('[data-testid="stMain"]');
        if (m) m.scrollTop = {y};
    """)
    time.sleep(1.2)

try:
    # 1. OVERVIEW
    print("Navigating to Overview...")
    driver.get("http://localhost:8501/?page=Overview")
    ready = wait_for_streamlit_ready(driver)
    print("Overview ready:", ready)
    
    # Overview Top
    scroll_container(driver, 0)
    p_top = REPORTS_DIR / "screenshot_overview_top.png"
    driver.save_screenshot(str(p_top))
    print(f"Overview Top saved: {p_top} ({p_top.stat().st_size} bytes)")
    shutil.copy2(p_top, ARTIFACT_DIR / "screenshot_overview_top.png")

    # Overview Mid
    scroll_container(driver, 550)
    p_mid = REPORTS_DIR / "screenshot_overview_mid.png"
    driver.save_screenshot(str(p_mid))
    print(f"Overview Mid saved: {p_mid} ({p_mid.stat().st_size} bytes)")
    shutil.copy2(p_mid, ARTIFACT_DIR / "screenshot_overview_mid.png")

    # Overview Bottom
    scroll_container(driver, 1150)
    p_bot = REPORTS_DIR / "screenshot_overview_bottom.png"
    driver.save_screenshot(str(p_bot))
    print(f"Overview Bottom saved: {p_bot} ({p_bot.stat().st_size} bytes)")
    shutil.copy2(p_bot, ARTIFACT_DIR / "screenshot_overview_bottom.png")

    # 2. TRANSACTIONS
    print("Navigating to Transactions...")
    driver.get("http://localhost:8501/?page=Transactions")
    ready = wait_for_streamlit_ready(driver)
    print("Transactions ready:", ready)
    scroll_container(driver, 0)
    p_txn = REPORTS_DIR / "screenshot_transactions.png"
    driver.save_screenshot(str(p_txn))
    print(f"Transactions saved: {p_txn} ({p_txn.stat().st_size} bytes)")
    shutil.copy2(p_txn, ARTIFACT_DIR / "screenshot_transactions.png")

    # 3. HEALTH
    print("Navigating to Health...")
    driver.get("http://localhost:8501/?page=Health")
    ready = wait_for_streamlit_ready(driver)
    print("Health ready:", ready)
    scroll_container(driver, 0)
    p_health = REPORTS_DIR / "screenshot_health.png"
    driver.save_screenshot(str(p_health))
    print(f"Health saved: {p_health} ({p_health.stat().st_size} bytes)")
    shutil.copy2(p_health, ARTIFACT_DIR / "screenshot_health.png")

finally:
    driver.quit()
    print("Screenshots captured successfully.")
