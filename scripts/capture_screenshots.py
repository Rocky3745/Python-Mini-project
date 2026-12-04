"""
Automated script to capture high-resolution screenshots for:
1. Overview (scrolled in 3 parts: Top, Mid, Bottom)
2. Transactions
3. Health Score
"""

from pathlib import Path
import shutil
import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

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

def scroll_page(driver, y: int):
    driver.execute_script(f"""
        window.scrollTo(0, {y});
        var c = document.querySelector('[data-testid="stAppViewContainer"]');
        if (c) c.scrollTop = {y};
        var m = document.querySelector('[data-testid="stMain"]');
        if (m) m.scrollTop = {y};
    """)
    time.sleep(1.5)

try:
    wait = WebDriverWait(driver, 30)

    # 1. OVERVIEW (TOP)
    print("Capturing Overview (Top)...")
    driver.get("http://localhost:8501/?page=Overview")
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "[data-testid='stMain']")))
    time.sleep(5.0)
    scroll_page(driver, 0)
    p_top = REPORTS_DIR / "screenshot_overview_top.png"
    driver.save_screenshot(str(p_top))
    print(f"Captured Overview (Top): {p_top} ({p_top.stat().st_size} bytes)")
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_top, ARTIFACT_DIR / "screenshot_overview_top.png")

    # 2. OVERVIEW (MID)
    print("Capturing Overview (Mid)...")
    scroll_page(driver, 550)
    p_mid = REPORTS_DIR / "screenshot_overview_mid.png"
    driver.save_screenshot(str(p_mid))
    print(f"Captured Overview (Mid): {p_mid} ({p_mid.stat().st_size} bytes)")
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_mid, ARTIFACT_DIR / "screenshot_overview_mid.png")

    # 3. OVERVIEW (BOTTOM)
    print("Capturing Overview (Bottom)...")
    scroll_page(driver, 1100)
    p_bot = REPORTS_DIR / "screenshot_overview_bottom.png"
    driver.save_screenshot(str(p_bot))
    print(f"Captured Overview (Bottom): {p_bot} ({p_bot.stat().st_size} bytes)")
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_bot, ARTIFACT_DIR / "screenshot_overview_bottom.png")

    # 4. TRANSACTIONS
    print("Capturing Transactions...")
    driver.get("http://localhost:8501/?page=Transactions")
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "[data-testid='stMain']")))
    time.sleep(5.0)
    scroll_page(driver, 0)
    p_txn = REPORTS_DIR / "screenshot_transactions.png"
    driver.save_screenshot(str(p_txn))
    print(f"Captured Transactions: {p_txn} ({p_txn.stat().st_size} bytes)")
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_txn, ARTIFACT_DIR / "screenshot_transactions.png")

    # 5. HEALTH SCORE
    print("Capturing Health...")
    driver.get("http://localhost:8501/?page=Health")
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "[data-testid='stMain']")))
    time.sleep(5.0)
    scroll_page(driver, 0)
    p_health = REPORTS_DIR / "screenshot_health.png"
    driver.save_screenshot(str(p_health))
    print(f"Captured Health: {p_health} ({p_health.stat().st_size} bytes)")
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_health, ARTIFACT_DIR / "screenshot_health.png")

finally:
    driver.quit()
    print("Screenshot capture complete.")
