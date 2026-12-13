"""Capture real LightShift UI/service screenshots after local services are healthy."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys

from playwright.async_api import async_playwright, expect

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"docs"/"platform"/"screenshots"
API=os.getenv("LIGHTSHIFT_API_URL","http://127.0.0.1:8000").rstrip("/")
UI=os.getenv("LIGHTSHIFT_UI_URL","http://127.0.0.1:8501").rstrip("/")
MLFLOW=os.getenv("MLFLOW_UI_URL","http://127.0.0.1:5000").rstrip("/")


async def main():
    OUT.mkdir(parents=True,exist_ok=True)
    async with async_playwright() as p:
        browser=await p.chromium.launch(channel="msedge",headless=True)
        page=await browser.new_page(viewport={"width":1440,"height":1000},device_scale_factor=1)
        await page.goto(UI,wait_until="domcontentloaded",timeout=60000)
        await page.get_by_text("Overview",exact=True).first.wait_for(timeout=60000)
        pages=[("Overview","overview.png"),("Anomaly Detection","anomaly_detection.png"),
               ("Model Comparison","model_comparison.png"),("Conformal Calibration","conformal_calibration.png"),
               ("Monitoring & Drift","monitoring_drift.png"),("Experiments & Results","experiments_results.png"),
               ("Inspection History","inspection_history.png")]
        for title,filename in pages:
            radio=page.get_by_role("radio",name=title,exact=True)
            if not await radio.is_checked():
                await page.locator('[data-testid="stSidebar"] label').filter(has_text=title).click(timeout=20000,force=True)
            await expect(page.locator(".ls-header")).to_have_text(title,timeout=30000)
            content={"Overview":"Live operational metrics · production requests",
                     "Anomaly Detection":"Upload PNG, JPG or JPEG",
                     "Model Comparison":"Methods to compare",
                     "Conformal Calibration":"Calibration requires representative normal samples",
                     "Monitoring & Drift":"Requests",
                     "Experiments & Results":"Source: results/",
                     "Inspection History":"Search prediction ID or calibration version"}[title]
            await page.get_by_text(content,exact=False).wait_for(timeout=30000)
            await page.wait_for_timeout(3000)
            await page.screenshot(path=str(OUT/filename),full_page=True,animations="disabled")
        # A demonstration prediction uses a real repository sample and remains tagged demo.
        await page.locator('[data-testid="stSidebar"] label').filter(has_text="Anomaly Detection").click(force=True)
        await expect(page.locator(".ls-header")).to_have_text("Anomaly Detection",timeout=30000)
        demo_checkbox=page.get_by_text("Choose a dataset image for demonstration",exact=True)
        await demo_checkbox.click(force=True)
        await page.get_by_text("Dataset split",exact=True).wait_for(timeout=30000)
        await page.get_by_role("button",name="Inspect dataset demonstration",exact=True).click(timeout=30000)
        await page.get_by_text("Anomaly score",exact=True).wait_for(timeout=180000)
        await page.get_by_text("Anomaly score",exact=True).scroll_into_view_if_needed()
        await page.wait_for_timeout(2000)
        await page.screenshot(path=str(OUT/"anomaly_detection_real_prediction.png"),full_page=True,animations="disabled")

        for url,filename in ((API+"/docs","swagger.png"),(MLFLOW,"mlflow.png")):
            await page.goto(url,wait_until="domcontentloaded",timeout=60000)
            await page.wait_for_timeout(1800)
            await page.screenshot(path=str(OUT/filename),full_page=True,animations="disabled")
        await browser.close()
    print(f"Captured real UI screenshots in {OUT}")


if __name__=="__main__": asyncio.run(main())
