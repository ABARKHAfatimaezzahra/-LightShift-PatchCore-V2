"""Smoke test the Nginx web UI, visit all seven pages, and capture real screenshots."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "platform" / "screenshots"
UI = os.getenv("LIGHTSHIFT_UI_URL", "http://127.0.0.1:8501").rstrip("/")
PAGES = [
    ("overview", "overview_web.png"),
    ("inspection", "visual_inspection_web.png"),
    ("comparison", "model_comparison_web.png"),
    ("calibration", "conformal_calibration_web.png"),
    ("monitoring", "monitoring_drift_web.png"),
    ("experiments", "experiments_results_web.png"),
    ("history", "inspection_history_web.png"),
]


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        await page.goto(UI, wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_function("typeof window.Chart === 'function' && typeof window.lucide?.createIcons === 'function'", timeout=15000)
        await page.locator("#page-root h1").wait_for(timeout=30000)
        await page.locator(".nav svg").first.wait_for(timeout=30000)
        if await page.locator(".nav svg").count() < 7:
            raise RuntimeError("Lucide navigation icons were not rendered.")
        await page.locator("#collapse-toggle").click()
        if "collapsed" not in (await page.locator("#shell").get_attribute("class") or ""):
            raise RuntimeError("Desktop sidebar did not collapse.")
        await page.locator("#collapse-toggle").click()
        calibration_data = await page.request.get(f"{UI}/api/calibrations?category=bottle")
        calibration_reused = any(
            item.get("category") == "bottle" and item.get("method") == "Vanilla+B3"
            and item.get("lighting_family") == "Brightness" and float(item.get("lighting_factor", -1)) == 1.0
            and float(item.get("alpha", -1)) == 0.05 and int(item.get("sample_count", -1)) == 2
            and item.get("status") in {"staged", "active"}
            for item in (await calibration_data.json()).get("deployment", [])
        )
        for page_id, filename in PAGES:
            await page.locator(f'.nav button[data-page="{page_id}"]').click()
            await page.locator("#page-root h1").wait_for(timeout=30000)
            await page.wait_for_timeout(1000)
            if page_id == "calibration" and calibration_reused:
                continue
            if page_id == "experiments" and await page.locator("#experiment-chart").evaluate("el => el.style.display") == "none":
                raise RuntimeError("Chart.js did not render the repository-backed experiment chart.")
            await page.evaluate("window.scrollTo(0, 0)")
            await page.screenshot(path=str(OUT / filename), full_page=True, animations="disabled")
        # Test an actual repository image through the demo API and live PatchCore endpoint.
        await page.locator('.nav button[data-page="inspection"]').click()
        category = await page.locator("#category").input_value()
        await page.locator("#demo-select").select_option(index=1)
        await page.locator("#load-demo").click()
        await page.locator("#run-inspection").wait_for(state="visible")
        await page.locator("#run-inspection").click()
        await page.locator("#result-area .result-score strong").first.wait_for(timeout=600000)
        await page.evaluate("window.scrollTo(0, 0)")
        await page.screenshot(path=str(OUT / "visual_inspection_real_prediction.png"), full_page=True, animations="disabled")
        # Exercise a same-image comparison against two methods without changing artifacts.
        await page.locator('.nav button[data-page="comparison"]').click()
        sample = ROOT / "data" / "mvtec_ad" / "bottle" / "test" / "broken_large" / "000.png"
        await page.locator("#cmp-file").set_input_files(str(sample))
        for checkbox in await page.locator('#method-options input[type="checkbox"]').all():
            await checkbox.uncheck()
        await page.locator('#method-options input[value="Vanilla"]').check()
        await page.locator('#method-options input[value="Vanilla+B3"]').check()
        await page.locator("#compare-run").click()
        await page.locator(".method-card").first.wait_for(timeout=600000)
        if await page.locator(".method-card").count() != 2:
            raise RuntimeError("The comparison page did not render both method results.")
        await page.evaluate("window.scrollTo(0, 0)")
        await page.screenshot(path=str(OUT / "model_comparison_web.png"), full_page=True, animations="disabled")
        # Exercise calibration validation and stage a tiny separate deployment example.
        await page.locator('.nav button[data-page="calibration"]').click()
        await page.locator("#cal-run").click()
        await page.locator("#cal-status .inline-error").wait_for(timeout=10000)
        normal_images = [
            ROOT / "data" / "mvtec_ad" / "bottle" / "train" / "good" / "000.png",
            ROOT / "data" / "mvtec_ad" / "bottle" / "train" / "good" / "001.png",
        ]
        if not calibration_reused:
            await page.locator("#cal-files").set_input_files([str(p) for p in normal_images])
            await page.locator("#cal-run").click()
            await page.locator("#activate-cal").wait_for(timeout=600000)
            await page.evaluate("window.scrollTo(0, 0)")
            await page.screenshot(path=str(OUT / "conformal_calibration_web.png"), full_page=True, animations="disabled")
        else:
            await page.locator("#cal-history table").wait_for(timeout=30000)
        # Visit the filterable monitoring and historical result controls.
        await page.locator('.nav button[data-page="monitoring"]').click()
        await page.locator("#mon-activity").wait_for(state="attached")
        await page.locator('.nav button[data-page="experiments"]').click()
        await page.locator("#exp-table table").wait_for(timeout=30000)
        await page.locator("#exp-detail").select_option("condition")
        await page.locator("#exp-table table").wait_for(timeout=30000)
        # Verify the real export and label interaction on this demo prediction only.
        latest = await page.request.get(f"{UI}/api/history?limit=1&source_mode=demo")
        latest_item = (await latest.json())["items"][0]
        await page.locator('.nav button[data-page="history"]').click()
        await page.locator("#hist-search").fill(latest_item["prediction_id"])
        await page.locator(".detail-btn").click()
        await page.locator("#actual-label").select_option("true")
        await page.locator("#save-label").click()
        await page.get_by_text("Verified label saved.", exact=True).wait_for(timeout=15000)
        await page.locator("#detail-host #close-detail").click()
        async with page.expect_download() as download_info:
            await page.locator("#hist-export").click()
        download = await download_info.value
        await download.save_as(str(OUT / "history_export_smoke.csv"))
        await page.locator('.nav button[data-page="overview"]').click()
        await page.locator("#activity-chart").wait_for(state="attached")
        # Responsive smoke: ensure the page remains within a phone viewport.
        await page.set_viewport_size({"width": 390, "height": 844})
        await page.wait_for_timeout(500)
        body_width = await page.locator("body").evaluate("el => el.scrollWidth")
        viewport_width = await page.evaluate("window.innerWidth")
        await page.screenshot(path=str(OUT / "overview_web_mobile.png"), full_page=True, animations="disabled")
        await browser.close()
    if errors:
        raise RuntimeError("Browser JavaScript errors: " + " | ".join(errors))
    if body_width > viewport_width:
        raise RuntimeError(f"Mobile layout overflows: body width {body_width}, viewport {viewport_width}")
    print(f"Captured seven real web UI pages and one real {category} inference in {OUT}")
    print("Desktop collapse, comparison, calibration, monitoring, experiments, history label/export, and 390px responsive checks passed; no browser JavaScript exceptions.")


if __name__ == "__main__":
    asyncio.run(main())
