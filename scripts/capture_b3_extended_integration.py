"""Exercise the B3 Extended interface and save real-data Playwright evidence."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "platform" / "screenshots" / "b3_extended_integration"
UI = os.getenv("LIGHTSHIFT_UI_URL", "http://127.0.0.1:18501").rstrip("/")
VIEWPORTS = [(1920, 1080), (1366, 768), (390, 844)]


async def wait_loaded(page) -> None:
    await page.wait_for_selector("#page-root h1", timeout=30000)
    await page.wait_for_timeout(250)


async def navigate(page, name: str) -> None:
    if await page.locator("#sidebar").evaluate("el => getComputedStyle(el).transform !== 'none'"):
        menu = page.locator("#menu-toggle")
        if await menu.is_visible():
            await menu.click()
    await page.locator(f'.nav button[data-page="{name}"]').click()
    await page.wait_for_function(
        "([id]) => document.querySelector('#current-page')?.textContent === "
        "({overview:'Overview',inspection:'Visual Inspection',comparison:'Model Comparison',"
        "calibration:'Conformal Calibration',monitoring:'Monitoring & Drift',"
        "experiments:'Experiments & Results',history:'Inspection History'})[id]",
        arg=[name], timeout=30000,
    )
    await wait_loaded(page)


async def click_tab(page, tab: str) -> None:
    await page.locator(f'.calibration-tab[data-tab="{tab}"]').evaluate("el => el.click()")
    await page.wait_for_function(
        "tab => document.querySelector(`.calibration-tab[data-tab='${tab}']`)?.getAttribute('aria-selected') === 'true'",
        arg=tab, timeout=30000,
    )
    await page.wait_for_timeout(200)


async def save_panel(page, index: int, name: str) -> None:
    target = page.locator('.b3-panel').nth(index)
    await target.wait_for(state="visible", timeout=30000)
    await target.screenshot(path=str(OUT / name), animations="disabled", timeout=30000)


async def save(page, name: str, locator: str | None = None, full_page: bool = True) -> None:
    path = OUT / name
    target = page.locator(locator) if locator else page
    if locator:
        await target.wait_for(state="visible", timeout=30000)
        await target.screenshot(path=str(path), animations="disabled", timeout=30000)
    else:
        await page.screenshot(path=str(path), full_page=full_page, animations="disabled", timeout=30000)


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    page_errors: list[str] = []
    failed_requests: list[str] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.on("requestfailed", lambda request: failed_requests.append(f"{request.method} {request.url}: {request.failure}"))
        await page.goto(UI, wait_until="domcontentloaded", timeout=60000)
        await page.wait_for_function("typeof window.Chart === 'function' && typeof window.lucide?.createIcons === 'function'", timeout=30000)
        await wait_loaded(page)
        await page.wait_for_selector(".nav button", timeout=30000)

        # The original seven-page navigation remains available and fits each target viewport.
        pages = ["overview", "inspection", "comparison", "calibration", "monitoring", "experiments", "history"]
        for width, height in VIEWPORTS:
            await page.set_viewport_size({"width": width, "height": height})
            for name in pages:
                await navigate(page, name)
                await page.wait_for_timeout(150)
                metrics = await page.evaluate("({body:document.body.scrollWidth, root:document.querySelector('#page-root').scrollWidth, width:window.innerWidth})")
                if metrics["body"] > width or metrics["root"] > width:
                    raise AssertionError(f"Horizontal overflow at {width}px on {name}: {metrics}")
                if width == 1920:
                    await save(page, f"{name}_desktop.png")
            if width == 390:
                for name in ("overview", "inspection", "calibration", "experiments", "monitoring"):
                    await navigate(page, name)
                    await save(page, f"{name}_mobile.png")

        await page.set_viewport_size({"width": 1920, "height": 1080})
        await navigate(page, "calibration")
        await click_tab(page, "studio")
        await page.locator("#cal-files").set_input_files(str(next((ROOT / "data/mvtec_ad/bottle/train/good").glob("*.png"))))
        await page.locator("#cal-run").click()
        await page.locator("#activate-cal").wait_for(state="attached", timeout=600000)
        if await page.locator("#activate-cal").is_enabled():
            raise AssertionError("The one-image alpha=0.05 calibration has an infinite threshold but activation remained enabled.")
        calibration_id = await page.locator("#cal-status code").inner_text()
        activation = await page.request.post(f"{UI}/api/calibrations/{calibration_id}/activate")
        if activation.status != 409:
            raise AssertionError(f"Expected API to reject infinite calibration activation, got {activation.status}.")
        await save(page, "calibration_studio.png")

        # The four research tabs fetch source tables on demand; each section is captured from live data.
        await click_tab(page, "statistical")
        await page.locator("#beta-pdf").wait_for(state="attached", timeout=60000)
        await page.wait_for_function("window.__charts?.['beta-pdf']?.data?.datasets?.[0]?.data?.length > 0", timeout=30000)
        await save_panel(page, 0, "beta_distribution.png")
        await page.locator("#beta-n").select_option("5")
        await page.locator("#beta-status").get_by_text("infinite", exact=False).wait_for(timeout=15000)
        await page.locator("#beta-n").select_option("19")
        await page.locator('#mc-kpis').scroll_into_view_if_needed()
        await page.wait_for_function("window.__charts?.['mc-marginal']?.data?.datasets?.[0]?.data?.length > 0", timeout=30000)
        await save_panel(page, 2, "monte_carlo_validation.png")
        await page.locator('#boot-forest').scroll_into_view_if_needed()
        await page.wait_for_function("document.querySelector('#boot-forest .forest-row') !== null", timeout=30000)
        await save_panel(page, 3, "bootstrap_validation.png")

        await click_tab(page, "sensitivity")
        await page.locator("#ss-table table tbody tr").first.wait_for(timeout=60000)
        await save_panel(page, 0, "calibration_sample_size.png")
        await page.locator("#alpha-tradeoff").scroll_into_view_if_needed()
        await page.locator("#alpha-table table tbody tr").first.wait_for(timeout=30000)
        await save_panel(page, 1, "alpha_sensitivity.png")

        await click_tab(page, "robustness")
        await page.locator("#tb-images table tbody tr").first.wait_for(timeout=60000)
        await save_panel(page, 0, "toothbrush_diagnostic.png")
        await page.locator("#contam-table table tbody tr").first.wait_for(timeout=30000)
        await save_panel(page, 1, "calibration_contamination.png")
        await page.wait_for_function("document.querySelector('#drift-status')?.textContent.includes('625')", timeout=60000)
        if await page.locator("#drift-heatmap .heat-cell[data-key]").count() != 625:
            raise AssertionError("The drift heatmap is not 25 by 25.")
        await page.locator("#drift-metric").select_option("recall")
        await page.wait_for_timeout(200)
        await save_panel(page, 2, "post_calibration_drift_heatmap.png")

        await click_tab(page, "history")
        await page.locator("#hist-content table tbody tr").first.wait_for(timeout=30000)
        await page.locator("#hist-search").fill(calibration_id)
        await page.locator("#hist-content table tbody tr").first.wait_for(timeout=30000)
        await save(page, "calibration_history.png")

        await navigate(page, "experiments")
        await page.locator("#b3-study-cards .b3-study-card").nth(7).wait_for(timeout=60000)
        if await page.locator("#b3-study-cards .b3-study-card").count() != 8:
            raise AssertionError("Expected eight source-driven B3 Extended study cards.")
        await page.locator("#b3-study-cards .b3-study-card").first.scroll_into_view_if_needed()
        await save(page, "experiments_results_b3_extended.png")
        download = await page.request.get(f"{UI}/api/b3-extended/files?study_id=beta_analysis&file=figures%2Fbeta_pdf_curves.png")
        if download.status != 200 or not (await download.body()):
            raise AssertionError("A published B3 figure could not be downloaded through Nginx.")

        await navigate(page, "monitoring")
        await page.locator("#monitor-historical-drift").wait_for(state="attached", timeout=60000)
        await page.locator(".research-drift-context").scroll_into_view_if_needed()
        await save(page, "monitoring_historical_drift.png", ".research-drift-context")

        # Real inspection and same-image comparison against the selected demo dataset sample.
        await navigate(page, "inspection")
        await page.locator("#demo-gallery .demo-thumb").first.click()
        await page.locator("#run-inspection").click()
        await page.wait_for_function("document.querySelector('#result-area')?.innerText.includes('Anomaly') || document.querySelector('#result-area')?.innerText.includes('Normal')", timeout=600000)
        await page.wait_for_timeout(250)
        await save(page, "visual_inspection_real_prediction.png")
        inspection_history = await page.request.get(f"{UI}/api/history?limit=20&source_mode=demo")
        if inspection_history.status != 200:
            raise AssertionError("The demo inspection was not persisted in the temporary Compose database.")

        await navigate(page, "comparison")
        await page.locator("#cmp-gallery .demo-thumb").first.click()
        methods = page.locator("#method-options input[type=checkbox]")
        await methods.nth(0).check()
        await methods.nth(1).check()
        await page.locator("#compare-run").click()
        await page.wait_for_function("document.querySelectorAll('#comparison-results .comparison-result-card').length >= 2", timeout=600000)
        await save(page, "model_comparison_real_prediction.png")

        tracking = await page.request.get(f"{UI}/api/tracking")
        health = await page.request.get(f"{UI}/api/health")
        if tracking.status != 200 or health.status != 200:
            raise AssertionError("Tracking or service health endpoint failed.")
        health_json = await health.json()
        tracking_json = await tracking.json()
        if health_json.get("mlflow", {}).get("status") != "ok":
            raise AssertionError(f"MLflow health was not ok: {health_json.get('mlflow')}")
        if page_errors:
            raise AssertionError("Browser JavaScript errors: " + " | ".join(page_errors))
        if failed_requests:
            raise AssertionError("Failed browser requests: " + " | ".join(failed_requests))
        await browser.close()
    print(json.dumps({"screenshots": str(OUT), "page_errors": page_errors, "failed_requests": failed_requests,
                      "calibration_id": calibration_id, "mlflow": health_json.get("mlflow"),
                      "tracking": tracking_json}, ensure_ascii=True))


if __name__ == "__main__":
    asyncio.run(main())
