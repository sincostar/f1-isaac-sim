"""Exercise the unmodified control UI served by the Isaac API (Playwright)."""
import argparse
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--token-file", type=Path, default=Path("runs/isaac-api/token"))
    parser.add_argument("--output", type=Path, default=Path("runs/isaac-api/control-page.png"))
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    with httpx.Client(base_url=args.url, headers={"Authorization":"Bearer "+token}) as api:
        assert api.get("/api/config").json()["backend"] == "isaac", "Refuse hardware endpoints"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width":1440,"height":1100})
        page.set_default_timeout(30000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.url)
        page.fill("#token", token)
        page.click("#connect-button")
        page.wait_for_function("state?.healthy && connected && state.sequence > 2")
        page.wait_for_function("[...document.querySelectorAll('.camera[data-camera^=wrist] img')].every(i=>i.naturalWidth>0)")
        assert page.inner_text("#backend") == "Isaac Sim 仿真"
        assert page.locator(".joint-row").count() == 22
        assert page.locator(".camera").count() == 4
        page.wait_for_function("!state.control.leased && !state.control.stopping", timeout=180000)
        page.click("#acquire")
        page.wait_for_function("lease && state.control.leased")
        before = page.evaluate("state.parts.h.degrees[2]")
        page.fill("#step", "1")
        page.fill("#speed", "5")
        page.locator('[data-part="h"] [data-axis="3"] .plus').click()
        page.wait_for_function("!pending && !state.control.busy && state.powered_mask===8")
        page.wait_for_function("(q)=>Math.abs(state.parts.h.degrees[2]-q-1)<.15", arg=before)
        page.click("#endpoint-mode")
        page.wait_for_function("!document.querySelector('#ep-start').textContent.includes('等待')")
        for axis, value in zip("xyz", (0,0,2)):
            page.fill("#ep-"+axis, str(value))
        with page.expect_response("**/api/endpoint/preview", timeout=45000) as response:
            page.click("#ep-preview")
        assert response.value.ok, response.value.text()
        page.check("#ep-confirm")
        page.click("#ep-execute")
        page.wait_for_function("document.querySelector('#ep-status').textContent.startsWith('全部 ')", timeout=60000)
        page.click("#acquire")
        page.wait_for_function("!lease && !state.control.leased && !state.control.stopping && state.powered_mask===0")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(args.output), full_page=True)
        assert not errors, errors
        browser.close()
    print("PASS: original control UI login, 22 axes, four camera views, WebSocket updates, head-J3 jog,")
    print("      endpoint preview/execute, lease release; no browser script errors.")
    print("Screenshot:", args.output)


if __name__ == "__main__":
    main()
