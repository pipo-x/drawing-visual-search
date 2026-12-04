"""Screenshot of the app's Check screen, in a headless Chromium. Called by make_figures.py --screenshot.

usage: python scripts/screenshot_app.py <url of the running app> <out.png>

Needs Python Playwright and its Chromium (pip install playwright; playwright install chromium). It opens the page,
waits for the saved count to load, presses its Check button, and saves the window at 1280 x 820 css px, scale 1.25
(1,600 px wide). It clicks nothing else, so no search is started.
"""

import sys

from playwright.sync_api import sync_playwright


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    url, out = sys.argv[1], sys.argv[2]
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page(viewport={"width": 1280, "height": 820}, device_scale_factor=1.25)
        page.goto(url)
        page.wait_for_selector('#items .it button[data-a="check"]', timeout=60_000)
        page.click('#items .it button[data-a="check"]')
        page.wait_for_selector("#check.on .obody .t", timeout=60_000)
        page.wait_for_timeout(1500)   # the cut-out pictures load
        page.screenshot(path=out)
        b.close()


if __name__ == "__main__":
    main()
