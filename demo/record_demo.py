"""Record the demo video automatically: a real browser drives the real Recall app and the screen is saved as video.

1. Start the app (another terminal):   RECALL_HOME=~/.recall_demo .venv/bin/streamlit run app.py --server.headless true
2. Record:                             .venv/bin/python demo/record_demo.py
   -> demo/recall_demo.webm  (and demo/recall_demo.mp4 if ffmpeg is installed)

Edit STEPS below to change the questions. Each caption is shown at the top of the video.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent

# (caption, mode, query)  -- mode is the label of the radio button in the sidebar
STEPS = [
    ("1 · Normal filename search (like a Downloads folder)", "Filename only", "when is my machine learning exam?"),
    ("2 · Recall agent: same question, finds the screenshot by its text", "Agent", "when is my machine learning exam?"),
    ("3 · A scanned PDF, found by what it says", "Agent", "documents needed to extend my visa"),
    ("4 · Date question: the agent adds a September filter", "Agent", "the Starbucks receipt from September"),
    ("5 · NEW: a photo with no text, found by what it shows (CLIP)", "Agent", "photo of a church with colorful domes"),
]

CAPTION_JS = """(t) => {
  let d = document.getElementById('demo-caption');
  if (!d) {
    d = document.createElement('div'); d.id = 'demo-caption';
    d.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:999999;padding:14px 24px;font:600 22px system-ui,sans-serif;' +
                      'background:#1F3A5F;color:#fff;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,.25)';
    document.body.appendChild(d);
  }
  d.textContent = t; d.style.display = t ? 'block' : 'none';
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--slow", type=float, default=1.0, help="multiply all pauses (2 = twice as slow)")
    ap.add_argument("--show", action="store_true", help="show the browser window (needs a screen)")
    a = ap.parse_args()
    pause = lambda page, s: page.wait_for_timeout(int(s * 1000 * a.slow))

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not a.show)
        size = {"width": 1366, "height": 800}
        ctx = browser.new_context(viewport=size, record_video_dir=str(OUT / "_video"), record_video_size=size)
        page = ctx.new_page()
        page.set_default_timeout(180_000)  # first search loads the models

        caption = lambda t: page.evaluate(CAPTION_JS, t)

        def idle():
            # wait until Streamlit has finished rerunning (no spinner, status widget gone)
            page.wait_for_timeout(800)
            try:
                page.wait_for_selector("[data-testid='stSpinner']", state="detached", timeout=120_000)
            except Exception:
                print("  (spinner still visible, continuing)", flush=True)
            page.wait_for_timeout(500)

        print("opening", a.url, flush=True)
        page.goto(a.url)
        page.get_by_role("heading", name="Recall").first.wait_for()
        idle()
        caption("Recall: find anything you saved, by what it said or what it shows")
        pause(page, 4)

        search_tab = page.get_by_role("tab", name="Search")
        for text, mode, query in STEPS:
            print(text, flush=True)
            search_tab.click()
            caption(text)
            page.locator("[data-testid='stSidebar']").get_by_text(mode, exact=True).click()
            idle()
            box = page.get_by_label("What are you looking for?")
            box.click()
            box.press("Control+A")
            box.press("Backspace")
            box.press_sequentially(query, delay=55)
            pause(page, 0.6)
            page.get_by_role("button", name="Search", exact=True).click()
            idle()
            page.get_by_text("results ·").or_(page.get_by_text("Nothing matched")).first.wait_for()
            page.mouse.wheel(0, 250)
            pause(page, 4.5)
            page.mouse.wheel(0, -250)

        caption("6 · NEW: files with ID numbers, cards or passwords are flagged; values stay masked")
        page.get_by_role("tab", name="Sensitive files").click()
        idle()
        pause(page, 2.5)
        exp = page.locator("[data-testid='stExpander'] summary")
        if exp.count():
            exp.first.click()
            pause(page, 3)
            caption("6 · The owner can reveal the values on screen (never sent anywhere)")
            page.locator("[data-testid='stSidebar']").get_by_text("Show sensitive values").click()
            idle()
            page.locator("[data-testid='stExpander'] summary").first.click()
            pause(page, 3)
            page.locator("[data-testid='stSidebar']").get_by_text("Show sensitive values").click()
            idle()

        caption("7 · Privacy ledger: everything that left the device")
        page.get_by_role("tab", name="Privacy ledger").click()
        idle()
        pause(page, 5)
        caption("")
        pause(page, 1)

        video = page.video.path()
        ctx.close()
        browser.close()

    webm = OUT / "recall_demo.webm"
    shutil.move(video, webm)
    shutil.rmtree(OUT / "_video", ignore_errors=True)
    print("saved", webm)
    if shutil.which("ffmpeg"):
        mp4 = OUT / "recall_demo.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "20", str(mp4)], check=True)
        print("saved", mp4)
    else:
        print("ffmpeg not found: PowerPoint plays .mp4 best; convert the .webm or install ffmpeg")


if __name__ == "__main__":
    main()
