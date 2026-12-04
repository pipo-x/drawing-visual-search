"""Rebuild the pictures in docs/ from files in this repo. SAM 3 is NOT run: the boxes come from a saved search.

  python scripts/make_figures.py                       # docs/how_it_works.png and docs/results_by_set.png
  python scripts/make_figures.py --screenshot          # also docs/app_check_screen.png (needs Python Playwright)
  python scripts/make_figures.py --screenshot --shot-python /path/to/python/with/playwright

docs/how_it_works.png
  A saved SAM 3 search on examples/usace_sac_small.pdf (docs/figure_data/usace_sac_small_sam3_door_search.json: one
  double door boxed as the example, official sam3.pt, the sheet read at full size, 13 November 2026). Its boxes with
  score 0.30 or more (the app's default) go through the app's own review step (app/review.py: merge, pair network
  pn_S, bands, groups), exactly as after a search in the app. The boxes are scored against the sheet's answer key
  (docs/figure_data/usace_sac_small_truth.json, 43 doors) with the door counter's matching rule. The search page in
  panel 2 is built by app/engine.py for this example at full size; the saved run used the same page layout.
docs/results_by_set.png
  docs/figure_data/results.csv, numbers copied from the README tables. Each row names the README text it was copied
  from; the script stops if that text is not in README.md or does not hold the number.
docs/app_check_screen.png
  The app started on a free 127.0.0.1 port with a temporary work folder, the same saved search loaded as a finished
  count, the Check screen opened in a headless Chromium (scripts/screenshot_app.py). No search is run.

Needs the packages of requirements.txt, matplotlib, and pdftoppm (poppler). Writes nothing outside docs/ except a
temporary folder that is deleted at the end.
"""

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS, DATA = ROOT / "docs", ROOT / "docs" / "figure_data"
SHEET = ROOT / "examples" / "usace_sac_small.pdf"
SEARCH = DATA / "usace_sac_small_sam3_door_search.json"
TRUTH = DATA / "usace_sac_small_truth.json"
JOB = "5ac0d00a51"   # the review's id in the temporary work folder (the app wants 10 hex digits)

# the reference palette of the charts in all of the owner's repos: blue = the method of this repo, grey = comparison
BLUE, ORANGE, GREEN, GREY, RED = "#257de0", "#f47230", "#008a17", "#9c9c9c", "#ec4647"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GROUPS = [("Looks the same", BLUE, (0, 1)), ("Not sure", ORANGE, (2, 3)), ("Looks different", GREY, (4, 4))]


def covers(p, t):
    """The door counter's matching rule: p's centre in t grown 15%, or t's centre in p, or IoU of 0.3 or more."""
    pc, tc = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2), ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2)
    gw, gh = 0.15 * (t[2] - t[0]), 0.15 * (t[3] - t[1])
    w, h = min(p[2], t[2]) - max(p[0], t[0]), min(p[3], t[3]) - max(p[1], t[1])
    i = w * h if w > 0 and h > 0 else 0.0
    iou = i / ((p[2] - p[0]) * (p[3] - p[1]) + (t[2] - t[0]) * (t[3] - t[1]) - i) if i else 0.0
    return (t[0] - gw <= pc[0] <= t[2] + gw and t[1] - gh <= pc[1] <= t[3] + gh) or \
        (p[0] <= tc[0] <= p[2] and p[1] <= tc[1] <= p[3]) or iou >= 0.3


def review(work):
    """Render the sheet, open it in the app's engine, and run the app's review on the saved boxes. -> dict."""
    os.environ["DVS_WORK"] = str(work)
    sys.path.insert(0, str(ROOT / "app"))
    import engine as E
    import review as RV

    search, truth = json.loads(SEARCH.read_text()), json.loads(TRUTH.read_text())
    stem = work / "usace_sac_small"
    # the crop box, as the saved search saw the page (pdftoppm alone would render the whole media box)
    subprocess.run(["pdftoppm", "-cropbox", "-r", str(search["frame"]["dpi"]), "-gray", "-png", "-singlefile",
                    str(SHEET), str(stem)], check=True)
    meta = E.open_sheet(str(stem) + ".png")
    k = meta["w"] / search["frame"]["width"]
    if abs(k - 1) > 0.01:
        sys.exit(f"the rendered page is {meta['w']} px wide, the saved search {search['frame']['width']}: not the same page")
    sid = meta["sheet"]
    pick = {"sheet": sid, "box": [v * k for v in search["example"]]}
    raw = [[b[0] * k, b[1] * k, b[2] * k, b[3] * k, b[4], 0, 0] for b in search["boxes"]]
    if not raw:
        sys.exit("the saved search holds no box: that is a failure, not a result")
    E.put(E.WORK / "jobs" / f"{JOB}.json", json.dumps({"req": {"examples": [pick]}, "scale": 1.0, "keep": 0.3,
                                                        "targets": [sid], "cancelled": False, "boxes": raw}))
    rev = RV.build(E, JOB, raw, [pick], [sid], E.KEEP_DEFAULT)
    doors = [[v * k for v in t["box"]] for t in truth["doors"] if t["kind"] == "swing"]
    for it in rev["items"]:
        it.append(any(covers(it[1:5], d) for d in doors))                    # it[9]: on a door of the answer key
    geo = E.geometry({"examples": [pick], "scale": 1.0})
    pages = E.sheet_pages(sid, geo)
    return {"E": E, "meta": meta, "sid": sid, "pick": E.norm_example(pick), "rev": rev, "doors": doors, "geo": geo,
            "pages": pages, "img": E.gray(sid, 1.0), "atlas": E.WORK / "jobs" / f"{JOB}_atlas.png"}


def group_of(band):
    return next(g for g, (_, _, (lo, hi)) in enumerate(GROUPS) if lo <= band <= hi)


def rect(ax, b, color, lw=1.6, ls="-"):
    import matplotlib.patches as mp

    ax.add_patch(mp.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, linewidth=lw,
                              linestyle=ls))


def frame(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.8)


def caption(ax, text):
    ax.set_title(text, loc="left", fontsize=9.5, color=INK, pad=6)


def fig_how(plt, R):
    import matplotlib.gridspec as gridspec
    from PIL import Image

    rev, img, pick, doors = R["rev"], R["img"], R["pick"], R["doors"]
    items = rev["items"]
    H, W = img.shape
    ex = [pick["cx"] - pick["w"] / 2, pick["cy"] - pick["h"] / 2, pick["cx"] + pick["w"] / 2, pick["cy"] + pick["h"] / 2]
    by_group = [[i for i, it in enumerate(items) if group_of(it[7]) == g] for g in range(len(GROUPS))]
    found_any = sum(1 for d in doors if any(covers(it[1:5], d) for it in items))
    kept = by_group[0]
    kept_right = sum(1 for i in kept if items[i][9])

    fig = plt.figure(figsize=(8, 10.4), dpi=200)
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.78, 1.55, 0.62], hspace=0.17,
                              left=0.015, right=0.985, top=0.905, bottom=0.06)
    fig.text(0.015, 0.968, "How one search goes", fontsize=13, color=INK, weight="bold")
    fig.text(0.015, 0.947, "U.S. Army standard design, School Age Center (small), sheet A-102. A saved SAM 3 search "
             "(official checkpoint), sorted by the app's review step.", fontsize=8.5, color=SOFT)

    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1, 1.25], wspace=0.06)
    ax = fig.add_subplot(top[0])
    m = 70
    win = (ex[0] - m, ex[1] - m, ex[2] + m, ex[3] + m)
    ax.imshow(img[int(win[1]):int(win[3]), int(win[0]):int(win[2])], cmap="gray", vmin=0, vmax=255,
              extent=(win[0], win[2], win[3], win[1]), interpolation="lanczos")
    rect(ax, ex, GREEN, lw=2.2)
    frame(ax)
    caption(ax, f"1. Box one example: a double door\n({pick['w']:.0f} x {pick['h']:.0f} px on the sheet)")

    ax = fig.add_subplot(top[1])
    geo = R["geo"]
    sh, cw, ch = geo["sh"], geo["cw"], geo["ch"]
    # the search page holding the most "Looks the same" boxes, else the densest
    def n_in(p):
        return sum(1 for i in kept if p[1] <= (items[i][1] + items[i][3]) / 2 < p[1] + cw
                   and p[2] <= (items[i][2] + items[i][4]) / 2 < p[2] + ch)
    page_xy = max(R["pages"], key=lambda p: (n_in(p), p[0]))
    _, x0, y0 = page_xy
    page = np.full((sh + ch, cw), 255, np.uint8)
    page[:sh] = geo["strip"]
    piece = img[y0:y0 + ch, x0:x0 + cw]
    page[sh:sh + piece.shape[0], :piece.shape[1]] = piece
    ax.imshow(page, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    ax.axhline(sh - 0.5, color=SOFT, lw=0.8)
    rect(ax, geo["sboxes"][0], GREEN, lw=2)
    n_page = 0
    for it in items:
        cx, cy = (it[1] + it[3]) / 2, (it[2] + it[4]) / 2
        if x0 <= cx < x0 + cw and y0 <= cy < y0 + ch:
            n_page += 1
            rect(ax, [it[1] - x0, it[2] - y0 + sh, it[3] - x0, it[4] - y0 + sh], INK, lw=1.0)
    ax.text(cw - 8, sh / 2, "the example, pasted on every page", ha="right", va="center", fontsize=7.5, color=SOFT)
    frame(ax)
    caption(ax, f"2. A 1,008 px search page: the example on\ntop, the sheet below. SAM 3's boxes here: {n_page}")

    mid = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.04)
    small = img[::3, ::3]
    for col in range(2):
        ax = fig.add_subplot(mid[col])
        ax.imshow(small, cmap="gray", vmin=0, vmax=255, extent=(0, W, H, 0), interpolation="lanczos")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        frame(ax)
        if col == 0:
            for g, (name, colour, _) in reversed(list(enumerate(GROUPS))):
                for i in by_group[g]:
                    rect(ax, items[i][1:5], colour, lw=1.5 if g < 2 else 1.0)
            rect(ax, ex, GREEN, lw=2)
            caption(ax, f"3. All {len(items)} boxes SAM 3 kept (score 0.30 or more), sorted by\nthe pair network: "
                        f"{len(by_group[0])} look the same, {len(by_group[1])} not sure, {len(by_group[2])} different")
        else:
            for i in kept:
                rect(ax, items[i][1:5], BLUE if items[i][9] else RED, lw=2)
            rect(ax, ex, GREEN, lw=2)
            caption(ax, f"4. The marks the app ticks for you: {len(kept)}, {kept_right} of them on a door.\n"
                        f"SAM 3 had boxed {found_any} of the sheet's {len(doors)} doors")

    atlas = np.asarray(Image.open(R["atlas"]).convert("L"))
    cell, cols = rev["atlas"]["cell"], rev["atlas"]["cols"]
    bot = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[2], hspace=0.55)
    per_row = 18
    for g, (name, colour, _) in enumerate(GROUPS):
        ax = fig.add_subplot(bot[g])
        ids = by_group[g][:per_row]
        strip = np.full((cell + 8, per_row * (cell + 6)), 255, np.uint8)
        for j, i in enumerate(ids):
            r, c = divmod(i, cols)
            strip[:cell, j * (cell + 6):j * (cell + 6) + cell] = atlas[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]
        ax.imshow(strip, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
        for j, i in enumerate(ids):
            ax.plot([j * (cell + 6), j * (cell + 6) + cell - 1], [cell + 4, cell + 4], color=colour, lw=2.5,
                    solid_capstyle="butt")
        right = sum(1 for i in by_group[g] if items[i][9])
        more = f", the first {len(ids)} shown" if len(by_group[g]) > len(ids) else ""
        ax.set_title(f"{name}: {len(by_group[g])} boxes, {right} of them on a door{more}", loc="left", fontsize=8.5,
                     color=INK, pad=3)
        ax.axis("off")
    fig.text(0.015, 0.012, "The pair network ranks by likeness to the example, not by category: single doors land "
             "in 'Looks different'.\nPanel 4 is the first count, before a person ticks or unticks anything.", fontsize=8,
             color=SOFT)
    out = DOCS / "how_it_works.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out, {"boxes": len(items), "groups": [len(x) for x in by_group],
                 "right": [sum(1 for i in x if items[i][9]) for x in by_group], "doors": len(doors),
                 "doors_boxed": found_any, "page_boxes": n_page, "pages": len(R["pages"])}


def fig_results(plt):
    rows = list(csv.DictReader((DATA / "results.csv").open()))
    if not rows:
        sys.exit("results.csv is empty: that is a failure, not a result")
    readme = (ROOT / "README.md").read_text()
    for r in rows:   # each number must sit at its own place in a README line, and that line must be in README.md
        at = r["readme"].split("|")[int(r["cell"])].strip().strip("*") if r["cell"] else None
        ok = (at == r["value"]) if r["cell"] else r["readme"].startswith(r["value"] + "%")
        if not ok or r["readme"] not in readme:
            sys.exit(f"{r['set']} / {r['method']}: {r['value']} is not in README.md as {r['readme']!r}; fix results.csv")
    methods = [("SAM 3 alone", GREY), ("SAM 3 + pair network pn_U", ORANGE), ("SAM 3 + pair network pn_S (the app)", BLUE)]
    sets = [s for s in dict.fromkeys(r["set"] for r in rows if r["kind"] == "f1")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.9), dpi=200, gridspec_kw={"width_ratios": [2.1, 1]})
    fig.subplots_adjust(left=0.2, right=0.975, top=0.73, bottom=0.12, wspace=0.12)
    fig.text(0.015, 0.955, "Checking SAM 3's boxes with the pair network raises F1 on three of four sets",
             fontsize=12.5, color=INK, weight="bold")
    fig.text(0.015, 0.915, "Held-out half of the benchmark, three examples per symbol type, a box counts only at the "
             "right place with the right name.\npn_S also saw other sheets of the floor-plan and P&ID datasets in "
             "training; pn_U saw none of the four sets.", fontsize=8.5, color=SOFT, va="top")
    bar = 0.24
    for si, (name, colour) in enumerate(methods):
        for ii, s in enumerate(sets):
            r = next(r for r in rows if r["kind"] == "f1" and r["set"] == s and r["method"] == name)
            y = ii + (si - 1) * (bar + 0.03)
            a1.barh(y, float(r["value"]), height=bar, color=colour, linewidth=0)
            a1.text(float(r["value"]) + 0.012, y, r["value"], va="center", ha="left", fontsize=7,
                    color=SOFT if colour == GREY else INK)
        r = next(r for r in rows if r["kind"] == "name_first" and r["method"] == name)
        a2.barh(si, float(r["value"]), height=0.55, color=colour, linewidth=0)
        a2.text(float(r["value"]) + 2, si, r["value"] + "%", va="center", ha="left", fontsize=8,
                color=SOFT if colour == GREY else INK)
    a1.set_yticks(range(len(sets)))
    a1.set_yticklabels([s.replace("All four sets", "All four sets\n(pooled)") for s in sets], fontsize=8.5, color=INK)
    a1.set_ylim(len(sets) - 0.5, -0.5)
    a1.set_xlim(0, 1.0)
    a1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_xlabel("F1 (0 to 1)", fontsize=8.5, color=SOFT)
    a1.set_title("F1 by drawing set", loc="left", fontsize=9.5, color=INK)
    a2.set_yticks(range(len(methods)))
    a2.set_yticklabels(["SAM 3 alone", "+ pn_U", "+ pn_S"], fontsize=8.5, color=INK)
    a2.set_ylim(len(methods) - 0.5, -0.5)
    a2.set_xlim(0, 115)
    a2.set_xticks([0, 25, 50, 75, 100])
    a2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    a2.set_xlabel("Symbols whose right name ranks first", fontsize=8.5, color=SOFT)
    a2.set_title("Right name first, all sets", loc="left", fontsize=9.5, color=INK)
    for ax in (a1, a2):
        ax.tick_params(length=0, labelsize=8, colors=SOFT)
        ax.tick_params(axis="y", colors=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in methods]
    fig.legend(handles, [n for n, _ in methods], ncol=3, frameon=False, fontsize=8, loc="upper left",
               bbox_to_anchor=(0.01, 0.835), handlelength=1.2)
    out = DOCS / "results_by_set.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def screenshot(R, shot_python):
    """The Check screen of the app, with the saved search loaded as a finished count. No search is run."""
    import server as SV
    from http.server import ThreadingHTTPServer

    E, pick, rev = R["E"], R["pick"], R["rev"]
    E.put(E.WORK / "project.json", json.dumps({
        "sheets": [{"path": R["meta"]["path"], "page": 1, "display": "usace_sac_small.pdf"}], "cur": 0, "settings": {},
        "items": [{"id": "door0001", "name": "Double door", "color": ["#9bd4ff", "#1f6fc0"],
                   "pick": {k: pick[k] for k in ("sheet", "cx", "cy", "w", "h", "angle")}, "job": JOB,
                   "status": "check", "confirmed": False, "manual": [], "err": None}]}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    SV.PORT, SV.OK_HOSTS = port, {f"127.0.0.1:{port}", f"localhost:{port}"}
    srv = ThreadingHTTPServer(("127.0.0.1", port), SV.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = DOCS / "app_check_screen.png"
    try:
        subprocess.run([shot_python, str(ROOT / "scripts" / "screenshot_app.py"), f"http://127.0.0.1:{port}/",
                        str(out)], check=True)
    finally:
        srv.shutdown()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--screenshot", action="store_true", help="also take the screenshot of the app's Check screen")
    ap.add_argument("--shot-python", default=sys.executable, help="a Python that has Playwright (default: this one)")
    a = ap.parse_args()
    for p in (SHEET, SEARCH, TRUTH, DATA / "results.csv"):
        if not p.is_file():
            sys.exit(f"missing {p.relative_to(ROOT)}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"]})
    work = Path(tempfile.mkdtemp(prefix="dvs_fig_"))
    try:
        R = review(work)
        out, facts = fig_how(plt, R)
        print(out.relative_to(ROOT), facts)
        print(fig_results(plt).relative_to(ROOT))
        if a.screenshot:
            print(screenshot(R, a.shot_python).relative_to(ROOT))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
