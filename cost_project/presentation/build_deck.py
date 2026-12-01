"""Rebuild the presentation (COST_Prediction_Bot.pptx) from the executed notebook, the newest forward run and the ledger.

    python build_deck.py                 # uses ../../COST_Research_Pipeline.ipynb

Read-only for research files: it reads the notebook outputs, results/forward_*_summary.json and blockchain_ledger.json,
and writes only inside this folder (images/, rendered/, deck_numbers.json, the .pptx).
Each slide in deck_src/slides is the same HTML as the online deck; {{FIELDS}} are filled from the files above,
the slide is rendered at 1920x1080 by headless Chrome and placed full-page in the .pptx with its speaker notes.
Images: review chart = the PNG output of notebook §11h.2; ledger = a screenshot of the §13.4 cell output.
The four final-test images are fixed (the final test is locked and run once).
"""
import glob
import html
import json
import os
import re
import subprocess
import sys
import time

from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
COST = os.path.dirname(HERE)
ROOT = os.path.dirname(COST)
SRC = os.path.join(HERE, "deck_src")
IMG = os.path.join(HERE, "images")
OUT = os.path.join(HERE, "rendered")
PPTX = os.path.join(HERE, "COST_Prediction_Bot.pptx")
ORDER = ["cover", "summary", "protocol", "architecture", "finaltest", "insight", "acc-highlight", "acc-winrate",
         "review", "ledger", "demo", "limits", "close"]
CHROME = next((p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                           r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                           r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p)), None)
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FONTS = ('<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400..700&family=Inter:wght@400;600'
         '&family=JetBrains+Mono&display=swap" rel=stylesheet>')
RESET = ("*{margin:0;box-sizing:border-box} body{margin:0} section{width:1920px;height:1080px;position:relative;"
         "overflow:hidden} aside{display:none} .rise,.fade,.slide{animation:none!important;opacity:1!important;"
         "transform:none!important} .pg::after,.pg::before{content:none!important}")
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
         "November", "December"]


def short(d):            # "2026-11-25" -> "25 Nov"
    y, m, dd = d[:10].split("-"); return f"{int(dd)} {MON[int(m) - 1]}"


def long(d):             # "2026-11-25" -> "25 November"
    y, m, dd = d[:10].split("-"); return f"{int(dd)} {MONTH[int(m) - 1]}"


def cell_index(nb, starts):
    hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "".join(c["source"]).startswith(starts)]
    if len(hits) != 1:
        raise SystemExit(f"notebook cell starting with {starts!r}: found {len(hits)}, expected 1")
    return hits[0]


def trim(im, pad=24):
    im = im.convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if box:
        l, t, r, b = box
        im = im.crop((max(0, l - pad), max(0, t - pad), min(im.width, r + pad), min(im.height, b + pad)))
    return im


def chrome_shot(page_html, png, w=1500, h=5000, scale=1.5):
    p = png[:-4] + ".html"
    open(p, "w", encoding="utf-8").write(page_html)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={scale}",
                    f"--window-size={w},{h}", "--virtual-time-budget=4000", f"--screenshot={png}",
                    "file:///" + p.replace("\\", "/")], capture_output=True, timeout=180, creationflags=NOWIN)
    os.remove(p)
    if not os.path.exists(png):
        raise SystemExit(f"Chrome produced no screenshot for {png}")


def notebook_images(nb_path):
    """Screenshots of two notebook cells, exactly as the notebook shows them (outputs only, no code):
    review.png = first output of §11h.2 (portfolio chart of the review window); ledger.png = §13.4 ledger cell."""
    nb = json.load(open(nb_path, encoding="utf-8"))
    i = cell_index(nb, "# 11h.2 Portfolio")
    j = cell_index(nb, 'BC = os.path.join(ROOT, "blockchain_ledger.json")')
    if not any("image/png" in o.get("data", {}) for o in nb["cells"][i].get("outputs", [])):
        raise SystemExit("§11h.2 has no chart output: was the notebook executed?")
    tmp = os.path.join(OUT, "_nb")
    os.makedirs(tmp, exist_ok=True)
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "html", "--no-input", "--output-dir", tmp, "--output",
                    "full", nb_path], capture_output=True, timeout=600, creationflags=NOWIN, check=True)
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(open(os.path.join(tmp, "full.html"), encoding="utf-8").read(), "html.parser")
    cells = soup.body.select("div.jp-Cell")
    if len(cells) != len(nb["cells"]):
        raise SystemExit(f"HTML export has {len(cells)} cells, notebook {len(nb['cells'])}")
    extra = ("<style>body{background:#fff;margin:0;padding:18px 24px;width:1452px} .jp-InputPrompt,.jp-OutputPrompt"
             "{display:none!important} .jp-Cell{padding:0!important} .jp-RenderedHTMLCommon table{font-size:15px}</style>")
    review = cells[i]
    outs = review.select("div.jp-OutputArea-child")
    for o in outs[1:]:                      # keep only the first output: the portfolio chart
        o.decompose()
    for name, cell in (("review", review), ("ledger", cells[j])):
        page = (f"<!doctype html><html>{soup.head}{extra}<body class='{' '.join(soup.body.get('class', []))}' "
                f"data-jp-theme-light='true'><main>{cell}</main></body></html>")
        raw = os.path.join(tmp, name + "_raw.png")
        chrome_shot(page, raw)
        trim(Image.open(raw)).save(os.path.join(IMG, name + ".png"), optimize=True)
    for f in glob.glob(os.path.join(tmp, "*")):
        os.remove(f)
    os.rmdir(tmp)


def numbers():
    fs = sorted(glob.glob(os.path.join(COST, "results", "forward_*_summary.json")),
                key=lambda p: json.load(open(p, encoding="utf-8"))["data_end"])
    if not fs:
        raise SystemExit("no results/forward_*_summary.json")
    s = json.load(open(fs[-1], encoding="utf-8"))
    lb = s["review_window_all_strategies"]
    MAINK, BHK = "Track C · LSTM + 4 agents", "v2 Buy & Hold (headline)"   # main strategy since 1 Dec 2026; B&H = benchmark
    head = lb[MAINK]
    end = head["end"]
    nice = {BHK: "Buy-and-hold (the pre-registered benchmark)", "rule · atr_breakout": "the ATR breakout rule", "SMA50 vol-target": "SMA50 vol-target", "Donchian 20/10": "Donchian"}

    def name(k):
        return nice.get(k, k.replace("rule · ", "").replace("_", " ") + " rule" if k.startswith("rule · ") else k)
    tied = sorted((name(k) for k, v in lb.items() if k != MAINK and abs(v["final_usd"] - head["final_usd"]) < 1),
                  key=lambda x: not x.startswith("Buy"))
    if tied:
        tk, td = "Tied", f"{' and '.join(tied[:3])}: the same path as Track C. Nothing beat it."
    else:
        k, v = max(((k, v) for k, v in lb.items() if k != MAINK), key=lambda kv: kv[1]["final_usd"])
        tk, td = "Runner-up", f"{name(k)}: {v['return_%']:+.1f}%."
    A, B = lb["Track A · agents + judge"], lb["Track B · vol-targeted"]
    ad = ("Track A never bought: HOLD was its most likely class every day." if A["trades"] == 0
          else f"Track A: {A['return_%']:+.1f}%.")
    chain = json.load(open(os.path.join(ROOT, "blockchain_ledger.json"), encoding="utf-8"))
    btype = lambda b: b["data"].get("block_type") or "DECISION+FILL"
    last_dec = max(b["data"]["datetime"] for b in chain if "DECISION" in btype(b))
    rw = s.get("review_window", {})
    closes = rw.get("end", "2026-11-30")
    now = time.gmtime()
    run = f"{now.tm_year:04d}-{now.tm_mon:02d}-{now.tm_mday:02d}"
    v = {
        "END_SHORT": short(end), "END_LONG": long(end), "RUN_SHORT": short(run), "RUN_LONG": long(run),
        "HEAD_USD": f"${head['final_usd']:,.0f}", "HEAD_RET": f"{head['return_%']:+.1f}%",
        "HEAD_M": f"${head['final_usd'] / 1e6:.3f}M", "HEAD_MW": f"{head['final_usd'] / 1e6:.3f}",
        "TIED_K": tk, "TIED_D": td, "AB_D": f"{ad} Track B: {B['return_%']:+.1f}%.",
        "WINDOW_STATE": (f"window closed {short(closes)}" if rw.get("complete") else f"window closes {short(closes)}"),
        "BLOCKS": str(len(chain)), "LAST_DEC": short(last_dec), "NEXT_IDX": str(len(chain)),
    }
    for n, b in zip((1, 2, 3), chain[-3:]):
        v[f"B{n}_K"] = f"#{b['index']} · {btype(b)} · {short(b['data']['datetime'])}"
        v[f"B{n}_H"] = b["hash"][:12] + "…"
    v["_source"] = {"forward_summary": os.path.relpath(fs[-1], ROOT), "data_end": s["data_end"],
                    "review_end": end, "ledger_blocks": len(chain), "ledger_tip": chain[-1]["hash"]}
    return v


def fill(tpl, v):
    for k in ("finaltest_chart", "drawdown", "accuracy", "acc_win", "review", "ledger"):
        tpl = tpl.replace("{{IMG_" + k + "}}", "file:///" + os.path.join(IMG, k + ".png").replace("\\", "/"))
    for k, x in v.items():
        if not k.startswith("_"):
            tpl = tpl.replace("{{" + k + "}}", html.escape(x, quote=False))
    left = re.findall(r"\{\{\w+\}\}", tpl)
    if left:
        raise SystemExit(f"unfilled fields: {left}")
    return tpl


def render(v):
    css = open(os.path.join(SRC, "deck.css"), encoding="utf-8").read()
    os.makedirs(OUT, exist_ok=True)
    out = []
    for n, sid in enumerate(ORDER, 1):
        sec = fill(open(os.path.join(SRC, "slides", sid + ".html"), encoding="utf-8").read(), v)
        sec = sec.replace('<p class="pg"></p>', f'<p class="pg">{n:02d}</p>')
        notes = re.search(r"<aside>(.*?)</aside>", sec, re.S)
        notes = html.unescape(re.sub(r"<[^>]+>", "", notes.group(1))).strip() if notes else ""
        page = f"<!doctype html><html><head><meta charset=utf-8>{FONTS}<style>{css}\n{RESET}</style></head><body>{sec}</body></html>"
        png = os.path.join(OUT, f"{n:02d}_{sid}.png")
        chrome_shot(page, png, w=1920, h=1080, scale=1)
        im = Image.open(png)
        if im.size != (1920, 1080):
            im.crop((0, 0, 1920, 1080)).save(png)
        out.append((png, notes))
    return out


def write_pptx(slides, v):
    from pptx import Presentation
    from pptx.util import Emu
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)      # 16:9
    for png, notes in slides:
        s = prs.slides.add_slide(prs.slide_layouts[6])
        s.shapes.add_picture(png, 0, 0, width=prs.slide_width, height=prs.slide_height)
        s.notes_slide.notes_text_frame.text = notes
    prs.core_properties.title = "COST Prediction Bot"
    prs.core_properties.subject = f"Review window to the {v['END_LONG']} close; rebuilt automatically {v['RUN_LONG']}"
    tmp = PPTX[:-5] + ".tmp.pptx"
    prs.save(tmp)
    try:
        os.replace(tmp, PPTX)
        return PPTX
    except PermissionError:                          # the file is open in PowerPoint: keep it, write a dated copy
        alt = PPTX[:-5] + f"_{v['_source']['review_end']}.pptx"
        os.replace(tmp, alt)
        return alt


def build(nb_path=os.path.join(ROOT, "COST_Research_Pipeline.ipynb")):
    if not CHROME:
        raise SystemExit("Chrome / Edge not found: cannot render slides")
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    notebook_images(nb_path)
    v = numbers()
    path = write_pptx(render(v), v)
    json.dump({**{k: x for k, x in v.items() if not k.startswith("_")}, **v["_source"], "pptx": os.path.relpath(path, ROOT)},
              open(os.path.join(HERE, "deck_numbers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return path, v


if __name__ == "__main__":
    p, v = build(*sys.argv[1:])
    print("deck written:", p, "| review to", v["END_LONG"], "|", v["HEAD_USD"], v["HEAD_RET"], "| blocks", v["BLOCKS"])
