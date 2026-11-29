# Prompt: build a notebook-backed presentation

> Copy everything below this line into the other Claude chat. Replace the `<...>` placeholders.

---

You are helping me build the final presentation of my data-science project, <PROJECT>. The evidence is the Jupyter notebook <NOTEBOOK.ipynb>. The talk lasts <15> minutes. This recipe has worked well before, so follow it. Show me the slide outline first, then the full deck.

## Ground rules
- **Never invent numbers.** Every figure on a slide must come from a notebook output or a results file you have actually read. If a number is missing, tell me; don't guess.
- **Don't modify the notebook.** Read its saved outputs. If they are stale or missing, tell me before re-running anything. If I approve a re-run, back up the notebook and execute it into a copy:
  `python -m nbconvert --to notebook --execute --output <NB>_run <NB>.ipynb`
- **Be honest on the slides.** If no model beat the baseline, say so plainly. Never present a backtest as real results.
- **Leave the cover placeholders visible** ([Your name] · [Course] · [Professor] · [Date]) until I give them.

## Step 1: Read the notebook and pick the evidence
- List the sections and the key outputs: data, method/splits, models, final results, accuracy, and any risk or robustness checks.
- Give me a short list of "screenshot candidates": cell (found by the first line of its source, not by index), what it shows, and why it matters.

## Step 2: Screenshots straight from the notebook
- **Export once, without code:** `python -m nbconvert --to html --no-input --output-dir shots --output full <NB>.ipynb`
- **Isolate each cell:** with BeautifulSoup, take `soup.body.select("div.jp-Cell")[i]` (same count as the notebook cells). Wrap it in the export's `<head>` plus this CSS: white background, 1452px width, input/output prompts hidden, tables at 15px.
- **Screenshot with headless Chrome:**
  `chrome --headless=new --hide-scrollbars --force-device-scale-factor=1.5 --window-size=1500,5000 --screenshot=out.png file:///...`
- **Trim the white margin** with PIL: `ImageChops.difference` against white, then crop the bounding box with about 24px padding.
- **Keep one output only** when a cell has several (chart + table): delete the other `div.jp-OutputArea-child` elements first.
- **Crop to what the audience must read.** A full results table is unreadable on a slide. A chart-only crop, with the key numbers written beside it in large text, works much better.

## Step 3: The deck
**Format:** use the Artifact tool. Call `quickstart` with intent `slides` and use the Slides type.
- Each slide is one `<section>` HTML file with an `<aside>` holding the speaker notes.
- One shared `deck.css`.
- Screenshots uploaded as assets.

**Length: about 13 slides, no appendix.** A 46-slide deck with an appendix was rejected as too long, and a short deck without screenshots was rejected too. What worked was a short deck with the screenshots inside the main slides. Suggested order:
1. Cover
2. Project in one slide (4 KPI cards and an honest one-line verdict)
3. Method: time split (train / validation / test)
4. Architecture: models and pipeline
5. Final test results
6. Key finding
7. ★ Accuracy vs baseline (the most important slide)
8. Accuracy of each model and strategy (win rate or per-model table)
9. Latest or extra result
10. Robustness / integrity checks
11. Demo or example (if there is one)
12. Limitations
13. Close / takeaways

**Time-split slide:** show each split as a proportional bar with its **percentage of the data**, its dates and its row count.

**Evidence slides:**
- Use two layouts: **wide** (screenshot on top, 3 short points under it) and **side** (screenshot left, 3 points right).
- The eyebrow names the notebook section, e.g. "notebook §11.2". The footer says the image comes from the notebook.
- Point titles are 1–3 words. Each point is one sentence with **one bold number**.

**Accuracy:**
- Show every model's accuracy **next to its naive baseline** (majority class, "always up"), on the same dates. Also show balanced accuracy or macro-F1 if the notebook has them.
- Highlight the most important one on a dark slide with 4 big KPI cards (e.g. "52.4% vs 61.2% majority class") and the notebook chart under them.
- For trading strategies, show the win rate of closed trades, and say that a high win rate is not the same as high profit.

**Design:**
- **A distinctive palette, not default blue.** One that worked: deep teal ink `#0F2A2B`, warm paper `#F7F2E8`, amber accent `#F2A33A`, teal `#1F7A74`. Check text contrast on dark slides.
- **Fonts:** Space Grotesk for titles, Inter for body text, a monospace font for code or hashes.
- **Type scale:** 60px titles, 24–30px body, KPI numbers 64–88px. Nothing smaller than 20px.
- **Content:** one idea per slide, short sentences.

**Speaker notes:** every slide gets notes in plain spoken sentences: what to say, what to point at, and in what order. Time it so the whole talk fits <15> minutes.

## Step 4: Check before showing me
- Render each slide at 1920×1080: wrap the `<section>` in a page with `deck.css`, take a headless Chrome screenshot, then look at a contact sheet of all slides.
- Fix text overflow, wrapped labels, unreadable tables and low-contrast text.
- Then give me:
  - the deck link;
  - a one-line summary per slide;
  - which numbers came from which notebook cell;
  - anything you could not verify.
