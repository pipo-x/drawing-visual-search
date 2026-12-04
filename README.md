# Drawing visual search

Box one thing on a construction drawing and find the other things that look like it, on every sheet you loaded.
It is a local browser app built on [SAM 3](https://github.com/facebookresearch/sam3) plus a small trained checker.

![The app's Check screen: nine double doors ticked under "Looks the same", two pictures under "Not sure", 80 left out](docs/app_check_screen.png)
<sub>The Check screen after one double door was boxed on a U.S. Army standard design (School Age Center, sheet
A-102). The boxes are a saved SAM 3 search loaded into the app; no search was run for this picture. It shows the
first sort, before any ticking, on one sheet; it says nothing about how often the groups are right (see Results).</sub>

**This was an exploratory project.** The point was to see how SAM 3 performs on construction drawings. What I found,
with the numbers and what failed, is in [FINDINGS.md](FINDINGS.md). Finding symbols can be done with much smaller
models than SAM 3. I will do that later and publish it as a separate repository.

It is a **visual search** tool, not only a symbol finder. You box one example and it looks for the other things that
look like it. That works for symbols, and the same mechanism can be pointed at other repeated things, such as rooms of
one kind, desks or other furniture. What was measured is narrower than that: see [Results](#results).

## What it does

1. **Add drawings.** PDF pages or images, as many sheets as you like. They are rendered on your computer.
2. **Box one example.** Drag a box around one thing on one sheet. The box can be resized and turned.
3. **Search.** SAM 3 reads every sheet in 1,008 px pages, with your example pasted on top of each page, and returns
   boxes with a score.
4. **Check.** A small pair network compares every found box with your example and sorts them into three groups:
   *Looks the same* (ticked for you), *Not sure* and *Looks different* (left out). You tick or untick pictures.
5. **Export.** Every sheet with the kept marks highlighted, as pictures and one PDF, and the counts as CSV.

The page is laid out as a quantity take-off: a list of named items, a count per sheet, a marked-up set. It uses the
word "symbol" throughout.

No SAM 3 weights are in this repository. You get them from their official page under their own licence
([Quick start](#quick-start)).

## Results

Everything below was measured on **symbols** in four public drawing sets: floor plans (FloorPlanCAD), the electrical
sheets of one school project, a second electrical drawing, and synthetic piping diagrams (Dataset-P&ID). No number
comes from a private drawing.

**1. SAM 3 alone, one example, one symbol type at a time** (14 November 2026; 81 symbol types, 2,329 symbols, 4,547
pages; the example comes from another sheet of the same project):

| Score cut-off | Symbols found | Wrong boxes |
|---|---:|---:|
| 0.3 | 90% | 49,855 |
| 0.5 | 70% | 11,909 |
| 0.7 | 32% | 2,087 |

5 of the 81 types worked with SAM 3 alone. 64 more reached 90% found only with many wrong boxes. 12 never reached 90%.
The floor-plan part of this run is understated by a bug found later (about 8% of its floor-plan symbols sat on sheets
that were skipped as blank).

**2. SAM 3 boxes, then the pair network** (17 November 2026). All symbol types of a labelled sheet are asked at once
on the project's other sheets, and a box counts only at the right place **with the right name**. TEST half of the
benchmark, read once: 113 sheet reads, 1,946 symbols. Each drawing set at the cut-off chosen on the other half:

| Method | Examples per type | Precision | Recall | F1 | Average F1 over types |
|---|---:|---:|---:|---:|---:|
| SAM 3 alone | 1 | 33% | 34% | 0.335 | 0.319 |
| SAM 3 alone | 3 | 41% | 39% | 0.397 | 0.354 |
| SAM 3 boxes + pair network `pn_U` | 3 | 69% | 56% | 0.614 | 0.510 |
| SAM 3 boxes + pair network `pn_S` (used by the app) | 1 | 73% | 53% | 0.612 | 0.517 |
| SAM 3 boxes + pair network `pn_S` (used by the app) | 3 | 75% | 62% | **0.676** | **0.577** |

The right name was the first choice for 81% of the symbols with `pn_S` and 76% with `pn_U`, against 55% for SAM 3's
own scores (three examples). `pn_U` was trained on no dataset the benchmark uses. `pn_S` also saw other sheets of two
of the benchmark's datasets (the FloorPlanCAD training split and Dataset-P&ID sheets 6 to 499), so its floor-plan and
P&ID figures are for symbol styles it has seen.

F1 by drawing set, three examples:

| Drawing set | Symbols | SAM 3 alone | + `pn_U` | + `pn_S` |
|---|---:|---:|---:|---:|
| Floor plans | 1,329 | 0.408 | 0.626 | 0.658 |
| Electrical, school project | 187 | 0.299 | 0.602 | 0.742 |
| Electrical, second drawing | 218 | 0.609 | 0.522 | 0.608 |
| P&ID (synthetic) | 212 | 0.226 | 0.647 | 0.790 |

![Bar charts: F1 by drawing set for SAM 3 alone and with each pair network, and the share of symbols whose right name ranks first](docs/results_by_set.png)
<sub>The two tables above as bars (TEST half, three examples). Blue is the pair network the app uses, orange the
one trained on none of these sets, grey SAM 3's own scores. On the second electrical drawing neither network beats
SAM 3 alone. One run each; no error bars.</sub>

**3. What the app's three groups hold** (18 November 2026). 138 single-type searches on the other half of the same
benchmark (the half used for choices, not the held-out one), 830 symbols to find, original SAM 3 boxes with score 0.30 or more (24,413 boxes), sorted by the pair
network `pn_S` exactly as the app does:

| Group in the app | Pair-network band | Boxes | Right | Share right | Share of all symbols |
|---|---|---:|---:|---:|---:|
| Looks the same (ticked for you) | Almost identical | 407 | 379 | 93% | 46% |
| | Very close | 185 | 144 | 78% | 17% |
| Not sure | Close | 259 | 83 | 32% | 10% |
| | A bit off | 652 | 67 | 10% | 8% |
| Looks different (left out) | Far off | 22,910 | 98 | 0.4% | 12% |

| Way to judge | Precision | Recall | F1 | Wrong boxes kept |
|---|---:|---:|---:|---:|
| Keep every box SAM 3 returned | 3% | 93% | 0.06 | 23,642 |
| Keep "Looks the same", touch nothing | 88% | 63% | 0.74 | 69 |
| A perfect reviewer who keeps or drops whole rows | 94% | 79% | 0.86 | 39 |

So without any checking the app's first count was right 88 times in 100 and held 63% of the symbols. The boxes in
this test came from pages that showed other symbol types' examples too, a noisier mix than the app's own pages.

**4. Furniture on floor plans.** The floor-plan set labels furniture as symbols, so "find the other chairs" was part
of test 1 (SAM 3 alone, one example, cut-off 0.5; understated as said above):

| Type | To find | Found | Wrong boxes |
|---|---:|---:|---:|
| Chair | 290 | 90% | 46 |
| Bed | 43 | 67% | 12 |
| Sofa | 19 | 63% | 25 |
| Table | 145 | 36% | 39 |
| Wardrobe | 19 | 16% | 1 |

Rooms of one kind, areas, and desks as such: **not measured**. The notes of this project record no trial on them.

### What this does not check

- **Anything that is not a repeated symbol.** Rooms and areas were never scored.
- **Your drawings.** Four public sources: one project each for the two electrical sets, crops of one drawing standing
  in for a project on the floor plans, and a synthetic P&ID set.
- **The app end to end.** Tests 2 and 3 score the two models on saved boxes. No test measured a person using the page.
- **Unlabelled copies.** The answer keys are the datasets' own labels. A box on a real copy the dataset did not label
  counts as wrong, and floor-plan "types" are categories whose copies can be drawn differently from the example.
- **One box as the only input, in test 2.** Each type's examples there are picked from a fully labelled sheet.
- **Scans and photos.** All test sheets are clean CAD renders.
- **Reruns.** Each figure is one run. The TEST half was read once.

## Quick start

You need Python 3.12 (the version used), the [poppler](https://poppler.freedesktop.org/) tools `pdftoppm` and
`pdfinfo` to open PDFs, and about 11 GB of memory for SAM 3. It was built and run on an Apple M4 laptop (MPS). An
NVIDIA GPU is used when PyTorch sees one; that path of the local app is untested.

```bash
git clone https://github.com/pipo-x/drawing-visual-search
cd drawing-visual-search
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install poppler          # macOS. Debian / Ubuntu: sudo apt install poppler-utils
```

**Get the SAM 3 checkpoint.** It is gated by its authors and is not downloaded by any package here.

1. Open the model page <https://huggingface.co/facebook/sam3>, sign in, and request access. Its authors review the
   request.
2. Once access is granted, download the file `sam3.pt` (3.45 GB) from that page. Do not take it from a mirror.
3. Put it at `weights/sam3.pt`. The copy used here had this SHA-256 in November 2026:
   `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` (check yours with `shasum -a 256 weights/sam3.pt`).

The code loads that file through Ultralytics' `SAM3SemanticPredictor`, with `torch.load(..., weights_only=True)`.

**Check the install without the model** (optional, a few seconds each):

```bash
python tests/test_rotate.py       # the turned-box cut-out, on a drawing made by the test
python tests/test_no_model.py     # opens the sample sheet, groups made-up boxes, writes an export
```

**Start the app:**

```bash
bash run.sh                       # then open http://127.0.0.1:8860/
```

In the page:

1. **Add drawings**: browse to your files or drop them on the window. A sample sheet is in
   `examples/ACP-STDEL101_lighting_plan.pdf`. For a PDF with several pages, type which pages ("all", or "1-4, 7").
2. **Count a symbol**, then drag a box around one example. Name it and press **Count it**. The page first says how
   long the search will take. Several searches wait their turn.
3. When it is done, press **Check**. Click a picture to tick or untick it, or the box at the start of a row for the
   whole row. Hover to see where it sits. Then **Confirm**.
4. On the drawing, click a mark to take it off, or use **Add one by hand** for the ones it missed.
5. **Quantities**, then **Save drawings and quantities**: `all_sheets.pdf`, `quantities.csv`, `marks.csv`,
   `takeoff.json` and one picture per sheet, under `app/work/exports/`.

Settings (the sliders button): which checkpoint, the size the sheet is searched at, the lowest SAM 3 score kept
(default 0.30), 16-bit numbers (on), and "read each sheet once, reuse it" (off).

**How long it takes.** On an Apple M4 laptop a search page takes about 2.5 s plus 0.75 s per example with 16-bit
numbers (3.4 s plus 0.96 s without). For a 60 px example on the sample sheet the app estimates 80 pages and about
four minutes. Loading the model the first time takes about a minute.

Everything the app writes (rendered sheets, uploads, searches, exports) is under `app/work/`. Delete that folder to
remove every trace of the drawings you opened. The server listens on 127.0.0.1 only and refuses requests from other
sites.

### Optional: run the search on a rented GPU

`app/remote_gpu.py` runs the same search step on [Modal](https://modal.com) with your own account and your own copy
of `sam3.pt`. The pages of your sheets are sent there for the search. The setup commands are at the top of that file.
Then start the app with `DVS_REMOTE_PYTHON=/path/to/a/python/that/has/modal bash run.sh` and choose "Rented GPU" in
Settings. In one test a 48-page search took 17 s on one L40S against 160 s on the laptop, with the same boxes.
**Cost:** while the page is open with "Rented GPU" selected it keeps one GPU running.

## How it works

![Four panels and three rows of thumbnails: the boxed double door, one search page, SAM 3's 91 boxes coloured by group, and the 9 ticked marks](docs/how_it_works.png)
<sub>One search, step by step, on the U.S. Army sheet `examples/usace_sac_small.pdf`: the example, one search page,
the 91 boxes SAM 3 kept, sorted by the pair network, and the marks the app ticks first (9, all on double doors). SAM
3 had boxed 41 of the sheet's 43 doors, but the example is a double door, so the single doors land in "Looks
different". The SAM 3 boxes come from a saved run that read the sheet at full size (the app would first shrink it so
the example is about 80 px); the sort is the app's own code. One sheet, one example: not a measurement.</sub>

- **The search page.** SAM 3 takes an example box only on the picture it is reading. So the example is cut out and
  pasted in a white strip on top of every 1,008 px page, a piece of the sheet goes below, and SAM 3 is asked "find
  more like this box". Boxes under the strip are kept. This is why an example from one sheet can search another.
- **Sheet size.** When the example is longer than 90 px, the sheet is shrunk so that it is about 80 px, which cuts
  the number of pages. Blank pages are skipped.
- **The pair network** (`pairnet/`, 0.64 million weights, 2.5 MB). Two crops go through the same small CNN; a head
  says how likely they show the same thing. The example is tried in 8 poses (4 turns, mirrored or not), so a turned
  or mirrored copy still matches. SAM 3's score is used only to decide which boxes are kept at all (0.30 by default).
- **Groups.** Found boxes are put in bands by that likeness (0.995, 0.98, 0.90, 0.50). Inside a band, boxes that look
  like each other form a row, so one click can keep or drop a whole look-alike family.

## Files

| Path | What |
|---|---|
| `run.sh` | Starts the local server. |
| `app/engine.py` | Renders sheets, builds the search pages, runs SAM 3. |
| `app/looks.py`, `app/review.py` | The pair network on the found boxes; bands, rows, pictures, exports. |
| `app/server.py`, `app/index.html` | The local web server and the page. |
| `app/remote_gpu.py`, `app/bridge.py` | Optional: the search step on a rented GPU. |
| `pairnet/pn_lib.py` | The pair network and its crop rules. |
| `pairnet/weights/pn_S.pt`, `pn_U.pt` | Its weights, 2.5 MB each. The app uses `pn_S.pt`. |
| `pairnet/build_cache.py`, `pairnet/train.py` | How the weights were made. The datasets are not included. |
| `eval/` | The benchmark run and the scorers behind the tables above. The benchmark is not included. |
| `tests/` | Two checks that need no model. |
| `examples/` | Two public sheets: the one to try, and the one the pictures are made from. |
| `scripts/make_figures.py`, `scripts/screenshot_app.py` | Rebuild the pictures in `docs/` from `docs/figure_data/` (a saved SAM 3 search, the sheet's door answer key, the numbers of the charts). No SAM 3 run. The screenshot needs Playwright. |
| `docs/` | The pictures in this README and the data they are drawn from. |
| `FINDINGS.md` | What SAM 3 does and does not do on drawings, with dates. |

**Reproducing the tables.** `eval/bench.py` describes the benchmark layout. With a benchmark in that layout:
`eval/sam_many.py` runs SAM 3 (heavy: the published run took about 9.5 GPU-session hours on two T4 GPUs),
`eval/infer_bench.py` names its boxes with the pair network, `eval/eval_halves.py` gives table 2,
`eval/name_acc.py` and `eval/label_rank.py` give the "right name first" shares, and `eval/review_bands.py` gives
table 3. The benchmark itself cannot be rebuilt from this repository alone: three of its four sets were read with
tools that are not included here.

## Data and licences

**This repository: [AGPL-3.0](LICENSE).** The code imports [Ultralytics](https://github.com/ultralytics/ultralytics)
to load and run SAM 3, and Ultralytics is AGPL-3.0.

**The two pair-network weight files are for research and non-commercial use only**, because of what they were trained
on:

| Training source | In | Terms as stated by the source |
|---|---|---|
| A pool of 253 block types from 51 public CAD files: US DoD fuel standard designs and US Veterans Affairs standard details (US federal works); Los Alamos National Laboratory standard details (copyright notice, published openly); a London planning application's drawings from the London Datastore and Autodesk's AutoCAD sample files (no reuse licence stated); the Schependomlaan data set (CC BY 4.0); `lendres/CAD-Support-Files` (MIT) | both | mixed, see left |
| [SESYD](http://mathieu.delalandre.free.fr/projects/sesyd/) synthetic electrical diagrams and floor plans | both | no licence stated |
| [CGHD](https://zenodo.org/records/17469897), hand-drawn circuit diagrams | both | CC BY 4.0 |
| [FloorPlanCAD](https://floorplancad.github.io/), training split | `pn_S` only | CC BY-NC 4.0 (annotations); the authors do not own the drawings |
| Dataset-P&ID (Digitize-PID), sheets 6 to 499 | `pn_S` only | no licence file with the original download |

No drawing, crop or label from these sets is in this repository. No private or client drawing was used to train
either file.

### Licences of what this builds on

- **SAM 3** (Meta): the **SAM License**, <https://github.com/facebookresearch/sam3/blob/main/LICENSE>. It covers the
  model and its checkpoints, which you download yourself. Read it before you use the weights.
- **Ultralytics**: AGPL-3.0.
- **Datasets behind the measured numbers.** None is redistributed here.
  - FloorPlanCAD, test split: CC BY-NC 4.0 (non-commercial).
  - Dataset-P&ID (Paliwal et al., Digitize-PID, 2021): no licence file with the original download. The PID2Graph
    deposit that lists it as a source (<https://zenodo.org/records/14803338>) is CC BY-SA 4.0.
  - The school electrical sheets (a public standard school project of Brazil's education fund, FNDE) and the second
    electrical drawing: public downloads whose licence I have not recorded. No picture of them is shown.
- **The sample sheet** `examples/ACP-STDEL101_lighting_plan.pdf`: U.S. Army Corps of Engineers, Omaha District, Access
  Control Point standard design, sheet EL101, from the
  [USACE Centers of Standardization](https://mrsi.erdc.dren.mil/content/cos/). A US federal standard design, published
  openly; the sheet carries no copyright or distribution notice.
- **The sheet in the pictures** `examples/usace_sac_small.pdf`: U.S. Army Corps of Engineers, Centers of
  Standardization, School Age Center (small) standard design, September 2022, sheet A-102 overall floor plan, cropped
  (title block off). A US federal standard design, published openly; no copyright or distribution notice. Its door
  answer key (`docs/figure_data/usace_sac_small_truth.json`, 43 doors) was made for a separate door-counting project
  and checked by eye.

## Limits and what is next

- **SAM 3 is a heavy tool for this job.** It is a 3.45 GB model and takes seconds per page on a laptop. The
  symbol-finding task itself can be done with much smaller models. I will do that later and publish it as a separate
  repository.
- **SAM 3 alone is not enough.** From one example it boxes most copies and many other things, and it mixes up
  look-alikes. The app depends on the pair network and on a person checking.
- **One example does not stand for a category.** Doors, windows and stairs vary from copy to copy and were the worst
  types. For a category with a trained detector, the detector wins: see FINDINGS.md.
- **Symbols that differ by a small detail or by fill** (outlet types, P&ID instrument bubbles) are confused.
- **Small things.** An example under 6 px at the search size is refused. In the 14 November run, 59% of the symbols
  under 24 px had a box at any score.
- **A fine-tuned SAM 3 did better but is not included.** One pass of fine-tuning cut SAM 3's wrong boxes by 94% on
  the benchmark. That checkpoint is 3.45 GB and stays unpublished. The app has a slot for a checkpoint of your own
  (`weights/sam3_tuned.pt`).
- **Not tested on a clean machine.** The install steps were written from the working setup.

## Credits

Built on SAM 3 and run through Ultralytics:

- "SAM 3: Segment Anything with Concepts", arXiv:2511.16719. The full BibTeX entry is in the
  [SAM 3 repository](https://github.com/facebookresearch/sam3).
- [Ultralytics](https://github.com/ultralytics/ultralytics), which loads and runs the model.

Benchmark and training data: FloorPlanCAD (Fan, Zhu, Li, Zhu and Tan, "FloorPlanCAD: A Large-Scale CAD Drawing
Dataset for Panoptic Symbol Spotting", ICCV 2021); Dataset-P&ID (Paliwal, Jain, Sharma and Vig, "Digitize-PID", 2021);
SESYD; and CGHD, "A Public Ground-Truth Dataset for Handwritten Circuit Diagram Images". Links are in the tables above.

Code and tests: [pipo-x](https://github.com/pipo-x).
