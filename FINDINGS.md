# What SAM 3 does and does not do on drawings

Notes from three weeks of tests in November 2026. The question was narrow: box **one** example of something on a
drawing, and let [SAM 3](https://github.com/facebookresearch/sam3) find the others. Every number below comes from a
result file, a dated report or the dated working notes of these tests. All of it was measured on **symbols** in
public drawing sets. Rooms, areas, desks and other non-symbol targets were **not measured**.

The benchmark used from 14 November on has four public drawing sets:

| Set | What it is | Symbol types asked | Symbols |
|---|---|---:|---:|
| Floor plans | FloorPlanCAD test split; crops of one source drawing stand in for the sheets of one project | 27 | 2,965 |
| Electrical, school project | One public school project, 5 electrical sheets; each sheet labels the other four | 18 | 665 |
| Electrical, second drawing | One public electrical plan cut in a left and a right half; each half labels the other | 21 | 404 |
| P&ID | Dataset-P&ID, synthetic piping diagrams | 31 | 408 |

Counts are those of the 16 November run (97 types, 64 labelled sheets, 245 searched sheets, 4,442 symbols). The
14 November run asked fewer types per sheet (81 types, 2,329 symbols). The answer key is each set's own labels.

## 1. One example, SAM 3 alone: it finds most copies, and boxes many other things

**First probe, 13 November.** Doors on 6 public sheets (282 doors), one example door, no text:

| Score cut-off | Doors found | Wrong boxes |
|---|---:|---:|
| 0.5 | 65% | 478 |
| 0.3 | 94% | 2,310 |

A small detector trained for doors found all 282 with no wrong box on the same sheets.

Tried the same night, none of it helped:
- **Text.** The prompt "door" alone found 0%. Text plus the example was worse than the example alone.
- **"Not this" boxes.** With one positive example they shut the search down (1% found).
- **More examples.** On 16 door sheets (700 doors), 1 / 3 / 5 examples found 63% / 63% / 53% at cut-off 0.5, with
  1,167 / 906 / 565 wrong boxes. SAM 3 became more cautious, not better.
- **Enlarging the sheet two times.** Same found, more wrong boxes, four times the time.

**Benchmark, 14 November.** 81 symbol types, 2,329 symbols, 4,547 pages read. One example, searched on the project's
other drawings:

| Score cut-off | Symbols found | Wrong boxes |
|---|---:|---:|
| 0.3 | 90% | 49,855 |
| 0.5 | 70% | 11,909 |
| 0.7 | 32% | 2,087 |

- **5 of 81 symbol types work with SAM 3 alone** (at least 90% found with at most one wrong box per four right ones,
  at the best setting chosen after seeing the results). All five are compact, closed electrical symbols, and four of
  them occur fewer than 20 times.
- **64 more reach 90% found only with many wrong boxes.** They need a checker behind SAM 3.
- **12 never reach 90%.** All are floor-plan types, among them doors, windows, stairs and the toilet. A single door:
  21 of 45 found at 0.3.
- **An example from another sheet works as well as one from the same sheet**: 70% against 69% found at 0.5. The
  example is pasted into every page SAM 3 reads.
- **At a usable cut-off, most wrong boxes sit on another symbol.** At 0.5, 79% of the wrong boxes land on a different
  labelled symbol, often a look-alike.
- **At score 0.1 SAM 3 has a box on 96% of the symbols** (2,235 of 2,329), with 237,993 wrong boxes. So finding is
  mostly a scoring problem, not a missing-box problem.
- **The pasted example switches off SAM 3's page-level guard.** Its "is the thing on this page at all" score was 1.00
  on all 18,081 search pages, and 90% of those pages held no true copy.

The floor-plan figures of 14 November are too low: see section 3.

## 2. Many types at once: SAM 3 finds the places, not the names (15 to 16 November)

One page, one question per symbol type, each pointing at that type's example. 97 types, 4,442 symbols, 11,161 pages
read, then 2,661 floor-plan pages read again after the fix of section 3.

| | One example per type | Three examples |
|---|---:|---:|
| Symbols with a box from any question | 100% (4,432 of 4,442) | |
| The right name has the top score | 46% | 56% |
| The right name is in the top three | 77% | 82% |
| Found at cut-off 0.5, one name per spot | 36%, with 7,095 wrong boxes | 47%, with 7,053 wrong boxes |

- A typical symbol is offered 10 different names.
- Right name first by set, one example: floor plans 47%, school electrical 51%, second electrical 55%, P&ID 24%.
- Five examples were no better than three.
- One type per page instead of all types on one page: about 45% fewer wrong boxes to find half of the symbols (a
  sample of 66 types on 36 sheets).
- Read-out of the scores inside the example strip: a question scores its own boxed example 0.95, an unboxed copy of
  its own type 0.70, and an example of **another** type 0.44. SAM 3 answers "a symbol like these" more than "that
  symbol".

## 3. The blank-page bug (found 16 November)

Every run before 16 November skipped a page as blank when under 0.2% of its pixels were darker than 128. Floor plans
drawn in faint or thin grey lines fall under that.

- In the many-types run, 107 of 464 floor-plan pages were skipped, so 406 of the 2,965 floor-plan symbols (14%) were
  never looked at. After the fix, floor-plan symbols with a box went from 86% to 100%, and "right name first" over
  all sets from 42% to 46%.
- In the 14 November run, 52 of its 281 floor-plan sheets came back with no box. They hold 88 of its 1,086 floor-plan
  symbols (8%). That run was not repeated, so its floor-plan numbers, and the checker work built on its boxes
  (section 4, first and second checker; section 5), are understated by about that much.
- The other three sets lost nothing.

The rule is now: a page is blank only when under 0.05% of it is darker than 250. The app and `eval/sam_many.py` use it.

## 4. A checker behind SAM 3 (14 to 17 November)

Three checkers were tried. Only the last one is in this repository.

**First checker (14 to 15 November, not included).** A small network that re-scores SAM 3's boxes from SAM 3's own
box features and a few comparison numbers. It never adds a box. On symbol types it never trained on:

| Symbols found | Wrong boxes, by SAM 3's score | Wrong boxes, by the checker |
|---|---:|---:|
| 90% | 50,407 | 8,392 |
| 80% | 21,643 | 2,575 |
| 70% | 12,017 | 1,321 |

On 16 held-back types, read once: 94.0% found (498 of 530) with 1.98 wrong boxes per real one. It uses the whole
labelled sheet (up to 4 marked copies, and every other box there as a negative), so this is "one fully marked sheet",
not one box.

**Second checker (15 November, not included).** Boosted trees on the first checker's kept boxes. Average over symbol
types, strict rule (a second box on a found symbol counts as wrong):

| Stage | Recall | Precision | F1 |
|---|---:|---:|---:|
| First checker | 68.3% | 65.9% | 63.7% |
| Second checker | 75.2% | 76.5% | 72.0% |

Then it stopped. A cut-off per search, a small classifier per search, patch-by-patch comparison, a learned
"same or different" network on a frozen image model's features, and bigger trees all stayed within noise of 72%.
A pilot in which a general vision-language model looked at each kept box next to the example reached 79.8%.

**Benchmark label problems hold the average down.** After that review, F1 by set was 99% (second electrical), 95%
(P&ID), 63% (school electrical) and 60% (floor plans). FloorPlanCAD labels are categories: copies of one "type" are
drawn differently from the example. The school sheets hold real copies that are not labelled (the review flagged 59).
On P&ID sheets the outline of an instrument bubble matters, while the text inside changes on every copy.

**Pair network (17 November, included: `pairnet/`).** A small Siamese network that answers "do these two crops show
the same symbol?", trained on labelled public sets and never on a benchmark drawing. It is asked on SAM 3's boxes at
score 0.1 or more, and the name of a box is the type whose example it resembles most. TEST half of the benchmark,
read once (113 reads, 1,946 symbols), each drawing set at the cut-off chosen on the DEV half:

| Method | Examples per type | Found | Wrong boxes | F1 | Average F1 over types |
|---|---:|---:|---:|---:|---:|
| SAM 3 alone | 1 | 655 | 1,306 | 0.335 | 0.319 |
| SAM 3 alone | 3 | 756 | 1,107 | 0.397 | 0.354 |
| SAM 3 boxes + pair network `pn_U` | 1 | 908 | 506 | 0.540 | 0.444 |
| SAM 3 boxes + pair network `pn_U` | 3 | 1,080 | 492 | 0.614 | 0.510 |
| SAM 3 boxes + pair network `pn_S` | 1 | 1,031 | 390 | 0.612 | 0.517 |
| SAM 3 boxes + pair network `pn_S` | 3 | 1,205 | 413 | 0.676 | 0.577 |
| Sparse stamps (below) | 1 | 901 | 3,670 | 0.277 | 0.412 |

- `pn_U` saw no dataset the benchmark uses. `pn_S` also saw the FloorPlanCAD **training** split and Dataset-P&ID
  sheets 6 to 499 (the benchmark uses the test split and sheets 0 to 5): other sheets, same symbol styles.
- Right name first, three examples: `pn_S` 81%, `pn_U` 76%, SAM 3's own scores 55%. On P&ID: 91% (`pn_S`) against 25%.
- Wrong boxes include real copies the datasets did not label.

**Sparse stamps (17 November, comparison only, code not included).** A different idea: rebuild each piece of drawing
from a small vocabulary of stamps (the example of each symbol type, plus line pieces), each turned, mirrored or
scaled, with a price on every stamp used. F1 by set on the TEST half:

| Set | Sparse stamps | SAM 3 alone, 3 examples | SAM 3 + `pn_S`, 3 examples |
|---|---:|---:|---:|
| Electrical, second drawing | 0.79 | 0.61 | 0.61 |
| Electrical, school project | 0.60 | 0.30 | 0.74 |
| P&ID | 0.54 | 0.23 | 0.79 |
| Floor plans | 0.20 | 0.41 | 0.66 |

The stamps beat SAM 3 alone where a symbol is drawn exactly like its example (electrical, P&ID) and lose on floor
plans. With the pair network on top of SAM 3, only the second electrical drawing is still won by the stamps.

## 5. Fine-tuning SAM 3 (16 to 17 November, weights not included)

One pass of Meta's fine-tuning recipe over 14,059 training pages made from public CAD files, two public synthetic
sets, one public circuit set and pasted synthetic pages. SAM 3 alone, same benchmark as section 1 (2,329 symbols, the
old blank-page rule for both models):

| | Original | Fine-tuned |
|---|---:|---:|
| Symbols with a box at any kept score | 2,235 (96.0%) | 2,153 (92.4%) |
| Wrong boxes at any kept score | 237,993 | 15,343 |
| F1 at cut-off 0.61 | 28.2% | 64.9% |
| Floor-plan symbols with a box | 993 of 1,086 | 916 of 1,086 |

- Wrong boxes fell by 94%. Some reach was lost, mostly on floor plans.
- The half-way checkpoint scored F1 61.1% at 0.61 against 64.9% at the end of the pass: no sign of overfitting in
  those two points.
- Doors stay a category problem. On 4 public sheets (127 doors) the fine-tuned model alone reached F1 53.6% at its
  best cut-off (original: 28.6%). A detector trained for doors, followed by a reviewing agent, reached 98.4% on the
  same sheets. One example does not stand for a category.

The fine-tuned checkpoint is 3.45 GB and is not published here.

## 6. Speed (18 to 19 November)

Per 1,008 px search page on an Apple M4 laptop (MPS):

- Backbone 2.66 s, the neck levels the detector does not read 0.34 s, one question 0.96 s, Python 0.002 s. The time
  is the model's: rewriting the loop in a faster language cannot help.
- **Skipping the unused neck levels**: identical boxes, 4% faster. The app does this.
- **16-bit floats for the whole model**: 3.24 s against 4.35 s a page (26% faster). SAM 3's scores moved by at most
  0.01, and the same boxes passed 0.30 on 20 pages. On by default in the app.
- **Batching pages**: no gain on MPS.
- **Read-once** (the backbone reads plain pages once, the example is read on a page of its own, and the question is
  asked on the stored readings): a second search on the same sheets is about 4 times faster. On 15 public searches it
  found the same symbols (69 to 71 of 71; 29 to 31 of 32) with 6 to 7 times more wrong boxes at 0.30 (78 against 570;
  30 against 181). After the pair network the end result was on par (F1 0.92 against 0.92 when keeping down to
  "Very close"), with about 4 times more groups to look through. An option in the app, off by default.
- **A rented GPU** (one L40S): the same 48-page search took 17 s against 160 s on the laptop, with the same boxes.

## 7. What the app's review groups hold (18 November)

See the second table in the [README](README.md#results). In short: on 138 public searches, keeping what the pair
network calls "Almost identical" and "Very close" gave F1 0.74, against 0.06 for every box SAM 3 returned at 0.30.
12% of the real symbols sat in "Far off": copies of the same labelled class that are drawn differently.

## 8. Not measured

- Rooms, areas, desks or any target that is not a repeated symbol.
- Scanned or photographed sheets (a hand-drawn circuit set was used for training only).
- A person using the app: how long checking takes, and what they miss.
- More than one project per electrical set. The P&ID set is synthetic.
