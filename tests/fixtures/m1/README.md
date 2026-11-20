# M1 test fixtures

One real paper and the records of one hand-built task, so the M1 stages and gates can be tested offline
(docs/pipeline.md §7). `tests/m1_helpers.py` loads everything here; no test in `tests/` may reach the
network or `/lfs`.

| File | What it is |
|---|---|
| `papers/2026.04.25.720790/paper.txt` | `data.jats.PaperText.text` of pilot paper P3, "PRMT7 restricts CD8+ T cells expansion via the NF-κB pathway". Every character offset in these fixtures indexes this file. |
| `papers/2026.04.25.720790/paper.json` | the whole `PaperText`: the text plus every section's kind, heading and span. |
| `papers/2026.04.25.720790/extraction.json` | the deduped `data.extraction.PaperExtraction` (25 `table_2` triplets, `uuid` 6d5a1835-…, archive version 1, kept from the `cancer` corpus over the identical `immunology` copy). |
| `facts.json` | a hand-curated `records.FactSheet`: 36 facts and 9 `TripletCheck`s. |
| `seed_f4.json` | the `records.Seed` the F4 example task came from: target `[12]`, distractors `[10, 18]`. |
| `recipe_f4.json` | a `records.Recipe` equivalent to `examples/tasks/2026.04.25.720790-f4-bwd-01`. |
| `attack_f4.json` | the `records.Attack` for that task, from `tests/fixtures/ablations/2026.04.25.720790-f4-bwd-01/`. |

## How the paper material was produced

With the readers in `src/p2c_task_re/data/` over the exact folders in `configs/data/post_jan.yaml`:
`MecaIndex(meca_root)`, then `load_corpus(extraction_dirs, corpus_priority, meca_index)` over both
corpora, then `parse_jats(index.open_jats(paper.uuid).xml)`. `tests/live/test_corpus_live.py` checks the
same readers against the live corpus; these files are the frozen result for one paper.

## How the records were curated

The facts are read off the paper's Results sections and figure legends by hand. Each quote is verbatim
paper.txt text; `start`/`end` come from `text.locate_quote`, `section` from `text.section_at` at `start`,
and `reported` follows from the section (Results or figure legend). `f30` (Introduction) and `f36`
(Abstract) are the two facts from outside Results and the figure legends, so they are **not** `reported` — a revealed premise may
use them, a gold may not.

The `TripletCheck`s say what the paper actually repeats: `replicated` is true only where a second system
or assay carries the same conclusion. The F4 target (triplet 12, the SGC3027 arm) is reported once, so it
is `replicated: false` although the extraction labels it `validated`.

`recipe_f4.json` takes its premise texts and its question verbatim from the example task's
`tests/question.md` (by line), its gold from `tests/gold.json` and its criteria and core from
`tests/rubric.json`, so the recipe and the task folder cannot drift apart; `tests/test_records.py` checks
that they still agree. Three things to know about it, the first two recorded in the recipe's `notes`:

- The last premise states the **revealed outcome** half of the withheld target fact `f08`, so it cites no
  fact id (a premise may not cite a withheld fact); `revealed_outcome` holds the same text. The solver is
  shown its terms, so S3's withheld-term lint exempts, backward, the terms of `revealed_outcome` (PLAN §1,
  backward rule 2) — not those of every premise that cites no fact.
- For a backward task `open_book.redacted` hides the **perturbation**, not the result: the open-book probe
  shows "…a drastic decrease was observed in [perturbation withheld] CD8+ T cells…".
- Criterion `d7` carries 3 points, so no judge criterion carries over 30% of the 14 judge points (S3's
  rubric lint); `examples/tasks/2026.04.25.720790-f4-bwd-01/tests/rubric.json` carries the same. The raw
  recipe passes every S3 lint (`tests/test_build.py`), since S2 shows it to the architect as its worked
  example.

`seed_f4.json`'s `token_leak` (0.36) is the fraction of the target perturbation's content tokens that
occur in title + abstract, counted with a plain word split; `stages/select.py` owns the real pre-filter
and may count slightly differently. Its `entailment` votes are written by hand in the shape S0 records.
