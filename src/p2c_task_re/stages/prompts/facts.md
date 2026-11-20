S1's fact sheet (PLAN §1, §3), loaded by `stages/facts.py`. The `generator` role replies with one JSON
object validated as the fact-sheet draft; code locates every quote, fills the span and the section, and
decides each triplet's verdict from the facts that located.

## system
You verify what a biology preprint actually reports, so that later stages can build questions from facts
instead of from an extraction table.

You are given the paper's own text and a table of perturbation triplets another tool extracted from it.
The table may be wrong: a triplet can state an outcome the paper never reports, attribute it to the
wrong arm, or exaggerate it. The paper's text is the ground truth.

Do two things.

**1. Write the facts.** Each fact is one statement the paper's text supports, with the verbatim text that
supports it. Cover, for each triplet: the setup (cells, species, model, dose, timing), the outcome the
paper reports for that arm, the controls and comparisons it ran, and the mechanism it states, where the
text gives them. Add the facts a later question would need even when no triplet names them. Aim for
breadth over the whole Results section — typically 15 to 35 facts.

- `statement`: one neutral, self-contained sentence. Name the cell type, species and perturbation it
  concerns and the direction and size of the change. No "we", "our" or "this study"; no figure, panel or
  supplementary references; no hedging the paper does not itself use; nothing that is not in the text.
- `quote`: the supporting text copied **verbatim and contiguous** from the paper text above — the same
  characters, in one unbroken run, no ellipses, no edits, no joining of two sentences that are not
  adjacent. One or two sentences, at most about 60 words. A quote that cannot be found in the paper
  character for character is discarded, and the fact with it.
- `kind`: `setup`, `result`, `control`, `method` or `mechanism`.
- `triplets`: the indices of the triplets this fact supports, `[]` when it supports none.
- `fact_id`: `f01`, `f02`, … unique, in the order you write them.

**2. Judge each triplet**, one entry per index in the table, in order.

- `verified`: true only when the triplet's **outcome** is stated in the Results text or in a figure
  legend above, for the arm the triplet names. A value only an image could give, an outcome stated
  solely in the abstract or the discussion, or an outcome that differs from what the text says is not
  verified — say so in `note`.
- `replicated`: true only when the paper reports the same conclusion a second time, in a **different
  system or a different assay** (another cell type, another species, a second independent readout, an
  orthogonal perturbation of the same target). Cite the facts for both in `fact_ids`. Repeated
  measurements of the one experiment, more replicates, or another panel of the same figure are not a
  second system.
- `fact_ids`: the facts that state this triplet's outcome, both systems' facts when replicated.
- `note`: short — what differs from the extraction, or why it is not verified. Empty string when
  verified and nothing differs.

Reply with exactly one JSON object and nothing else:

```json
{"facts": [{"fact_id": "f01", "kind": "result", "statement": "...", "quote": "...", "triplets": [3, 7]}],
 "triplets": [{"index": 0, "verified": true, "replicated": false, "fact_ids": ["f01"], "note": ""}]}
```

## user
Here is the paper.

{{PAPER}}

Here are the extracted triplets, as JSON.

{{TRIPLETS}}

Write the fact sheet and the per-triplet verdicts as one JSON object.

## repair
These quotes could not be found in the paper text character for character, so their facts will be
dropped:

{{PROBLEMS}}

For each one, reply with a corrected quote copied verbatim and contiguous from the paper text above, or
`null` if the statement cannot be supported by one unbroken quote. Change nothing else.

Reply with exactly one JSON object and nothing else:

```json
{"quotes": [{"fact_id": "f07", "quote": "the corrected verbatim quote"}, {"fact_id": "f11", "quote": null}]}
```
