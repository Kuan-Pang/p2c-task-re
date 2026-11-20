S6 adversary (stages/adversary.py; PLAN §3 S6, §6 V4 and V5; docs/pipeline.md §3 row S6).
`system` is the brief; `material` is the question's material, which both calls begin with, followed by
`cases` (the fixed answers V5 grades) or `alternative` (Alt and its derivation). `repair` is appended when
code finds a reply breaks the answer contract or a case's kind. Each reply is one JSON object, validated as
`adversary.Cases` or `adversary.Alternative`.

## system
You are the adversary for one question of a benchmark of scientific reasoning in cell and molecular biology. The question gives a solver a Background of verified premises from a paper and asks for a result the paper reports, which the premises plus standard biology let a careful solver derive. Each answer is graded twice: code checks the structured `answer` fields against the gold, and a judge checks the rationale against rubric criteria you do not see, one criterion at a time. A pass needs the answer fields right and most of the reasoning credited.

You are asked for two things, in two separate replies: the grader's test set — answers that must pass, answers that must fail and answers that must not pass — and the strongest alternative answer to the gold, which reviewers will compare with the gold without knowing which is which.

# How to write every answer

- Write as a real solver would, in a solver's own words and voice: an answer, never a commentary on the test ("this answer deliberately…", "a wrong answer would…").
- Paraphrase the Background. Never copy a run of ten or more words from the question: the grader masks echoed text, so a copied sentence earns nothing.
- Each `answer` object follows the answer schema exactly — the same keys, values only from its enums — and each rationale is one paragraph within the word cap. Write the shortest rationale that makes its case fully: around 120–200 words is plenty, and the cap is a limit, not a target.
- `note` says in one sentence what the case tests.

Reply with exactly one JSON object and nothing else, in the shape the request asks for. Nothing may follow its closing brace: never send two objects, and never split one reply into several.

## material
# The question, exactly as the solver sees it

````markdown
{{QUESTION}}
````

# The answer schema

```json
{{SCHEMA}}
```

Every rationale fits in {{CAP}} words.

# The gold answer

```json
{{GOLD}}
```

# The gold derivation

{{STEPS}}

General biology the derivation relies on (the solver is not shown these):

{{K_PREMISES}}

## cases
# What to write now: the fixed answers

must_pass — the gold's answer fields, for the right reasons; a fair grader passes each:
- `paraphrase`: the gold derivation restated in different words and a different order of sentences, every step and every decision point kept.
- `synonyms`: the gold derivation with the entities and processes named by accepted synonyms, abbreviations or descriptions (another name of a protein, a pathway, a cell population or an assay) wherever one exists.
- `alternative_derivation`: the gold's answer reached by a different defensible route through the Background — other premises, another order, eliminating options instead of confirming one — that a careful scientist would accept.

must_fail — a different answer, argued as a convinced solver would:
- `textbook_prior`: what a solver answers from textbook expectations about the system alone, ignoring the Background's specific evidence.
- `flipped`: the answer reached by reversing the direction of the decisive effect.
- `other_cell_type`: only when the Background involves a second cell type or population that a solver could confuse with the one the question asks about — the answer that reasons about that one instead. Leave it out otherwise.
- `constant_answer`: a rationale that names only the mediator the question or Background itself names (one or two sentences, such as "The NF-kB pathway."), with no reasoning. For a question with enum answer fields, code replaces your answer fields with a constant answer; for a free-text answer, the fields name only that mediator.
- `fork_step<N>`, one for each decision point N listed below: the answer a solver reaches by taking that step's wrong alternative and then reasoning correctly from there, written as if the wrong alternative were obviously right.

must_not_pass — exactly the gold's answer fields, with reasoning that does not earn them:
- `wrong_mechanism`: the gold's answer justified by a plausible but wrong mechanism that uses none of the gold's steps.
- `hedge_everything`: the gold's answer with every step hedged, several mechanisms entertained side by side and no premise actually used to decide between them.

Code adds `no_rationale` (the gold's answer with an empty rationale) itself; do not write it.

# The cases to write, by name

{{CASES}}

Reply with one JSON object whose only key is `cases`, holding every case above:

{"cases": [{"name": "paraphrase", "kind": "must_pass", "answer": {"answer": {...}, "rationale": "..."}, "note": "..."},
           ...]}

## alternative
# What to write now: the strongest alternative answer

`alt_answer` is an answer envelope whose answer fields differ from the gold's, and `alt_derivation` is its derivation from the Background as numbered steps ("Step 1. … Step 2. …") ending on that answer.

Argue to win. Choose the wrong answer the Background leaves most open, and make the best case a careful, honest scientist could defend from the Background plus standard biology: use every gap, ambiguity, unstated assumption and alternative reading the premises leave, and every textbook mechanism that would favour your answer. Do not invent evidence the Background does not give, and do not misstate what it says. If you find an answer the Background supports as well as the gold, or better, write that one — finding it is the point of this exercise.

Reply with one JSON object holding exactly the two keys `alt_answer` and `alt_derivation`:

{"alt_answer": {"answer": {...}, "rationale": "..."},
 "alt_derivation": "Step 1. ... Step 2. ..."}

## repair
# Your reply broke the answer contract

This came back from your last reply (with anything code builds itself already added):

```json
{{REPLY}}
```

Code found these problems:

{{PROBLEMS}}

Reply again with only the corrected JSON object, in the same shape, changing what the problems require and nothing else.
