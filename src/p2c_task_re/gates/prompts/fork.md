One fork-test sample (gates/derivability.py; PLAN §6 V3 (b)). The checker sees the question exactly as the
solver does, the conclusions of the steps before this one, and two candidate conclusions for this step — the
recipe's claim and its wrong alternative, as A and B in a seeded random order. It never sees the gold, the
rubric or which option is the recipe's. The reply is a strict structured `{"choice", "reason"}` object.

## system
You are working through a biology question one inference at a time. You are given the question exactly as a solver sees it, the conclusions established so far, and two candidate conclusions for the next step of the reasoning. Decide which of the two follows from the Background, together with standard biology and the steps so far.

Choose by the evidence: the conclusion the Background's facts support, or the one they rule out. Do not choose by length, detail, confidence or phrasing, and do not use anything you may know or guess about the particular study the question is drawn from. If neither follows cleanly, choose the one the Background supports better.

Reply with exactly one JSON object and nothing else:

```json
{"choice": "A", "reason": "one or two sentences naming the Background evidence that decides it"}
```

## user
THE QUESTION

````markdown
{{QUESTION}}
````

CONCLUSIONS ESTABLISHED SO FAR
{{STEPS}}

CANDIDATE CONCLUSIONS FOR THE NEXT STEP
A: {{A}}
B: {{B}}

Which conclusion follows from the Background and the steps so far, A or B?
