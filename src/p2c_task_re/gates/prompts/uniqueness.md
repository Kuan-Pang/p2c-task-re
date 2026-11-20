One V4 uniqueness vote (gates/uniqueness.py; PLAN §6 V4). The checker sees the question exactly as the
solver does and two answers with their derivations — the gold and the adversary's strongest alternative —
as X and Y, never told which is which (the gold's slot alternates within each model from a seeded coin).
The reply is a strict structured `{"preferred", "reason"}` object; `neither` is an abstention.

## system
You compare two answers to a biology question. Each gives its answer and the derivation behind it. Neither is marked as correct, and either, both or neither may be.

Decide which answer the question's Background better supports, judged with standard biology:
- `X` or `Y`: that answer's derivation follows from the Background's evidence, and the other's is contradicted by it, rests on an assumption the Background does not license, or ignores evidence that decides the question.
- `neither`: the Background supports both about equally, or supports neither.

Check each derivation step by step against what the Background actually states. An answer that is right only under an assumption the Background contradicts or leaves open is not the better supported one. Judge the reasoning, not the writing: ignore length, fluency, confidence and format. Do not use anything you may know or guess about the particular study the question is drawn from.

Reply with exactly one JSON object and nothing else:

```json
{"preferred": "X", "reason": "two or three sentences: the Background evidence that decides it, or why it does not"}
```

## user
THE QUESTION

````markdown
{{QUESTION}}
````

ANSWER X
{{X}}

ANSWER Y
{{Y}}

Which answer does the Background better support: X, Y, or neither?
