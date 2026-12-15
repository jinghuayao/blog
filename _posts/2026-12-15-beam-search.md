---
title: "Beam search, one branch at a time"
description: "Follow six paths through a two-token model, derive the beam score, and implement beam width and score-gap pruning in NumPy and PyTorch."
categories: [Machine Learning, Decoding]
tags: [beam-search, numpy, pytorch]
math: true
toc: true
---

## Why use beam decoding?

Imagine translating a sentence into English. After reading the source, a model might give “The” a slight edge over “A” as the first word. What you need is a complete translation. To score one, the decoder has to follow its first word, ask the model what comes next, and repeat. A promising opening can lead to several equally uncertain continuations. A close runner-up can lead to one that the model predicts with high confidence.

One way to find the most probable translation under the model would be to score every possible sequence. Even a toy vocabulary of 100 tokens gives $$100^{10}=10^{20}$$ possible ten-token sequences. **Greedy decoding** makes this affordable by keeping only the best next token at each step. The price is an irreversible decision: once it chooses “The”, no continuation beginning with “A” can win.

**Beam decoding**, also called **beam search**, gives the decoder a small budget for alternatives. With a beam width of two, it keeps the two highest-scoring prefixes at each step. That gives a second-place opening another chance while keeping the number of prefixes carried forward bounded. A later section shows where even this wider search can miss the most probable sequence.

Let’s shrink the translation problem to a tree we can inspect in full. The model assigns **A** a 60% chance and **B** a 40% chance. What would B need to do on the next step to win?

## Follow the two branches

Imagine a model that always emits exactly two tokens. At the first step it chooses A or B. At the second it chooses X, Y, or Z. Each row below sums to one.

| Prefix | Next-token probabilities |
|:--|:--|
| Start | A 0.60 · B 0.40 |
| A | X 0.50 · Y 0.30 · Z 0.20 |
| B | X 0.06 · Y 0.90 · Z 0.04 |

![A search tree with A at 0.60 and B at 0.40. At depth two, BY wins at 0.36 and AX survives at 0.30. Four lower-scoring paths are pruned.](/assets/img/beam-search-tree.png)
_Each edge gives the probability of taking one step. Each endpoint gives the probability of reaching it from the start._

Read the tree twice. With **width 1**, trace A and then X. The sequence AX has probability $$0.60 \times 0.50 = 0.30$$. With **width 2**, carry both A and B into the second step and compare all six children together. BY wins with $$0.40 \times 0.90 = 0.36$$. AX takes the second slot. Both slots could have gone to children of the same parent if their scores had been higher.

You can calculate exactly when B would overtake A. Since AX scores 0.30, the conditional probability of Y after B must exceed $$0.30/0.40 = 0.75$$. At 0.75 the two paths tie. At 0.90, keeping B pays off.

## The math behind the ranking

For a fixed prompt $$x$$, the chain rule gives the probability of a prefix $$y_{1:t}$$. Taking its logarithm turns a product into a running sum:

$$
\begin{aligned}
P(y_{1:t}\mid x)
&= \prod_{i=1}^{t} P(y_i\mid x,y_{<i}),\\
s(y_{1:t})
&= s(y_{<t}) + \log P(y_t\mid x,y_{<t}),\qquad s(\varnothing)=0.
\end{aligned}
$$

The logarithm is strictly increasing, so ranking paths by log score gives the same order as ranking by probability. It also avoids multiplying long strings of small numbers. For BY, the score is $$\log 0.40 + \log 0.90 \approx -1.022$$. For AX, it is $$\log 0.30 \approx -1.204$$. The larger score wins.

At each depth we extend every retained prefix, then keep the highest-scoring $$K$$ extensions across the whole set. For our six endpoints the sorted probabilities are **BY 0.360**, **AX 0.300**, AY 0.180, AZ 0.120, BX 0.024, and BZ 0.016. Their sum is one because the tree contains every possible two-token outcome.

## Two controls for keeping a path

**Beam width** (`beam_width`, or $$K$$) caps the number of surviving paths after each step. **Score-gap pruning** (`prune_delta`, or $$\Delta$$) can leave some of those slots empty. If the best candidate at this step has log score $$s_*$$, a path survives only if it ranks in the top $$K$$ and meets this cutoff:

$$
s \ge s_* - \Delta
\quad\Longleftrightarrow\quad
P(\text{path}) \ge P(\text{best path})\,e^{-\Delta}.
$$

This gives the threshold a concrete interpretation. With $$\Delta=\log 2$$, a candidate must be at least half as probable as the leader. Set the threshold to infinity to disable score-gap pruning. A threshold of zero keeps only candidates tied for the best score, up to the width limit.

| Beam width | Score gap | After the first token | After the second token |
|:--|:--|:--|:--|
| 1 | ∞ | A (0.60) | AX (0.30) |
| 2 | ∞ | A (0.60), B (0.40) | **BY (0.36)**, AX (0.30) |
| 2 | 0.40 | A (0.60) | **AX (0.30)** |
| 2 | 0.41 | A (0.60), B (0.40) | **BY (0.36)**, AX (0.30) |

Why does a change of 0.01 flip the winner? At step one, B trails A by $$\log(0.60/0.40) \approx 0.405465$$. With a cutoff of 0.40, B is gone before the model can propose Y. At 0.41, it gets another turn.

<style>
.language-python .code-header button {
  width: auto;
  padding: 0 .65rem;
  color: var(--text-color);
  border-color: var(--btn-border-color);
}
.language-python .code-header button::after {
  content: "Copy code";
  margin-left: .35rem;
  font-size: .875rem;
}
.language-python .code-header button[data-copy-status]::after {
  content: attr(data-copy-status);
}
.language-python .code-header button:focus-visible {
  outline: 2px solid var(--link-color);
}
</style>
<script defer src="{{ '/assets/js/copy-beam-search.js' | relative_url }}"></script>

## Run the example

Both implementations are printed in full below. Copy the [NumPy](#numpy-implementation) or [PyTorch](#pytorch-implementation) block into the file named in its header. Both read the same example input.

### Example input

Save this as `tree.json` in the same directory as the script. The columns are **A, B, X, Y, Z**, in that order. The `start` row gives the first-token probabilities. The other rows give the next-token probabilities after A or B. A zero marks an impossible token.

```json
{
  "start": [0.60, 0.40, 0.00, 0.00, 0.00],
  "A":     [0.00, 0.00, 0.50, 0.30, 0.20],
  "B":     [0.00, 0.00, 0.06, 0.90, 0.04]
}
```

### NumPy implementation

The callback returns one logit per token. A value of `-inf` masks an impossible token. The decoder adds log probabilities to each prefix score before pruning across parents.

```python
import argparse
import json
from math import exp, isclose, isfinite

import numpy as np


def beam_search(step, prompt, beam_width=2, prune_delta=float("inf"),
                max_steps=2, eos_id=None):
    """step(prefix) returns 1-D logits; results are (token tuple, log score)."""
    if beam_width < 1 or max_steps < 0 or not prune_delta >= 0:
        raise ValueError("Require beam_width >= 1, max_steps >= 0, prune_delta >= 0")

    beams = [(tuple(prompt), 0.0)]
    for _ in range(max_steps):
        candidates = []
        for prefix, score in beams:
            if prefix and prefix[-1] == eos_id:
                candidates.append((prefix, score))
                continue

            logits = np.asarray(step(prefix), dtype=np.float64)
            if logits.ndim != 1 or np.isnan(logits).any() or np.isposinf(logits).any():
                raise ValueError("Expected a vector of finite logits or -inf")
            valid = np.flatnonzero(np.isfinite(logits))
            if not valid.size:
                continue
            shifted = logits[valid] - logits[valid].max()
            log_probs = shifted - np.log(np.exp(shifted).sum())

            k = min(beam_width, valid.size)
            for j in np.argsort(-log_probs, kind="stable")[:k]:
                candidates.append((prefix + (int(valid[j]),), score + log_probs[j]))

        if not candidates:
            return []
        candidates.sort(key=lambda item: item[1], reverse=True)
        # Compare every candidate to the global leader at this depth.
        best_score = candidates[0][1]
        cutoff = best_score - prune_delta
        beams = [(seq, s) for seq, s in candidates[:beam_width] if s >= cutoff]
        if all(seq and seq[-1] == eos_id for seq, _ in beams):
            break
    return beams


def step(prefix):
    with np.errstate(divide="ignore"):
        return np.log(ROWS[prefix])


# Token IDs in the table are the positions of A, B, X, Y, Z.
TOKENS = "ABXYZ"
ROWS = {
    ():   [0.60, 0.40, 0.00, 0.00, 0.00],
    (0,): [0.00, 0.00, 0.50, 0.30, 0.20],
    (1,): [0.00, 0.00, 0.06, 0.90, 0.04],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--beam-width", type=int, default=2)
    parser.add_argument("--prune-delta", type=float, default=float("inf"))
    parser.add_argument("--input", help="JSON file with start, A, and B probability rows")
    args = parser.parse_args()
    if args.input:
        with open(args.input, encoding="utf-8") as source:
            data = json.load(source)
        for prefix, key in [((), "start"), ((0,), "A"), ((1,), "B")]:
            row = data[key]
            allowed = (0, 1) if key == "start" else (2, 3, 4)
            if (len(row) != len(TOKENS)
                    or any(not isfinite(p) or p < 0 for p in row)
                    or any(p for i, p in enumerate(row) if i not in allowed)
                    or not isclose(sum(row), 1.0)):
                parser.error(f"Invalid {key} row: expected probabilities for the two-step tree")
            ROWS[prefix] = row

    for depth in (1, 2):
        beams = beam_search(step, (), args.beam_width, args.prune_delta, depth)
        labels = []
        for prefix, score in beams:
            name = "".join(TOKENS[token] for token in prefix)
            labels.append(f"{name}={exp(score):.3f}")
        print(f"step {depth}: " + ", ".join(labels))
```
{: file="beam_search.py" }

Run with beam width two and a score gap of 0.40. If needed, install NumPy with `python3 -m pip install numpy`. [Download beam_search.py]({{ '/assets/examples/beam_search.py' | relative_url }}).

```bash
python3 beam_search.py --input tree.json --beam-width 2 --prune-delta 0.40
```

```text
step 1: A=0.600
step 2: AX=0.300
```

### PyTorch implementation

The callback returns a tensor of logits. PyTorch normalizes and ranks tokens on the tensor’s device. The decoder applies the same global score cutoff as the NumPy version.

```python
import argparse
import json
from math import exp, isclose, isfinite

import torch


@torch.inference_mode()
def beam_search(step, prompt, beam_width=2, prune_delta=float("inf"),
                max_steps=2, eos_id=None):
    """step(prefix) returns 1-D logits; results are (token tuple, log score)."""
    if beam_width < 1 or max_steps < 0 or not prune_delta >= 0:
        raise ValueError("Require beam_width >= 1, max_steps >= 0, prune_delta >= 0")

    beams = [(tuple(prompt), 0.0)]
    for _ in range(max_steps):
        candidates = []
        for prefix, score in beams:
            if prefix and prefix[-1] == eos_id:
                candidates.append((prefix, score))
                continue

            logits = step(prefix)
            if logits.ndim != 1 or not logits.is_floating_point():
                raise ValueError("Expected a vector of floating-point logits")
            if torch.isnan(logits).any() or torch.isposinf(logits).any():
                raise ValueError("Logits may be finite or -inf")
            valid = torch.where(torch.isfinite(logits))[0]
            if valid.numel() == 0:
                continue
            values = logits[valid]
            if values.dtype in (torch.float16, torch.bfloat16):
                values = values.float()
            log_probs = torch.log_softmax(values, dim=0)

            k = min(beam_width, valid.numel())
            order = torch.argsort(log_probs, descending=True, stable=True)[:k]
            for token, lp in zip(valid[order].tolist(), log_probs[order].tolist()):
                candidates.append((prefix + (token,), score + lp))

        if not candidates:
            return []
        candidates.sort(key=lambda item: item[1], reverse=True)
        # Compare every candidate to the global leader at this depth.
        best_score = candidates[0][1]
        cutoff = best_score - prune_delta
        beams = [(seq, s) for seq, s in candidates[:beam_width] if s >= cutoff]
        if all(seq and seq[-1] == eos_id for seq, _ in beams):
            break
    return beams


def step(prefix):
    return torch.tensor(ROWS[prefix], dtype=torch.float64).log()


# Token IDs in the table are the positions of A, B, X, Y, Z.
TOKENS = "ABXYZ"
ROWS = {
    ():   [0.60, 0.40, 0.00, 0.00, 0.00],
    (0,): [0.00, 0.00, 0.50, 0.30, 0.20],
    (1,): [0.00, 0.00, 0.06, 0.90, 0.04],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--beam-width", type=int, default=2)
    parser.add_argument("--prune-delta", type=float, default=float("inf"))
    parser.add_argument("--input", help="JSON file with start, A, and B probability rows")
    args = parser.parse_args()
    if args.input:
        with open(args.input, encoding="utf-8") as source:
            data = json.load(source)
        for prefix, key in [((), "start"), ((0,), "A"), ((1,), "B")]:
            row = data[key]
            allowed = (0, 1) if key == "start" else (2, 3, 4)
            if (len(row) != len(TOKENS)
                    or any(not isfinite(p) or p < 0 for p in row)
                    or any(p for i, p in enumerate(row) if i not in allowed)
                    or not isclose(sum(row), 1.0)):
                parser.error(f"Invalid {key} row: expected probabilities for the two-step tree")
            ROWS[prefix] = row

    for depth in (1, 2):
        beams = beam_search(step, (), args.beam_width, args.prune_delta, depth)
        labels = []
        for prefix, score in beams:
            name = "".join(TOKENS[token] for token in prefix)
            labels.append(f"{name}={exp(score):.3f}")
        print(f"step {depth}: " + ", ".join(labels))
```
{: file="beam_search_torch.py" }

Run with beam width two and a score gap of 0.40. If needed, install PyTorch with `python3 -m pip install torch`. [Download beam_search_torch.py]({{ '/assets/examples/beam_search_torch.py' | relative_url }}).

```bash
python3 beam_search_torch.py --input tree.json --beam-width 2 --prune-delta 0.40
```

```text
step 1: A=0.600
step 2: AX=0.300
```

### Test the result

The 0.40 run above checks a case where pruning removes B. To check both sides of the cutoff automatically, save the following as `test_tree.py` beside `tree.json`. It executes the script you name and compares its complete output against the two hand-calculated traces.

```python
import subprocess
import sys

script = sys.argv[1]
expected = {
    "0.40": ["step 1: A=0.600", "step 2: AX=0.300"],
    "0.41": ["step 1: A=0.600, B=0.400", "step 2: BY=0.360, AX=0.300"],
}
for delta, trace in expected.items():
    command = [sys.executable, script, "--input", "tree.json",
               "--beam-width", "2", "--prune-delta", delta]
    actual = subprocess.check_output(command, text=True).splitlines()
    if actual != trace:
        raise AssertionError(f"delta={delta}: expected {trace}, got {actual}")
print(f"PASS: {script} matched both pruning thresholds")
```
{: file="test_tree.py" }

Run the test for the implementation you copied:

```bash
python3 test_tree.py beam_search.py
python3 test_tree.py beam_search_torch.py
```

Each invocation prints `PASS` with its script name. At 0.40 the best surviving path is AX (0.30). At 0.41, B survives long enough for BY (0.36) to win.

Try changing the B row in `tree.json` to `[0, 0, 0.30, 0.66, 0.04]` and rerunning either decoder. BY now scores $$0.40 \times 0.66=0.264$$, so AX wins even when both prefixes survive. The test above checks the original input.

## Using a language model

Replace the example’s `step` with a callback that returns **next-token logits for the entire prefix**, and pass the prompt token IDs as `prompt`. Each parent needs its own log-softmax. Adding a constant to every logit in B’s row leaves its conditional probabilities unchanged, so that shift should also leave the decoded sequence unchanged.

Two details matter when moving beyond the fixed-depth tree:

- **Completion.** Pass the model’s end-of-sequence token as `eos_id`. A completed path occupies a beam slot and keeps its score while other paths grow. Search stops when every survivor is complete or `max_steps` is reached. At the step limit, check the final token if you require completed sequences.
- **Vocabulary size.** Only the best $$K$$ children of each parent can be needed in the global top $$K$$, since every lower-ranked child has at least $$K$$ siblings scoring as highly. The examples use stable full sorts to make ties reproducible. For larger vocabularies, partial selection with NumPy’s `argpartition` or PyTorch’s `topk` can reduce sorting work. Ties at the cutoff may select different tokens.

## When width two still misses

In our first tree there are only two possible first tokens, so width two happens to preserve every first-step option. Give the model three first tokens with probabilities 0.40, 0.35, and 0.25 instead. Suppose each of the first two splits its mass equally between two endings, while the third has a single certain ending.

Width two discards the 0.25 prefix immediately. The best sequence it can return scores $$0.40\times0.50=0.20$$. The discarded prefix would have produced a sequence scoring $$0.25\times1=0.25$$. Once a prefix leaves the beam, its descendants are out of reach.

That gives you a practical debugging question when a decoder misses a sequence you expected: **at which step did its prefix leave the beam, and what score did the last surviving candidate have?** The two-line trace above is enough to answer it in this example.
