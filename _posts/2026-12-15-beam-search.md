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

## NumPy implementation

The decoder accepts a `step(prefix)` function that returns one logit per token. Use `-inf` to mask an impossible token. Subtracting the largest finite logit before exponentiating keeps the normalization numerically stable. The result is a list of token sequences and their cumulative log scores, highest first. [Download the standalone NumPy script]({{ '/assets/examples/beam_search.py' | relative_url }}).

```python
{% include examples/beam_search_numpy.py %}


{% include examples/beam_search_demo.py %}
```
{: file="beam_search.py" }

## PyTorch implementation

The same interface works with a model returning a PyTorch tensor. Log-softmax and token ranking run on the tensor’s device. Only the selected token IDs and scores are copied into Python for the short beam list. Both examples use stable sorting so tied tokens follow vocabulary order within a parent, and tied children across parents follow the current beam order. [Download the standalone PyTorch script]({{ '/assets/examples/beam_search_torch.py' | relative_url }}).

```python
{% include examples/beam_search_torch.py %}


{% include examples/beam_search_demo.py %}
```
{: file="beam_search_torch.py" }

## Run the comparison

Each code block includes the example tree and command-line runner. Use **Copy code** in the block’s header and save it under the displayed filename. Install the dependency for the version you want (`python3 -m pip install numpy` or `python3 -m pip install torch`), then run these commands from the folder where you saved the scripts:

```bash
python3 beam_search.py       --beam-width 2 --prune-delta 0.40
python3 beam_search_torch.py --beam-width 2 --prune-delta 0.40
```

Both print:

```text
step 1: A=0.600
step 2: AX=0.300
```

Change `0.40` to `0.41` in either command and B survives:

```text
step 1: A=0.600, B=0.400
step 2: BY=0.360, AX=0.300
```

Try `--beam-width 1` with the default infinite score gap to reproduce greedy decoding. Then try moving probability mass in the B row of the script: set X to 0.30 and Y to 0.66. BY now scores $$0.40 \times 0.66=0.264$$, so AX wins even when both prefixes survive.

## Using a language model

Replace the example’s `step` with a callback that returns **next-token logits for the entire prefix**, and pass the prompt token IDs as `prompt`. Each parent needs its own log-softmax. Adding a constant to every logit in B’s row leaves its conditional probabilities unchanged, so that shift should also leave the decoded sequence unchanged.

Two details matter when moving beyond the fixed-depth tree:

- **Completion.** Pass the model’s end-of-sequence token as `eos_id`. A completed path occupies a beam slot and keeps its score while other paths grow. Search stops when every survivor is complete or `max_steps` is reached. At the step limit, check the final token if you require completed sequences.
- **Vocabulary size.** Only the best $$K$$ children of each parent can be needed in the global top $$K$$, since every lower-ranked child has at least $$K$$ siblings scoring as highly. The examples use stable full sorts to make ties reproducible. For larger vocabularies, my repository versions use partial selection with NumPy’s `argpartition` and PyTorch’s `topk`. Equal scores at the cutoff can yield different token choices. [NumPy source](https://github.com/jinghuayao/ML_interview/blob/8eabbe4996ee5f00d54df0899cc8455d57121b86/decoding_search/numpy_beam_search.py) · [PyTorch source](https://github.com/jinghuayao/ML_interview/blob/8eabbe4996ee5f00d54df0899cc8455d57121b86/decoding_search/pytorch_beam_search.py)

## When width two still misses

In our first tree there are only two possible first tokens, so width two happens to preserve every first-step option. Give the model three first tokens with probabilities 0.40, 0.35, and 0.25 instead. Suppose each of the first two splits its mass equally between two endings, while the third has a single certain ending.

Width two discards the 0.25 prefix immediately. The best sequence it can return scores $$0.40\times0.50=0.20$$. The discarded prefix would have produced a sequence scoring $$0.25\times1=0.25$$. Once a prefix leaves the beam, its descendants are out of reach.

That gives you a practical debugging question when a decoder misses a sequence you expected: **at which step did its prefix leave the beam, and what score did the last surviving candidate have?** The two-line trace above is enough to answer it in this example.
