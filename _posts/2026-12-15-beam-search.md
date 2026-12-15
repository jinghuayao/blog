---
title: "Beam search, one branch at a time"
description: "Follow six paths through a two-token model, derive the beam score, and run the NumPy example that shows why the second-ranked branch wins."
categories: [Machine Learning, Decoding]
tags: [beam-search, numpy, pytorch]
math: true
toc: true
---

A model gives its first token a 60% chance of being **A** and a 40% chance of being **B**. Which one starts the most probable two-token sequence? We need one more piece of information: how much probability each prefix assigns to its best continuation.

Suppose **A** spreads its probability across several plausible endings, while **B** puts almost all of its probability on **Y**. Greedy decoding has already committed to **A**. Beam search with width two can wait one more step before choosing. Here is exactly what that extra slot buys.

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

## Run the example

The code keeps log scores internally and prints probabilities so you can compare the trace with the tree. Save the script, install NumPy if needed with `python3 -m pip install numpy`, then run `python3 beam_search.py`. [Download the Python example]({{ '/assets/examples/beam_search.py' | relative_url }}).

```python
{% include examples/beam_search.py %}
```

```text
width 1, step 1: A=0.600
width 1, step 2: AX=0.300
width 2, step 1: A=0.600, B=0.400
width 2, step 2: BY=0.360, AX=0.300
```

Try moving probability mass in the B row: set X to 0.30, Y to 0.66, and leave Z at 0.04. Before running the code, predict the winner. BY now scores $$0.40\times0.66=0.264$$, so AX wins for both widths.

## From probabilities to model logits

A language model usually returns one vector of **logits** per prefix. Apply log-softmax across the vocabulary for each prefix, then add the parent's cumulative score. This order matters: adding a constant to every logit in the B row leaves its conditional probabilities unchanged. Ranking raw logits across parents would let that arbitrary shift change the decoded sequence.

The full implementations make three practical choices:

- **Limit expansion.** Each parent contributes at most its best $$K$$ children before the global sort. A child ranked below $$K$$ already has $$K$$ siblings scoring at least as highly. With ties, the selected identities can depend on the top-k routine. The NumPy version uses `argpartition`; the PyTorch version uses `torch.topk`.
- **Handle completion.** A path ending in the end-of-sequence token (EOS) keeps its score and stops expanding. Completed and active paths share the same beam in these implementations. Decoding stops when every retained path is complete or the step limit is reached. At the limit, a returned path may still be unfinished.
- **Optionally prune by score gap.** With `prune_delta=0.4`, B disappears at the first step even with two slots: $$\log(0.60/0.40)\approx0.4055$$. The default infinite cutoff lets both paths survive.

[Read the NumPy implementation](https://github.com/jinghuayao/ML_interview/blob/8eabbe4996ee5f00d54df0899cc8455d57121b86/decoding_search/numpy_beam_search.py) · [Read the PyTorch implementation](https://github.com/jinghuayao/ML_interview/blob/8eabbe4996ee5f00d54df0899cc8455d57121b86/decoding_search/pytorch_beam_search.py)

## When width two still misses

In our first tree there are only two possible first tokens, so width two happens to preserve every first-step option. Give the model three first tokens with probabilities 0.40, 0.35, and 0.25 instead. Suppose each of the first two splits its mass equally between two endings, while the third has a single certain ending.

Width two discards the 0.25 prefix immediately. The best sequence it can return scores $$0.40\times0.50=0.20$$. The discarded prefix would have produced a sequence scoring $$0.25\times1=0.25$$. Once a prefix leaves the beam, its descendants are out of reach.

That gives you a practical debugging question when a decoder misses a sequence you expected: **at which step did its prefix leave the beam, and what score did the last surviving candidate have?** The two-line trace above is enough to answer it in this example.
