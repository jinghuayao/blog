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
