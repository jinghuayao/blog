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
