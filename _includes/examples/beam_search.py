from math import exp, log

import numpy as np


# Each row is a next-token distribution conditioned on the prefix.
transitions = {
    "":  {"A": 0.60, "B": 0.40},
    "A": {"X": 0.50, "Y": 0.30, "Z": 0.20},
    "B": {"X": 0.06, "Y": 0.90, "Z": 0.04},
}


def decode(width):
    if width < 1:
        raise ValueError("width must be positive")
    beams = [("", 0.0)]  # log(1) = 0
    for step in (1, 2):
        children = []
        for prefix, score in beams:
            for token, prob in transitions[prefix].items():
                children.append((prefix + token, score + log(prob)))

        # One ranking across every surviving parent.
        # Stable sorting breaks ties by candidate insertion order.
        scores = np.array([score for _, score in children])
        keep = np.argsort(-scores, kind="stable")[:width]
        beams = [children[i] for i in keep]
        trace = ", ".join(f"{seq}={exp(s):.3f}" for seq, s in beams)
        print(f"width {width}, step {step}: {trace}")
    return beams


if __name__ == "__main__":
    decode(1)
    decode(2)
