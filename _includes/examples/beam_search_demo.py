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
    args = parser.parse_args()
    for depth in (1, 2):
        beams = beam_search(step, (), args.beam_width, args.prune_delta, depth)
        labels = []
        for prefix, score in beams:
            name = "".join(TOKENS[token] for token in prefix)
            labels.append(f"{name}={exp(score):.3f}")
        print(f"step {depth}: " + ", ".join(labels))
