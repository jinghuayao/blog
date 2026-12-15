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
