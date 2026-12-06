"""Independent textbook implementation of Cohen's kappa via a confusion matrix (test reference)."""


def kappa_reference(pairs):
    cats = sorted({x for p in pairs for x in p}, key=str)
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    m = [[0] * k for _ in range(k)]
    for a, b in pairs:
        m[idx[a]][idx[b]] += 1
    n = len(pairs)
    po = sum(m[i][i] for i in range(k)) / n
    rows = [sum(m[i]) / n for i in range(k)]
    cols = [sum(m[i][j] for i in range(k)) / n for j in range(k)]
    pe = sum(r * c for r, c in zip(rows, cols))
    return (po - pe) / (1 - pe)
