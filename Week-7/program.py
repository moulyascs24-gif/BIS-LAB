"""Week 7: Water quality classification using a Gene Expression Algorithm (GEA).

Each chromosome is a string of symbols (a K-expression) that is decoded into a
mathematical expression over pH, turbidity, dissolved oxygen, conductivity and
temperature. A water sample is classified as SAFE (1) when the expression value is
greater than 0, otherwise UNSAFE (0). The GEA evolves the expression that gives the
best accuracy and F1-score. You can use generated data or your own CSV file.

Run:  python3 program.py
"""
from pathlib import Path

import numpy as np

# --- GEA parameters (default values, changed by user input in main) ---
N_SAMPLES = 600
POP_SIZE, GENERATIONS = 300, 150
HEAD = 20                      # head length h; tail length t = h*(max_arity-1)+1
P_MUT, P_IS, P_CX1, P_CX2 = 0.08, 0.10, 0.4, 0.3
TOURNAMENT, ELITES = 4, 2
SEED = 42

FEATURES = ["pH", "Turbidity", "DissolvedOxygen", "Conductivity", "Temperature"]
FUNCS = {"+": 2, "-": 2, "*": 2, "min": 2, "max": 2, "abs": 1}
CONSTS = [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0]
TERMS = FEATURES + [str(c) for c in CONSTS]
MAX_ARITY = max(FUNCS.values())
TAIL = HEAD * (MAX_ARITY - 1) + 1
LENGTH = HEAD + TAIL
rng = np.random.default_rng(SEED)


def ask_int(prompt, default, low, high):
    """Ask for a whole number in [low, high]; Enter keeps the default."""
    while True:
        try:
            text = input(f"{prompt} [default {default}]: ").strip()
        except EOFError:
            print()
            return default
        if text == "":
            return default
        try:
            value = int(text)
        except ValueError:
            print("  Please enter a whole number.")
            continue
        if low <= value <= high:
            return value
        print(f"  Value must be between {low} and {high}.")


def ask_float(prompt, default, low, high):
    """Ask for a decimal number in [low, high]; Enter keeps the default."""
    while True:
        try:
            text = input(f"{prompt} [default {default}]: ").strip()
        except EOFError:
            print()
            return default
        if text == "":
            return default
        try:
            value = float(text)
        except ValueError:
            print("  Please enter a number.")
            continue
        if low <= value <= high:
            return value
        print(f"  Value must be between {low} and {high}.")


# --------------------------------------------------------------------------
# Step 1: labelled water-quality data (synthetic, deterministic)
# --------------------------------------------------------------------------
def make_data(n):
    ph = rng.normal(7.3, 1.0, n)
    turb = rng.gamma(2.0, 1.8, n)                 # NTU
    do = rng.normal(6.5, 1.8, n)                  # mg/L
    cond = rng.normal(700, 350, n).clip(50)       # uS/cm
    temp = rng.normal(24, 5, n)                   # deg C
    X = np.column_stack([ph, turb, do, cond, temp])
    safe = ((6.5 <= ph) & (ph <= 8.5) & (turb < 5) & (do > 5)
            & (cond < 1000) & (temp < 32))
    y = safe.astype(int)
    flip = rng.random(n) < 0.03                   # 3% label noise
    y[flip] = 1 - y[flip]
    return X, y


def load_csv():
    """Read a CSV: 5 numeric columns (pH, turbidity, dissolved oxygen, conductivity,
    temperature) followed by a 0/1 label (1 = safe)."""
    while True:
        path = input("CSV path: ").strip()
        header = input("Does the file have a header row? (y/n) [default y]: ").strip().lower() != "n"
        try:
            data = np.genfromtxt(path, delimiter=",", skip_header=1 if header else 0)
        except (OSError, ValueError) as error:
            print("  Could not read that file:", error)
            continue
        if data.ndim != 2 or data.shape[1] != 6 or np.isnan(data).any():
            print("  Need exactly 6 numeric columns (5 features + label) and no missing values.")
            continue
        X, y = data[:, :5], data[:, 5].astype(int)
        if not set(np.unique(y)) <= {0, 1} or len(set(y)) < 2 or min(np.bincount(y)) < 10:
            print("  Labels must be 0 and 1, with at least 10 samples of each.")
            continue
        return X, y


def split(X, y, test=0.25):
    idx = rng.permutation(len(y))
    cut = int(len(y) * (1 - test))
    return idx[:cut], idx[cut:]


# --------------------------------------------------------------------------
# Step 2: chromosome encoding / decoding (gene expression)
# --------------------------------------------------------------------------
def random_chromosome():
    head = [rng.choice(list(FUNCS) + TERMS) for _ in range(HEAD)]
    tail = [rng.choice(TERMS) for _ in range(TAIL)]
    return head + tail


def express(chrom, F):
    """Decode a K-expression level by level and evaluate it on all samples."""
    nodes, children, queue, nxt = [chrom[0]], [], [0], 1
    children = {}
    for i in queue:
        arity = FUNCS.get(nodes[i], 0)
        children[i] = []
        for _ in range(arity):
            nodes.append(chrom[nxt]); nxt += 1
            children[i].append(len(nodes) - 1); queue.append(len(nodes) - 1)

    def ev(i):
        s = nodes[i]
        if s in FEATURES:
            return F[:, FEATURES.index(s)]
        if s not in FUNCS:
            return np.full(F.shape[0], float(s))
        a = [ev(c) for c in children[i]]
        if s == "+": return a[0] + a[1]
        if s == "-": return a[0] - a[1]
        if s == "*": return a[0] * a[1]
        if s == "min": return np.minimum(a[0], a[1])
        if s == "max": return np.maximum(a[0], a[1])
        return np.abs(a[0])

    return ev(0)


def predict(chrom, F):
    return (express(chrom, F) > 0).astype(int)


def infix(chrom):
    nodes, kids, queue, nxt = [chrom[0]], {}, [0], 1
    for i in queue:
        kids[i] = []
        for _ in range(FUNCS.get(nodes[i], 0)):
            nodes.append(chrom[nxt]); nxt += 1
            kids[i].append(len(nodes) - 1); queue.append(len(nodes) - 1)

    def s(i):
        n = nodes[i]
        if n not in FUNCS: return n
        a = [s(c) for c in kids[i]]
        return f"{n}({a[0]})" if len(a) == 1 else (
            f"{n}({a[0]}, {a[1]})" if n in ("min", "max") else f"({a[0]} {n} {a[1]})")
    return s(0)


# --------------------------------------------------------------------------
# Step 3 & 4: fitness and evaluation metrics
# --------------------------------------------------------------------------
def metrics(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, tp=tp, tn=tn, fp=fp, fn=fn)


def fitness(chrom, F, y):
    m = metrics(y, predict(chrom, F))                # mean of accuracy and F1-score
    return 0.5 * (m["accuracy"] + m["f1"])


# --------------------------------------------------------------------------
# Step 5-7: selection, genetic operators
# --------------------------------------------------------------------------
def tournament(pop, fit):
    i = rng.choice(len(pop), TOURNAMENT, replace=False)
    return pop[i[np.argmax(fit[i])]][:]


def mutate(c):
    for k in range(LENGTH):
        if rng.random() < P_MUT:
            if k == 0:   c[k] = rng.choice(list(FUNCS))          # root must be a function
            elif k < HEAD: c[k] = rng.choice(list(FUNCS) + TERMS)
            else:         c[k] = rng.choice(TERMS)
    return c


def is_transpose(c):
    """Insertion sequence: copy a short fragment into the head (never the root)."""
    if rng.random() < P_IS:
        ln = int(rng.integers(1, 4)); src = int(rng.integers(0, LENGTH - ln))
        dst = int(rng.integers(1, HEAD - ln + 1))
        c[dst:dst + ln] = c[src:src + ln]
    return c


def crossover(a, b):
    r = rng.random()
    if r < P_CX1:
        k = int(rng.integers(1, LENGTH)); return a[:k] + b[k:], b[:k] + a[k:]
    if r < P_CX1 + P_CX2:
        i, j = sorted(rng.choice(np.arange(1, LENGTH), 2, replace=False))
        return a[:i] + b[i:j] + a[j:], b[:i] + a[i:j] + b[j:]
    return a[:], b[:]


# --------------------------------------------------------------------------
# Main GEA loop
# --------------------------------------------------------------------------
def run(X, y):
    tr, te = split(X, y)
    mu, sd = X[tr].mean(0), X[tr].std(0)
    F = (X - mu) / sd
    pop = [random_chromosome() for _ in range(POP_SIZE)]
    hist, best, best_fit = [], None, -1.0
    for g in range(GENERATIONS):
        fit = np.array([fitness(c, F[tr], y[tr]) for c in pop])
        if fit.max() > best_fit:
            best_fit, best = fit.max(), pop[int(fit.argmax())][:]
        hist.append(best_fit)
        if g % 10 == 0 or g == GENERATIONS - 1:
            print(f"Generation {g:>3}: best training fitness = {best_fit:.4f}")
        order = np.argsort(fit)[::-1]
        nxt = [pop[i][:] for i in order[:ELITES]]
        while len(nxt) < POP_SIZE:
            a, b = crossover(tournament(pop, fit), tournament(pop, fit))
            nxt += [is_transpose(mutate(a)), is_transpose(mutate(b))]
        pop = nxt[:POP_SIZE]
    return X, y, F, tr, te, best, hist


def main():
    global POP_SIZE, GENERATIONS, HEAD, P_MUT, TAIL, LENGTH, rng, SEED

    print("=== Week 7: Water Quality Classification using Gene Expression Algorithm ===")
    print("Features:", ", ".join(FEATURES))
    print("Data: 1 = generated water-quality data, 2 = my own CSV file")
    choice = ask_int("Choose data", 1, 1, 2)
    samples = ask_int("Number of generated samples", N_SAMPLES, 100, 20000) if choice == 1 else 0
    POP_SIZE = ask_int("Population size", POP_SIZE, 10, 5000)
    GENERATIONS = ask_int("Number of generations", GENERATIONS, 1, 5000)
    HEAD = ask_int("Head length of chromosome", HEAD, 3, 60)
    P_MUT = ask_float("Mutation rate per symbol (0 to 1)", P_MUT, 0.0, 1.0)
    SEED = ask_int("Random seed", SEED, 0, 2**31 - 1)
    TAIL = HEAD * (MAX_ARITY - 1) + 1
    LENGTH = HEAD + TAIL
    rng = np.random.default_rng(SEED)

    if choice == 1:
        X, y = make_data(samples)
    else:
        X, y = load_csv()
    print(f"\nData: {len(y)} samples, {int(y.sum())} safe and {int(len(y) - y.sum())} unsafe\n")

    X, y, F, tr, te, best, hist = run(X, y)
    print("\nBest chromosome :", " ".join(best))
    print("Evolved rule    : SAFE if", infix(best), "> 0")
    print("(features are z-score normalised before the rule is applied)\n")
    for name, idx in (("Train", tr), ("Test", te)):
        m = metrics(y[idx], predict(best, F[idx]))
        print(f"{name:5} -> accuracy {m['accuracy']:.3f}  precision {m['precision']:.3f}  "
              f"recall {m['recall']:.3f}  F1 {m['f1']:.3f}  "
              f"[TP {m['tp']} TN {m['tn']} FP {m['fp']} FN {m['fn']}]")

    output = Path(__file__).resolve().parent / "screenshots" / "water-quality-gea.png"
    output.parent.mkdir(exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
        a.plot(hist)
        a.set(title="Best training fitness", xlabel="Generation", ylabel="Fitness")
        a.grid(alpha=.2)
        m = metrics(y[te], predict(best, F[te]))
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        b.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            b.text(j, i, v, ha="center", va="center")
        b.set(title="Test confusion matrix", xticks=[0, 1], yticks=[0, 1],
              xticklabels=["Unsafe", "Safe"], yticklabels=["Unsafe", "Safe"],
              xlabel="Predicted", ylabel="Actual")
        fig.tight_layout()
        fig.savefig(output, dpi=160)
        print(f"Saved screenshots/{output.name}")
    except ImportError:
        print("matplotlib is not installed, so the plot was skipped.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nInput ended. Program stopped.")
