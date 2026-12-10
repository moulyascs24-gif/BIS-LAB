"""Week 6: Solar panel placement using a Parallel Cellular Algorithm (PCA).

A roof is a grid whose cells receive different amounts of sunlight (some parts are
shaded). A grid of "cells" each holds one candidate layout of solar panels. In every
iteration all cells are updated together: each cell learns from the best layout in
its neighbourhood and keeps a new layout only if it is not worse.

Run:  python3 program.py
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np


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


def ask_yes_no(prompt, default="y"):
    while True:
        try:
            text = input(f"{prompt} (y/n) [default {default}]: ").strip().lower()
        except EOFError:
            print()
            return default == "y"
        if text == "":
            text = default
        if text in ("y", "n"):
            return text == "y"
        print("  Please type y or n.")


def read_shade_centers(rows, cols):
    """Default shaded zones (4,5) and (10,13), or zones typed by the user."""
    default = [(4, 5), (10, 13)]
    if all(r < rows and c < cols for r, c in default) and ask_yes_no(
            "Use the default shaded zones (4,5) and (10,13)?", "y"):
        return default
    count = ask_int("Number of shaded zones", 2, 0, 10)
    centers = []
    for k in range(count):
        while True:
            parts = input(f"  Shade centre {k + 1} (row col): ").split()
            if len(parts) == 2 and all(p.isdigit() for p in parts):
                r, c = int(parts[0]), int(parts[1])
                if r < rows and c < cols:
                    centers.append((r, c))
                    break
            print(f"  Enter row 0-{rows - 1} and column 0-{cols - 1}.")
    return centers


def build_irradiance(ROWS, COLS, SHADE_CENTERS):
    """Relative sunlight on each roof cell: brighter towards the top, minus shade."""
    r, c = np.mgrid[0:ROWS, 0:COLS]
    sun = 0.72 + 0.28 * r / max(1, ROWS - 1) + 0.05 * np.sin(c / 2)
    for sr, sc in SHADE_CENTERS:
        sun -= 0.65 * np.exp(-((r - sr) ** 2 + (c - sc) ** 2) / 7)
    return np.clip(sun, 0.05, 1)


def run_pca(ROWS, COLS, PANELS, SHADE_CENTERS, CELL_ROWS, CELL_COLS, ITERATIONS, SEED):
    rng = np.random.default_rng(SEED)
    if not 1 <= PANELS <= ROWS * COLS:
        raise ValueError("Panels must fit in the grid")
    sun = build_irradiance(ROWS, COLS, SHADE_CENTERS)

    def state():
        return rng.choice(ROWS * COLS, PANELS, False)

    def value(x):
        return sun[np.unravel_index(x, (ROWS, COLS))].sum()

    cells = [[state() for _ in range(CELL_COLS)] for _ in range(CELL_ROWS)]
    best = max((x for row in cells for x in row), key=value)
    hist = [value(best)]
    for _ in range(ITERATIONS):
        old = [[x.copy() for x in row] for row in cells]
        new = [[None] * CELL_COLS for _ in range(CELL_ROWS)]
        for i in range(CELL_ROWS):
            for j in range(CELL_COLS):
                hood = [
                    old[x][y]
                    for x in range(max(0, i - 1), min(CELL_ROWS, i + 2))
                    for y in range(max(0, j - 1), min(CELL_COLS, j + 2))
                    if (x, y) != (i, j)
                ]
                guide = max(hood, key=value) if hood else old[i][j]
                child = old[i][j].copy()
                ids = rng.choice(PANELS, max(1, PANELS // 4), False)
                available = np.setdiff1d(np.arange(ROWS * COLS), np.delete(child, ids))
                child[ids] = rng.choice(available, len(ids), False)
                for k in rng.choice(PANELS, min(2, PANELS), False):
                    if rng.random() < 0.5 and guide[k] not in np.delete(child, k):
                        child[k] = guide[k]
                new[i][j] = child if value(child) >= value(old[i][j]) else old[i][j]
        cells = new
        candidate = max((x for row in cells for x in row), key=value)
        if value(candidate) > value(best):
            best = candidate.copy()
        hist.append(value(best))
    return sun, best, value(best), hist


def main():
    print("=== Week 6: Solar Panel Placement using Parallel Cellular Algorithm ===")
    rows = ask_int("Roof rows", 14, 2, 60)
    cols = ask_int("Roof columns", 18, 2, 60)
    panels = ask_int("Number of solar panels", 8, 1, rows * cols)
    shade = read_shade_centers(rows, cols)
    cell_rows = ask_int("Cellular grid rows", 6, 1, 30)
    cell_cols = ask_int("Cellular grid columns", 6, 1, 30)
    iterations = ask_int("Number of iterations", 180, 1, 5000)
    seed = ask_int("Random seed", 19, 0, 2**31 - 1)
    print("\nRunning PCA ...")

    sun, best, energy, hist = run_pca(rows, cols, panels, shade, cell_rows,
                                      cell_cols, iterations, seed)
    pr, pc = np.unravel_index(best, (rows, cols))

    print(f"Panels: {panels}; normalized energy: {energy:.2f}/{panels}")
    print("Panel positions (row, column):")
    for k in np.argsort(pr * cols + pc):
        print(f"  Panel at ({pr[k]}, {pc[k]})  irradiance = {sun[pr[k], pc[k]]:.2f}")

    output = Path(__file__).resolve().parent / "screenshots" / "solar-panel-placement-pca.png"
    output.parent.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    im = a.imshow(sun, origin="lower", cmap="YlOrRd", vmin=0, vmax=1)
    a.scatter(pc, pr, marker="s", s=130, c="#1677a8", edgecolor="white")
    a.set(title="Irradiance and panel locations", xlabel="Column", ylabel="Row")
    fig.colorbar(im, ax=a, label="Relative irradiance")
    b.plot(hist)
    b.set(title="Best layout energy", xlabel="Iteration", ylabel="Energy")
    b.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    print(f"Saved screenshots/{output.name}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nInput ended. Program stopped.")
