"""Week 4: Network intrusion detection feature selection using Cuckoo Search.

Cuckoo Search chooses a small set of features that still lets a decision tree
classify network records accurately. You can use a generated dataset or your own
CSV file (numeric features, class label in the last column).

Run:  python3 program.py
"""
import math
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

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


def load_dataset():
    """Return (X, y): a synthetic dataset or a CSV file chosen by the user."""
    print("Dataset: 1 = synthetic network data (generated), 2 = my own CSV file")
    choice = ask_int("Choose dataset", 1, 1, 2)
    if choice == 2:
        while True:
            path = input("CSV path (numeric features, class label in the last column): ").strip()
            header = input("Does the file have a header row? (y/n) [default y]: ").strip().lower() != "n"
            try:
                data = np.genfromtxt(path, delimiter=",", skip_header=1 if header else 0)
            except (OSError, ValueError) as error:
                print("  Could not read that file:", error)
                continue
            if data.ndim != 2 or data.shape[1] < 3 or np.isnan(data).any():
                print("  The CSV needs at least 2 feature columns, a label column and no missing values.")
                continue
            X, y = data[:, :-1], data[:, -1].astype(int)
            if y.min() < 0 or len(np.unique(y)) < 2 or np.bincount(y).min() < 5:
                print("  Labels must be 0,1,... and every class needs at least 5 rows.")
                continue
            return X, y
    samples = ask_int("Number of samples", 1000, 100, 100000)
    features = ask_int("Number of features", 20, 3, 200)
    informative = ask_int("Informative features", min(8, features - 1), 1, features - 1)
    redundant = ask_int("Redundant features", min(4, features - informative), 0, features - informative)
    data_seed = ask_int("Dataset random seed", 42, 0, 2**31 - 1)
    return make_classification(
        n_samples=samples,
        n_features=features,
        n_informative=informative,
        n_redundant=redundant,
        random_state=data_seed
    )


def cuckoo_feature_selection(X, y, n_nests=15, iterations=30,
                             pa=0.25, penalty=0.05, seed=42):
    rng = np.random.default_rng(seed)
    n_features = X.shape[1]

    # Test data is kept separate from feature selection.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25,
        stratify=y_dev, random_state=seed
    )

    cache = {}

    def evaluate(position):
        # Convert continuous position into a binary feature mask.
        probabilities = 1 / (1 + np.exp(-position))
        mask = rng.random(n_features) < probabilities

        if not mask.any():
            mask[rng.integers(n_features)] = True

        key = tuple(mask)

        if key not in cache:
            model = DecisionTreeClassifier(
                max_depth=5, random_state=seed
            )
            model.fit(X_train[:, mask], y_train)
            predictions = model.predict(X_val[:, mask])
            accuracy = accuracy_score(y_val, predictions)

            cost = (
                1 - accuracy
                + penalty * mask.sum() / n_features
            )
            cache[key] = (cost, accuracy)

        cost, accuracy = cache[key]
        return cost, accuracy, mask

    def levy_flight():
        beta = 1.5
        sigma = (
            math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
            / (
                math.gamma((1 + beta) / 2)
                * beta * 2 ** ((beta - 1) / 2)
            )
        ) ** (1 / beta)

        u = rng.normal(0, sigma, n_features)
        v = rng.normal(0, 1, n_features)
        return u / (np.abs(v) + 1e-10) ** (1 / beta)

    nests = rng.uniform(-2, 2, (n_nests, n_features))
    results = [evaluate(position) for position in nests]

    best = min(results, key=lambda result: result[0])
    best_mask = best[2].copy()
    best_cost, best_accuracy = best[:2]

    for _ in range(iterations):
        for i in range(n_nests):
            candidate = np.clip(
                nests[i] + 0.5 * levy_flight(), -6, 6
            )
            result = evaluate(candidate)

            j = rng.integers(n_nests)
            if result[0] < results[j][0]:
                nests[j] = candidate
                results[j] = result

        # Replace a fraction of the worst nests.
        count = int(pa * n_nests)
        worst = sorted(
            range(n_nests),
            key=lambda j: results[j][0],
            reverse=True
        )[:count]

        for j in worst:
            nests[j] = rng.uniform(-2, 2, n_features)
            results[j] = evaluate(nests[j])

        # Preserve the best solution found across all iterations.
        current = min(results, key=lambda result: result[0])
        if current[0] < best_cost:
            best_cost, best_accuracy = current[:2]
            best_mask = current[2].copy()

    model = DecisionTreeClassifier(max_depth=5, random_state=seed)
    model.fit(X_dev[:, best_mask], y_dev)
    test_accuracy = accuracy_score(
        y_test, model.predict(X_test[:, best_mask])
    )

    return np.flatnonzero(best_mask), best_accuracy, test_accuracy


def main():
    print("=== Week 4: NIDS Feature Selection using Cuckoo Search ===")
    X, y = load_dataset()
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, classes = {sorted(set(y.tolist()))}")
    nests = ask_int("Number of nests", 15, 2, 500)
    iterations = ask_int("Number of iterations", 30, 1, 2000)
    pa = ask_float("Abandon probability pa (0 to 1)", 0.25, 0.0, 1.0)
    penalty = ask_float("Feature-count penalty", 0.05, 0.0, 1.0)
    seed = ask_int("Random seed", 42, 0, 2**31 - 1)
    print("\nRunning Cuckoo Search ...")
    selected, validation_accuracy, test_accuracy = (
        cuckoo_feature_selection(X, y, nests, iterations, pa, penalty, seed)
    )
    print("\nSelected feature indices:", selected.tolist())
    print("Number of selected features:", len(selected), "out of", X.shape[1])
    print(f"Validation accuracy: {validation_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nInput ended. Program stopped.")
