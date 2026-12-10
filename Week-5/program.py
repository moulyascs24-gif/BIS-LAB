"""Week 5: Network intrusion detection feature selection using the Grey Wolf Optimizer.

The three best wolves (alpha, beta, delta) guide the pack towards a small set of
features that still lets a decision tree classify network records accurately. You
can use a generated dataset or your own CSV file (numeric features, class label
in the last column).

Run:  python3 program.py
"""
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


def gwo_feature_selection(X, y, wolves=15, iterations=30,
                          penalty=0.05, seed=42):
    rng = np.random.default_rng(seed)
    features = X.shape[1]

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25,
        stratify=y_dev, random_state=seed
    )

    cache = {}

    def evaluate(position):
        # Convert position to a binary feature mask.
        mask = position >= 0.5
        if not mask.any():
            mask[np.argmax(position)] = True

        key = tuple(mask)

        if key not in cache:
            model = DecisionTreeClassifier(
                max_depth=5, random_state=seed
            )
            model.fit(X_train[:, mask], y_train)
            accuracy = accuracy_score(
                y_val, model.predict(X_val[:, mask])
            )
            cost = 1 - accuracy + penalty * mask.sum() / features
            cache[key] = (cost, accuracy)

        cost, accuracy = cache[key]
        return cost, accuracy, mask

    positions = rng.random((wolves, features))
    best_cost = float("inf")
    best_mask = None
    best_accuracy = 0

    for t in range(iterations + 1):
        results = [evaluate(position) for position in positions]
        ranking = np.argsort([result[0] for result in results])

        current = results[ranking[0]]
        if current[0] < best_cost:
            best_cost, best_accuracy = current[:2]
            best_mask = current[2].copy()

        if t == iterations:
            break

        # Three best wolves guide the population.
        leaders = positions[ranking[:3]].copy()
        a = 2 * (1 - t / iterations)
        updated = np.empty_like(positions)

        for i in range(wolves):
            proposals = []

            for leader in leaders:
                r1 = rng.random(features)
                r2 = rng.random(features)

                A = 2 * a * r1 - a
                C = 2 * r2
                D = np.abs(C * leader - positions[i])

                proposals.append(leader - A * D)

            updated[i] = np.mean(proposals, axis=0)

        positions = np.clip(updated, 0, 1)

    # Evaluate the selected subset on untouched test data.
    model = DecisionTreeClassifier(max_depth=5, random_state=seed)
    model.fit(X_dev[:, best_mask], y_dev)
    test_accuracy = accuracy_score(
        y_test, model.predict(X_test[:, best_mask])
    )

    return np.flatnonzero(best_mask), best_accuracy, test_accuracy


def main():
    print("=== Week 5: NIDS Feature Selection using Grey Wolf Optimizer ===")
    X, y = load_dataset()
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, classes = {sorted(set(y.tolist()))}")
    wolves = ask_int("Number of wolves", 15, 4, 500)
    iterations = ask_int("Number of iterations", 30, 1, 2000)
    penalty = ask_float("Feature-count penalty", 0.05, 0.0, 1.0)
    seed = ask_int("Random seed", 42, 0, 2**31 - 1)
    print("\nRunning Grey Wolf Optimizer ...")
    selected, validation_accuracy, test_accuracy = (
        gwo_feature_selection(X, y, wolves, iterations, penalty, seed)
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
