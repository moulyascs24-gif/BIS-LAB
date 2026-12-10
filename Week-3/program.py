"""Week 3: PCB routing using Ant Colony Optimization (ACO).

A printed circuit board is a grid with free cells (0) and obstacles (1). Each net
joins a source pin to a destination pin. Ants build routes cell by cell using
pheromone and a distance heuristic. The program asks for the ACO parameters and
prints the best routing found.

Run:  python3 program.py
"""
import math
import random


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


def ask_point(prompt, rows, cols):
    """Read a cell as 'row col' (0-based) and check it is on the board."""
    while True:
        parts = input(f"{prompt} (row col): ").split()
        if len(parts) == 2 and all(p.lstrip("-").isdigit() for p in parts):
            r, c = int(parts[0]), int(parts[1])
            if 0 <= r < rows and 0 <= c < cols:
                return (r, c)
        print(f"  Enter two numbers: row 0-{rows - 1} and column 0-{cols - 1}.")


def aco_pcb(grid, nets, ants=40, iterations=100,
            alpha=1, beta=3, rho=0.2, Q=100,
            bend_penalty=2, seed=42):

    rng = random.Random(seed)
    rows, cols = len(grid), len(grid[0])
    pheromone = {}

    best_routing = None
    best_cost = math.inf

    # Undirected edge: both directions share pheromone.
    def edge(a, b):
        return tuple(sorted((a, b)))

    def neighbors(cell):
        r, c = cell
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                yield nr, nc

    terminals = {point for net in nets for point in net}

    for _ in range(iterations):
        complete_solutions = []

        for _ in range(ants):
            occupied = set()
            routing = {}
            total_cost = 0

            order = list(range(len(nets)))
            rng.shuffle(order)

            for net_id in order:
                source, destination = nets[net_id]
                current = source
                path = [source]
                visited = {source}
                direction = None
                path_cost = 0

                other_terminals = terminals - {source, destination}

                while current != destination:
                    candidates = []
                    weights = []

                    for nxt in neighbors(current):
                        r, c = nxt

                        if (grid[r][c] == 1 or nxt in occupied
                                or nxt in visited
                                or nxt in other_terminals):
                            continue

                        new_direction = (
                            nxt[0] - current[0],
                            nxt[1] - current[1]
                        )

                        turn = (
                            direction is not None
                            and new_direction != direction
                        )

                        distance = (
                            abs(r - destination[0])
                            + abs(c - destination[1])
                        )

                        heuristic = 1 / (
                            1 + distance + bend_penalty * turn
                        )

                        key = (net_id, edge(current, nxt))
                        tau = pheromone.get(key, 1.0)

                        candidates.append(nxt)
                        weights.append(tau**alpha * heuristic**beta)

                    if not candidates:
                        break  # Dead end: discard this ant's attempt.

                    nxt = rng.choices(candidates, weights=weights)[0]
                    new_direction = (
                        nxt[0] - current[0],
                        nxt[1] - current[1]
                    )

                    turn = (
                        direction is not None
                        and new_direction != direction
                    )

                    path_cost += 1 + bend_penalty * turn
                    direction = new_direction
                    current = nxt
                    path.append(current)
                    visited.add(current)

                if current != destination:
                    break

                routing[net_id] = path
                occupied.update(path)
                total_cost += path_cost

            if len(routing) == len(nets):
                complete_solutions.append((routing, total_cost))

                if total_cost < best_cost:
                    best_routing = routing
                    best_cost = total_cost

        # Evaporate existing pheromones.
        for key in pheromone:
            pheromone[key] = max(
                0.01, (1 - rho) * pheromone[key]
            )

        # Reinforce edges belonging to complete solutions.
        for routing, cost in complete_solutions:
            deposit = Q / max(cost, 1)

            for net_id, path in routing.items():
                for a, b in zip(path, path[1:]):
                    key = (net_id, edge(a, b))
                    pheromone[key] = (
                        pheromone.get(key, 1.0) + deposit
                    )

    return best_routing, best_cost


DEFAULT_GRID = [
    [0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 1, 0],
    [0, 0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 0]
]
# Each net contains (source, destination), using (row, column).
DEFAULT_NETS = [
    ((0, 0), (5, 0)),
    ((0, 5), (5, 5))
]


def read_board():
    """Return (grid, nets): either the default board or one typed by the user."""
    if ask_yes_no("Use the default 6 x 6 board with 2 nets?", "y"):
        return DEFAULT_GRID, DEFAULT_NETS
    rows = ask_int("Number of rows", 6, 2, 20)
    cols = ask_int("Number of columns", 6, 2, 20)
    print(f"Enter {rows} rows of {cols} digits (0 = free, 1 = obstacle), e.g. 000100")
    grid = []
    while len(grid) < rows:
        line = input(f"  Row {len(grid)}: ").strip()
        if len(line) == cols and set(line) <= {"0", "1"}:
            grid.append([int(ch) for ch in line])
        else:
            print(f"  Type exactly {cols} characters, each 0 or 1.")
    count = ask_int("Number of nets", 2, 1, 10)
    nets, used = [], set()
    for n in range(count):
        while True:
            src = ask_point(f"Net {n + 1} source", rows, cols)
            dst = ask_point(f"Net {n + 1} destination", rows, cols)
            ok = (src != dst and src not in used and dst not in used
                  and grid[src[0]][src[1]] == 0 and grid[dst[0]][dst[1]] == 0)
            if ok:
                break
            print("  Pins must be different, unused and on free cells. Try again.")
        used.update([src, dst])
        nets.append((src, dst))
    return grid, nets


def show_board(grid, nets, routing):
    """Print the board: # obstacle, . free, letters = net paths, upper case = pins."""
    canvas = [["#" if v else "." for v in row] for row in grid]
    for net_id, path in routing.items():
        letter = chr(ord("a") + net_id)
        for r, c in path:
            canvas[r][c] = letter
        for r, c in nets[net_id]:
            canvas[r][c] = letter.upper()
    for row in canvas:
        print("  " + " ".join(row))


def main():
    print("=== Week 3: PCB Routing using Ant Colony Optimization ===")
    grid, nets = read_board()
    ants = ask_int("Number of ants", 40, 1, 2000)
    iterations = ask_int("Number of iterations", 100, 1, 10000)
    alpha = ask_float("Pheromone importance alpha", 1, 0, 10)
    beta = ask_float("Heuristic importance beta", 3, 0, 10)
    rho = ask_float("Evaporation rate rho (0 to 1)", 0.2, 0, 1)
    Q = ask_float("Pheromone deposit Q", 100, 0.1, 100000)
    bend_penalty = ask_float("Bend penalty", 2, 0, 20)
    seed = ask_int("Random seed", 42, 0, 2**31 - 1)
    print("\nRunning ACO ...")

    routing, cost = aco_pcb(grid, nets, ants, iterations, alpha, beta,
                            rho, Q, bend_penalty, seed)

    if routing is None:
        print("No complete routing found. Try more ants or iterations.")
        return
    print("Best routing cost:", cost)
    for net_id in sorted(routing):
        print(f"Net {net_id + 1}: {routing[net_id]}")
    print("\nBoard (# obstacle, . free, letters = routes, capital = pins):")
    show_board(grid, nets, routing)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nInput ended. Program stopped.")
