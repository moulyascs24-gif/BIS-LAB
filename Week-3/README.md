# Week 3: PCB Routing using Ant Colony Optimization

## Aim
To route the nets of a printed circuit board (PCB) with the minimum total cost using Ant Colony Optimization (ACO).

## Short description
The board is a grid of free cells and obstacles. Each net joins a source pin to a destination pin. Artificial ants walk across the grid choosing the next cell using pheromone and a distance rule. Short routes with few bends get more pheromone, so later ants follow them.

## Algorithm used
Ant Colony Optimization with pheromone evaporation and a bend penalty

## Problem being solved
Connect every source pin to its destination pin moving only up, down, left or right, avoiding obstacles, without two nets sharing a cell and without crossing another net's pin. The cost of a routing is the total wire length plus a penalty for every bend.

## Technologies / libraries used
Python 3 standard library only (`random`, `math`).

## Files in this folder
- `program.py` : the interactive Python program.
- `algorithm.txt` : the algorithm in numbered steps.
- `pseudocode.txt` : simple pseudocode.
- `screenshots/` : output screenshots (see below).
- `notebooks/` : the original Colab notebooks (`Ant Colony Optimization.ipynb` and `PCB_Routing_ACO.ipynb`).

## How to execute
From the repository root, install the libraries once (`pip install -r requirements.txt`), then run:

```bash
cd Week-3
python3 program.py
```

The program asks for its inputs. Choose the default 6 x 6 board or type your own board and nets; then the number of ants, iterations, alpha, beta, evaporation rate, pheromone deposit Q, bend penalty and random seed (press Enter to keep the default).
Invalid values are rejected and the question is asked again.

## Expected output
The program prints the best routing cost, the list of cells of every net and a picture of the board in text form (`#` obstacle, `.` free cell, letters for the routes, capital letters for the pins). For the default board the best cost is 10.

## Screenshots
- ![Program run with sample inputs and the routed board (real captured terminal session)](screenshots/terminal-output.png)
  `screenshots/terminal-output.png`: Program run with sample inputs and the routed board (real captured terminal session)
- ![Plot produced by `notebooks/PCB_Routing_ACO.ipynb`](screenshots/notebook-plot.png)
  `screenshots/notebook-plot.png`: Plot produced by `notebooks/PCB_Routing_ACO.ipynb`

The image `terminal-output.png` is a picture of the real terminal session captured while running `program.py` with the sample inputs shown in it; the raw text of that session is saved in `screenshots/terminal-output.txt`.
