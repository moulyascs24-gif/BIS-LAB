# Week 6: Solar Panel Placement using Parallel Cellular Algorithm

## Aim
To place solar panels on a roof so that the total sunlight received is as large as possible using a Parallel Cellular Algorithm (PCA).

## Short description
Many candidate layouts live in the cells of a small grid. In every iteration all cells are updated at the same time: each cell tries a new layout and copies good positions from the best layout among its neighbours, and keeps the new layout only if it is not worse.

## Algorithm used
Parallel (synchronous) Cellular Algorithm with Moore neighbourhood

## Problem being solved
A 14 x 18 roof receives different amounts of sunlight: more towards the top, with shaded zones around (4, 5) and (10, 13). Choose the cells for 8 panels (all different) so that the sum of irradiance of the chosen cells is maximum.

## Technologies / libraries used
`numpy`, `matplotlib`.

## Files in this folder
- `program.py` : the interactive Python program.
- `algorithm.txt` : the algorithm in numbered steps.
- `pseudocode.txt` : simple pseudocode.
- `screenshots/` : output screenshots (see below).
- `notebooks/Solar_Panel_Placement_PCA.ipynb` : the original notebook version.

## How to execute
From the repository root, install the libraries once (`pip install -r requirements.txt`), then run:

```bash
cd Week-6
python3 program.py
```

The program asks for its inputs. Roof rows and columns, number of panels, shaded zones (default or typed), cellular grid size, number of iterations and random seed (press Enter to keep the default).
Invalid values are rejected and the question is asked again.

## Expected output
The program prints the normalised energy (for example 7.99/8), the position and irradiance of every panel and saves a picture of the roof with the panels and the convergence curve. With the default inputs the energy is 7.99/8.

## Screenshots
- ![Program run with sample inputs and the panel positions (real captured terminal session)](screenshots/terminal-output.png)
  `screenshots/terminal-output.png`: Program run with sample inputs and the panel positions (real captured terminal session)
- ![Roof irradiance, panel positions and convergence curve saved by this run](screenshots/solar-panel-placement-pca.png)
  `screenshots/solar-panel-placement-pca.png`: Roof irradiance, panel positions and convergence curve saved by this run
- ![Plot produced by the notebook](screenshots/notebook-plot.png)
  `screenshots/notebook-plot.png`: Plot produced by the notebook

The image `terminal-output.png` is a picture of the real terminal session captured while running `program.py` with the sample inputs shown in it; the raw text of that session is saved in `screenshots/terminal-output.txt`.
