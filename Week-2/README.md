# Week 2: University Timetable Optimization using Particle Swarm Optimization

## Aim
To generate a clash-free and well balanced university timetable using Particle Swarm Optimization (PSO).

## Short description
Every particle is a point in a 12-dimensional space (a room and a timeslot for each of six courses). The particles move through the space guided by their own best position and the best position of the whole swarm. Positions are rounded to valid rooms and timeslots before the timetable is evaluated.

## Algorithm used
Particle Swarm Optimization with a linearly decreasing inertia weight

## Problem being solved
Place six courses in rooms and timeslots so that there are no faculty clashes, room clashes or wrong room types (hard constraints), while also reducing idle gaps in a faculty member's day and balancing the number of classes on Monday, Wednesday and Friday (soft constraints).

## Technologies / libraries used
`numpy`, `matplotlib`.

## Files in this folder
- `program.py` : the interactive Python program.
- `algorithm.txt` : the algorithm in numbered steps.
- `pseudocode.txt` : simple pseudocode.
- `screenshots/` : output screenshots (see below).
- `test_program.py` : unit tests (run `python3 -m unittest -v`).
- `notebooks/University_Timetable_PSO.ipynb` : the original notebook version.

## How to execute
From the repository root, install the libraries once (`pip install -r requirements.txt`), then run:

```bash
cd Week-2
python3 program.py
```

The program asks for its inputs. Number of particles, number of iterations, random seed and the name of the output picture (press Enter to keep the default).
Invalid values are rejected and the question is asked again.

## Expected output
The program prints the best cost, the number of hard violations, the iterations used and the timetable (course, faculty, room, timeslot). It also saves a picture of the timetable and the convergence curve. A best cost of 0 means a perfect timetable.

## Screenshots
- ![Program run with sample inputs and the final timetable (real captured terminal session)](screenshots/terminal-output.png)
  `screenshots/terminal-output.png`: Program run with sample inputs and the final timetable (real captured terminal session)
- ![Timetable and convergence plot saved by this run of the program](screenshots/pso-timetable.png)
  `screenshots/pso-timetable.png`: Timetable and convergence plot saved by this run of the program
- ![Plot from the original command line version](screenshots/original-cli-output.png)
  `screenshots/original-cli-output.png`: Plot from the original command line version
- ![Plot produced by the notebook](screenshots/notebook-plot.png)
  `screenshots/notebook-plot.png`: Plot produced by the notebook

The image `terminal-output.png` is a picture of the real terminal session captured while running `program.py` with the sample inputs shown in it; the raw text of that session is saved in `screenshots/terminal-output.txt`.
