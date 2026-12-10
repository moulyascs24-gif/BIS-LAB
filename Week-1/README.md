# Week 1: University Timetable Optimization using Genetic Algorithm

## Aim
To generate a clash-free weekly timetable for a university department using a Genetic Algorithm (GA).

## Short description
Six courses taught by four faculty members must each be given a room and a timeslot. The GA starts with random timetables and improves them generation after generation using selection, crossover and mutation until no clash is left.

## Algorithm used
Genetic Algorithm (tournament selection, single-point crossover, mutation, elitism)

## Problem being solved
Courses CS101, CS102, CS103, EE101, EE102 and MATH101 must be placed in Room 101, Room 102 (lecture halls) or Lab A (laboratory) at one of five timeslots. A faculty member cannot teach two classes at the same time, a room cannot hold two classes at the same time, and every course needs a room of the correct type (CS102 and EE102 need the lab).

## Technologies / libraries used
Python 3 standard library only (`random`, `copy`).

## Files in this folder
- `program.py` : the interactive Python program.
- `algorithm.txt` : the algorithm in numbered steps.
- `pseudocode.txt` : simple pseudocode.
- `screenshots/` : output screenshots (see below).
- `notebooks/` : the original Colab notebooks (`University_Timetable_Optimization.ipynb` and the shorter `University_Timetable_GA.ipynb`).

## How to execute
From the repository root, install the libraries once (`pip install -r requirements.txt`), then run:

```bash
cd Week-1
python3 program.py
```

The program asks for its inputs. Population size, number of generations, mutation rate, tournament size and random seed (press Enter to keep the default).
Invalid values are rejected and the question is asked again.

## Expected output
The program prints the best fitness every 10 generations, a message when a perfect schedule (fitness 1.0) is found, and the final timetable as a table with course, faculty, room and timeslot. With the sample inputs a perfect timetable is found in generation 1.

## Screenshots
- ![Program run with sample inputs and the generated timetable (real captured terminal session)](screenshots/terminal-output.png)
  `screenshots/terminal-output.png`: Program run with sample inputs and the generated timetable (real captured terminal session)
- ![Original Colab notebook output](screenshots/colab-notebook-output.png)
  `screenshots/colab-notebook-output.png`: Original Colab notebook output
- ![Plot produced by `notebooks/University_Timetable_GA.ipynb`](screenshots/colab-notebook-plot.png)
  `screenshots/colab-notebook-plot.png`: Plot produced by `notebooks/University_Timetable_GA.ipynb`

The image `terminal-output.png` is a picture of the real terminal session captured while running `program.py` with the sample inputs shown in it; the raw text of that session is saved in `screenshots/terminal-output.txt`.
