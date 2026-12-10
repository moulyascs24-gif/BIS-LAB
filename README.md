# BIS Lab: Bio-Inspired Systems Laboratory

Programs for the Bio-Inspired Systems (BIS) laboratory, B.M.S. College of Engineering.
Each week has its own folder with a README, the algorithm, simple pseudocode, an
interactive Python program and screenshots of its output.

Student: Harshith M (1BM24CS113)

## Table of contents
1. [Week 1: University Timetable Optimization using Genetic Algorithm](Week-1/README.md)
2. [Week 2: University Timetable Optimization using Particle Swarm Optimization](Week-2/README.md)
3. [Week 3: PCB Routing using Ant Colony Optimization](Week-3/README.md)
4. [Week 4: Feature Selection for Network Intrusion Detection using Cuckoo Search](Week-4/README.md)
5. [Week 5: Feature Selection for Network Intrusion Detection using Grey Wolf Optimizer](Week-5/README.md)
6. [Week 6: Solar Panel Placement using Parallel Cellular Algorithm](Week-6/README.md)
7. [Week 7: Water Quality Classification using Gene Expression Algorithm](Week-7/README.md)

## Experiments

| Week | Experiment | Technique |
| --- | --- | --- |
| [Week 1](Week-1/README.md) | University Timetable Optimization using Genetic Algorithm | Genetic Algorithm |
| [Week 2](Week-2/README.md) | University Timetable Optimization using Particle Swarm Optimization | Particle Swarm Optimization |
| [Week 3](Week-3/README.md) | PCB Routing using Ant Colony Optimization | Ant Colony Optimization |
| [Week 4](Week-4/README.md) | Feature Selection for Network Intrusion Detection using Cuckoo Search | Cuckoo Search |
| [Week 5](Week-5/README.md) | Feature Selection for Network Intrusion Detection using Grey Wolf Optimizer | Grey Wolf Optimizer |
| [Week 6](Week-6/README.md) | Solar Panel Placement using Parallel Cellular Algorithm | Parallel Cellular Algorithm |
| [Week 7](Week-7/README.md) | Water Quality Classification using Gene Expression Algorithm | Gene Expression Algorithm |

## Folder structure
```
BIS-Lab/
├── Week-1/ ... Week-7/
│   ├── README.md        aim, description, how to run, expected output
│   ├── algorithm.txt    algorithm in numbered steps
│   ├── pseudocode.txt   simple pseudocode
│   ├── program.py       interactive Python program
│   ├── screenshots/     output screenshots
│   └── notebooks/       original Colab/Jupyter notebooks (kept for reference)
├── README.md
└── requirements.txt
```

## Installation
Python 3.9 or newer is needed.

```bash
git clone https://github.com/harshith-murali/BIS-Lab.git
cd BIS-Lab
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running a program
```bash
cd Week-1
python3 program.py
```
Every program asks for its parameters (population size, iterations, seed and so on).
Press Enter to accept the default value shown in square brackets. Invalid inputs are
rejected and asked again. The Week 2 unit tests run with `cd Week-2 && python3 -m unittest -v`.

## Notes
- Weeks 4 and 5 can use a generated dataset or your own CSV file. Week 7 can use generated
  water-quality data or your own CSV file. The generated data are synthetic and only
  demonstrate the algorithms; the accuracies are not a benchmark on real data.
- Screenshots named `terminal-output.png` are pictures of the real terminal session of the
  program run with the sample inputs visible in the picture. The raw text of each session is
  in `screenshots/terminal-output.txt`. Other PNG files are plots saved by the programs or notebooks.
