# Week 7: Water Quality Classification using Gene Expression Algorithm

## Aim
To evolve a classification rule that decides whether a water sample is safe or unsafe from its pH, turbidity, dissolved oxygen, conductivity and temperature using a Gene Expression Algorithm (GEA).

## Short description
Each chromosome is a string of symbols that is decoded (expressed) into a mathematical expression over the five water-quality features. A sample is classified as safe when the expression value is greater than 0. The GEA evolves the chromosomes using selection, crossover, mutation and transposition, and the best rule is evaluated using accuracy, precision, recall and F1-score.

## Algorithm used
Gene Expression Algorithm (Gene Expression Programming with a head and tail chromosome)

## Problem being solved
Water quality depends on pH, turbidity, dissolved oxygen, conductivity and temperature. Using labelled water-quality data, evolve a classification expression or rule that classifies water samples as safe or unsafe.

## Technologies / libraries used
`numpy`, `matplotlib` (the plot is skipped if matplotlib is missing).

## Files in this folder
- `program.py` : the interactive Python program.
- `algorithm.txt` : the algorithm in numbered steps.
- `pseudocode.txt` : simple pseudocode.
- `screenshots/` : output screenshots (see below).
- `notebooks/Water_Quality_GEA.ipynb` : notebook version of the program.

## How to execute
From the repository root, install the libraries once (`pip install -r requirements.txt`), then run:

```bash
cd Week-7
python3 program.py
```

The program asks for its inputs. Data choice (generated data, or your own CSV file with 5 feature columns followed by a 0/1 label), number of samples, population size, number of generations, head length, mutation rate and random seed (press Enter to keep the default).
Invalid values are rejected and the question is asked again.

## Expected output
The program prints the training progress, the best chromosome, the decoded rule, and accuracy, precision, recall, F1-score and the confusion matrix counts for the training and test sets. It also saves a plot of the fitness curve and the test confusion matrix. With the default inputs the test accuracy is 0.860 and the F1-score is 0.779. The generated data are synthetic, so the figures only demonstrate the algorithm.

## Screenshots
- ![Program run with sample inputs, the evolved rule and the metrics (real captured terminal session)](screenshots/terminal-output.png)
  `screenshots/terminal-output.png`: Program run with sample inputs, the evolved rule and the metrics (real captured terminal session)
- ![Fitness curve and test confusion matrix saved by this run](screenshots/water-quality-gea.png)
  `screenshots/water-quality-gea.png`: Fitness curve and test confusion matrix saved by this run
- ![Plot produced by the notebook](screenshots/notebook-plot.png)
  `screenshots/notebook-plot.png`: Plot produced by the notebook

The image `terminal-output.png` is a picture of the real terminal session captured while running `program.py` with the sample inputs shown in it; the raw text of that session is saved in `screenshots/terminal-output.txt`.
