# Week 4: Feature Selection for Network Intrusion Detection using Cuckoo Search

## Aim
To select a small set of useful features for a network intrusion detection classifier using Cuckoo Search.

## Short description
Each nest is a candidate set of features. Cuckoos lay new eggs by taking Levy-flight steps, the worst nests are abandoned, and the best feature subset is kept. A decision tree measures how good each subset is.

## Algorithm used
Cuckoo Search with Levy flights and a decision tree classifier

## Problem being solved
Network records have many features, but not all of them help to detect an intrusion. The aim is to find a small subset of features that still gives high validation accuracy. The cost of a subset is (1 - validation accuracy) + 0.05 x (selected features / total features).

## Technologies / libraries used
`numpy`, `scikit-learn`.

## Files in this folder
- `program.py` : the interactive Python program.
- `algorithm.txt` : the algorithm in numbered steps.
- `pseudocode.txt` : simple pseudocode.
- `screenshots/` : output screenshots (see below).
- `notebooks/` : the original Colab notebooks (`Cuckoo_Search.ipynb` and `NIDS_Feature_Selection_Cuckoo_Search.ipynb`).

## How to execute
From the repository root, install the libraries once (`pip install -r requirements.txt`), then run:

```bash
cd Week-4
python3 program.py
```

The program asks for its inputs. Dataset choice (generated data, or your own CSV file with the class label in the last column), then the number of nests, iterations, abandon probability pa, feature penalty and random seed (press Enter to keep the default).
Invalid values are rejected and the question is asked again.

## Expected output
The program prints the selected feature numbers, how many features were selected, the validation accuracy and the test accuracy. With the default inputs it selects 11 of 20 features with 83.50% validation accuracy and 78.50% test accuracy.

## Screenshots
- ![Program run with sample inputs and the selected features (real captured terminal session)](screenshots/terminal-output.png)
  `screenshots/terminal-output.png`: Program run with sample inputs and the selected features (real captured terminal session)
- ![Plot produced by `notebooks/NIDS_Feature_Selection_Cuckoo_Search.ipynb`](screenshots/notebook-plot.png)
  `screenshots/notebook-plot.png`: Plot produced by `notebooks/NIDS_Feature_Selection_Cuckoo_Search.ipynb`

The image `terminal-output.png` is a picture of the real terminal session captured while running `program.py` with the sample inputs shown in it; the raw text of that session is saved in `screenshots/terminal-output.txt`.
