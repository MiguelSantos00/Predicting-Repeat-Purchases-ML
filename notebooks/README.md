# Notebooks - CRISP-DM

Run the seven notebooks in order from this folder, top to bottom in fresh kernels.

| Phase | Notebook | Main work |
|---|---|---|
| Business Understanding | `01_Business_Understanding.ipynb` | Task, objectives and assessment approach. |
| Data Understanding | `02_Data_Understanding.ipynb` | Quality, dates, missing values, relationships and leakage. |
| Data Preparation | `03_Data_Preparation.ipynb` | Cleaning, fills, encoding, scaling and new features, compared on the folds. |
| Modeling | `04_Modeling.ipynb` | Three reference rows, eight model families, the cutoff, feature selection, tuning and combining. |
| Evaluation | `05_Evaluation.ipynb` | The choice of the model, its errors and curves, the inputs its members rely on and the weight of each member. |
| Open-ended section | `06_Open_Ended.ipynb` | Where the signal is, sales seasons, ways to make folds, and leaks. |
| Deployment | `07_Deployment.ipynb` | Full refit, checks and the Kaggle file. |

`project_helpers.py` holds the code the notebooks share: the folds in date
order, the preparation pipeline (`FoldPreprocessor`), the cutoff search, the
paired comparison and the results log.

Notebook 03 saves the cleaned purchases in `data/clean/`. Every step that learns
from the data is fitted again inside each fold, so no validation purchase
influences its own prediction.

The main metric is binary F1. The chosen model, a stack of the thirteen tuned
models with a 0.42 cutoff, scores 0.739 on the ten validation half-years,
against 0.699 for saying that every customer comes back and 0.728 for the
organisers' rule (three or more purchases in the past year), which reproduces
the sample submission. The holdout was opened once, in notebook 05, after the
final choice (`OPEN_HOLDOUT`): the stack scores F1 0.789 there, against 0.753 for
saying that every customer comes back and 0.774 for the rule.

The longest searches in notebooks 04 and 06 are switched off and read their
saved tables from `results/` (`RUN_SEARCHES`, `RUN_FOLD_METHODS` and
`RUN_ENSEMBLE_SEARCH`).

The submission is written to `submissions/`, with all 986 IDs and no extra index.
Uploading to Kaggle and course delivery remain separate actions.
