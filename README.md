# Predicting Repeat Purchases

Binary classification of whether a wholesale customer makes another purchase
within 90 days of the current one. Group 06 project for Machine Learning
2026/27 (NOVA IMS), structured with CRISP-DM.

Each observation is a purchase occasion (`ID`); a customer (`customer_id`) can
appear many times. The target is `repeat_purchase_90d` (1 = another purchase
within 90 days). The evaluation metric is binary F1 for the positive class, as
used on Kaggle.

## Results

Chosen model: **a stack of the thirteen tuned models, with a 0.42 cutoff**. A
second logistic regression learns, from earlier half-years only, how much each
model's probability counts.

Mean scores over ten half-year validation blocks, 2018 to 2022. Each block is
predicted by a model trained only on earlier purchases, and tuned models are
scored on blocks that took no part in choosing their settings.

| Model | F1 | AUC |
|---|---:|---:|
| Floor: every customer comes back | 0.699 | 0.500 |
| Organisers' rule: three or more purchases in the past year | 0.728 | 0.664 |
| **Stack of the thirteen tuned models** | **0.739** | **0.790** |
| Neural network, tuned | 0.747 | 0.787 |
| Vote of the thirteen tuned models | 0.744 | 0.791 |
| Random forest, tuned | 0.737 | 0.792 |

The organisers' rule reproduces `sample_submission.csv` exactly; the stack beats
it by 0.011 in F1, more than two standard errors. No other candidate beats the
stack by more than two standard errors, and the stack does not beat the best of
them either: the differences between the best models are smaller than the
variation between blocks. The group chose the stack because it uses all thirteen
models and learns how much each one counts.

On the holdout, opened once after the choice, the stack scores F1 0.789 and AUC
0.813, against 0.753 for the floor and 0.774 for the organisers' rule. The
holdout has more repeat purchases (60.3%) than development (55.0%), which raises
every F1, but the stack's lead is close to the one on the blocks: about 0.04
over the floor in both, and 0.015 over the rule, against 0.011.

## Approach

**Data.** 6,534 training purchases, 986 test purchases and 1,143 customer
records (`data/raw/`). Ten exact duplicates and 55 undated records without
purchase information are removed, leaving 6,469 training purchases.

**Validation.** The test purchases come after the training period, so
validation follows the dates:

- Holdout: the latest 20% of dated purchases (1,298, from 17 June 2023), used
  once, at the end.
- Development: 5,024 purchases up to 18 March 2023. A 90-day gap (147 purchases)
  separates the two, so every training outcome is known before the holdout
  starts.
- Ten half-year blocks inside development, each trained on the purchases made at
  least 90 days before it.
- Settings are tuned on three more half-years inside each training part, and
  chosen by log loss.

Every option is compared block by block with the current choice. It counts as
better only when the mean difference is above two standard errors.

**Preparation.** Negative gaps and amounts, a repeated `1e9` placeholder and
values that contradict other fields are set to missing, and historical averages
are recalculated from total spend and purchase count. `random_noise`, the
invoice series and the customer's first year are removed before any model is
fitted. The seven location columns and tenure leave because the model is no
worse without them beyond the noise, and the eight new history features that
were tested are not used. The learned steps are fitted inside each training
part: median fill, a `Missing` level for labels, `log1p` on amounts, target
encoding and min-max scaling, for 33 inputs. Each choice was compared with its
alternatives on the ten blocks.

**Models.** Three reference rows (every customer comes back, the organisers'
rule, and a first model chosen before the search: a random forest on the inputs
an L1 logistic regression keeps, at a cutoff of 0.40) and thirteen models from eight families: logistic regression, Bayes
(naive Bayes and LDA), KNN, decision tree, averaged trees (bagging and random
forest), boosting (AdaBoost, gradient boosting and histogram gradient boosting),
a neural network and support vector machines (linear and RBF). Each is scored at
its default settings and tuned, with 709 candidate settings in all. The tuned
models are then combined by voting, stacking and blending. The stack's second
model is a logistic regression: each of the other twelve models was tried in
its place, and none was better beyond the noise.

**Feature selection.** Filter, wrapper and embedded rules, one after the other
and by a two-of-three vote. None beats using all 33 inputs beyond the noise in
F1; each tuning search can still choose the inputs the vote keeps.

**Cutoff.** Searched from 0.1 steps down to 0.01 for every model. Each block is
scored with the cutoff found on earlier purchases whose outcomes were known.

**Open-ended section.** Which inputs carry the signal, whether more features
help, seven ways to make folds, how the score holds over 16 months, and how much
a leak would raise it.

**Deployment.** The chosen stack is refitted on all 6,469 training purchases and
predicts 702 repeats among the 986 test purchases.

## Repository structure

```text
data/raw/                  Original competition files (unchanged)
notebooks/
  01_Business_Understanding.ipynb   Task, objectives and assessment
  02_Data_Understanding.ipynb       Data quality, dates, relationships, leakage
  03_Data_Preparation.ipynb         Cleaning, encoding, scaling and features
  04_Modeling.ipynb                 Models, cutoff, selection, tuning, combining
  05_Evaluation.ipynb               Model choice, errors, curves, inputs and weights
  06_Open_Ended.ipynb               Signal, sales seasons, folds and leaks
  07_Deployment.ipynb               Full refit and submission file
  project_helpers.py                Shared folds, preparation and comparisons
results/                   Fold scores, search tables and evaluation results
submissions/               Versioned Kaggle submissions
assigment instructions/    Project brief
```

`data/clean/` and the saved models (`results/*.joblib`) are generated by the
notebooks and not versioned.

## Submissions

| File | Description | Predicted repeats | Kaggle public F1 |
|---|---|---:|---:|
| `Final_Group06_v01.csv` | Logistic regression at its default settings, cutoff 0.5 | 60.0% | 0.768 |
| `Final_Group06_v02.csv` | The same model with the cutoff found on the ten blocks, 0.41 | 70.0% | 0.793 |
| `Final_Group06_v03.csv` | Vote of the thirteen tuned models, cutoff 0.37 | 75.8% | 0.793 |
| `Final_Group06_v04.csv` | Tuned RBF support vector machine, cutoff 0.46 | 66.0% | 0.774 |
| `Final_Group06_v05.csv` | Stack of the thirteen tuned models, 33 inputs, cutoff 0.42 | 71.2% | 0.79197 |

Each file contains one prediction for each of the 986 test IDs, in the
`sample_submission.csv` format (`ID`, `repeat_purchase_90d`). Notebook 07
produces version 05, the solution we select on Kaggle. Versions 01 to 04 were
made with an earlier recipe of 52 inputs, `random_noise` among them; version 05
is the first without it. Versions 03 and 04 were trials of two other candidates
and are not written by the notebooks.

## Reproducing the results

The notebooks were run with Python 3.13.5, pandas 3.0.3, NumPy 2.4.6 and
scikit-learn 1.9.0. scikit-learn 1.8 or later is required, because the L1
selector uses `l1_ratio=1`. `environment.yml` pins these and the other packages
the notebooks use: SciPy, Matplotlib, seaborn and joblib.

```bash
conda env create -f environment.yml
conda activate machine_learning
```

Run the notebooks in order (01 to 07) from the `notebooks/` directory, each in a
fresh kernel. Random seeds are fixed. On a computer with eight threads the seven
notebooks take about 39 minutes: notebook 04 about 16 and notebook 06 about 14.

The longest searches are switched off and read their saved tables from
`results/`. To repeat them, set these to `True`:

| Notebook | Switch | Time |
|---|---|---|
| 04 | `RUN_SEARCHES` | About two and a half hours |
| 06 | `RUN_FOLD_METHODS` | About 7 minutes |
| 06 | `RUN_ENSEMBLE_SEARCH` | About 10 minutes |

## Limitations

- First purchases are the weakest group: with no history, the model ranks them
  no better than chance (AUC 0.495).
- Many customers return just after day 90, and a few days decide their outcome.
- The best models are closer to each other than the validation can tell: the
  stack is not shown to be better than the best single model or than the equal
  vote.
- The holdout was already scored once, for an earlier model, so it is not a
  completely untouched period. It is one period, so its score has no standard
  error.
- Customers appear in many rows, so scores are per purchase, not per customer.

## Authors

Group 06: Miguel Santos, Miguel Serra, Miguel Nunes and Ricardo Lourenço.
