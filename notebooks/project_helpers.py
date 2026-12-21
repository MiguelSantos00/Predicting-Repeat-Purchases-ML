"""Shared code for the Data Preparation, Modeling and Deployment notebooks.

Most of it is adapted from the course practicals:
- CleaningLog: the practicals' course helpers, without the JSON export.
- The row rules (invalid values, rebuilt averages, the eight features): chosen
  in Data Preparation, kept here so that Deployment applies the same steps to
  new purchases, as the practicals carry their cleaning forward (weeks 3 and 4).
- ProportionalImputer and outside_fences: week 3.
- heldout_f1 and paired_delta: week 4.
- FoldPreprocessor: week 13, adapted with missing-value flags, rare-category
  grouping, scikit-learn's TargetEncoder and no selection step.
- prepared_folds, fold_scores and record: weeks 6 and 13, with no test column,
  because the holdout is scored once, in Evaluation.
- inner_cutoff and search_cutoff: the cutoff search of week 5, run on the inner
  folds and on the validation blocks.
- DatedStack: the course stacking (FoldStacking, week 11), with blocks in date
  order instead of shuffled folds.
The main change is the folds. They follow the purchase dates and keep a 90-day
gap, instead of random stratified splits, because test purchases are later.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import SelectorMixin
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder,
                                   RobustScaler, StandardScaler, TargetEncoder)
from sklearn.utils.validation import check_is_fitted

RANDOM_STATE = 42
TARGET = "repeat_purchase_90d"

# Non-negative amounts with long right tails, the candidates for log1p.
MONEY = ["Total a Pagar", "Total Bruto", "Total Liquido", "Total Imp_",
         "Total Portes", "Total Desc_ Global", "Total Desc_ Linha", "Custo",
         "prior_total_spend", "prior_mean_purchase_value",
         "prior_min_purchase_value", "prior_max_purchase_value",
         "prior_std_purchase_value", "spend_30d", "spend_90d", "spend_180d",
         "spend_365d", "value_per_line"]

# The eight features proposed in Data Understanding. They are added to the
# cleaned files; Data Preparation tests whether the model uses them (New features).
FEATURES = ["gap_ratio", "gap_z", "spend_share_90d", "count_share_90d",
            "purchases_per_year", "margin", "discount_share", "value_per_line"]

# The recipe chosen in Data Preparation. Notebook 03 checks that it matches
# the comparisons it runs; Modeling and Deployment pass it to FoldPreprocessor.
RECIPE = {
    # Row rules, already applied to data/clean/ by notebook 03.
    "zero_cost": "keep",
    "invalid": "blank",
    # Columns the model sees.
    "numeric": ["Total a Pagar", "Total Bruto", "Total Liquido", "Total Imp_",
                "Total Portes", "Total Desc_ Global", "Total Desc_ Linha", "Custo",
                "N_ Detalhes", "invoice_count_current_purchase",
                "days_since_previous_purchase",
                "prior_purchase_count", "prior_total_spend",
                "prior_mean_purchase_value", "prior_std_purchase_value",
                "prior_min_purchase_value", "prior_max_purchase_value",
                "prior_mean_gap_days", "prior_std_gap_days", "purchase_count_30d",
                "spend_30d", "purchase_count_90d", "spend_90d",
                "purchase_count_180d", "spend_180d", "purchase_count_365d",
                "spend_365d"],
    "categorical": ["payment_type", "salesperson", "transport_method", "warehouse",
                    "purchase_month", "purchase_weekday"],
    # Learned steps, fitted inside each training fold.
    "fill": {"numeric": "median", "categorical": "own level"},
    "flags": False,
    "outliers": "keep",
    "log1p": MONEY,
    "encoding": "target",
    "drop": None,            # one-hot only
    "min_frequency": 20,     # one-hot and ordinal only
    "scaler": "min-max",
}


# -------------------------------------------------------------------------
# Row rules (chosen in Data Preparation, applied to data/clean/ there and to
# new purchases in Deployment). Each uses the values of its own row only.
# -------------------------------------------------------------------------

NEGATIVE = ["days_since_previous_purchase", "prior_mean_gap_days",
            "prior_mean_purchase_value", "spend_365d"]
INVALID = NEGATIVE + ["prior_max_purchase_value"]
# An exact repeated code, not a size limit: in train it appears 16 times in the
# historical average and 15 in annual spend, where the largest real values are
# 72,937 and 522,933 (Data Understanding, Invalid values).
PLACEHOLDER = 1_000_000_000
CENT = 0.01  # rounding tolerance: amounts are recorded in cents


def invalid_cells(frame):
    """True where a value breaks a rule found in Data Understanding."""
    bad = pd.DataFrame(False, index=frame.index, columns=INVALID)
    for col in NEGATIVE:
        bad[col] = frame[col] < 0
    for col in ["prior_mean_purchase_value", "spend_365d"]:
        bad[col] |= frame[col] == PLACEHOLDER
    bad["spend_365d"] |= ((frame["spend_365d"] < frame["spend_180d"] - CENT)
                          | (frame["spend_365d"] > frame["prior_total_spend"] + CENT))
    bad["prior_max_purchase_value"] = (frame["prior_max_purchase_value"]
                                       > frame["prior_total_spend"] + CENT)
    return bad


def treat_invalid(frame, how):
    """Blank, clip or flag the invalid cells. "drop" changes nothing here:
    those rows leave the training side in the fold loop."""
    frame = frame.copy()
    bad = invalid_cells(frame)
    if how == "blank":
        frame[INVALID] = frame[INVALID].mask(bad)
    elif how == "clip":
        # A 1e9 average has no valid value to clip to; it is rebuilt below.
        mean = frame["prior_mean_purchase_value"]
        frame["prior_mean_purchase_value"] = mean.mask(mean == PLACEHOLDER)
        frame[NEGATIVE] = frame[NEGATIVE].clip(lower=0)
        frame["prior_max_purchase_value"] = frame["prior_max_purchase_value"].clip(
            upper=frame["prior_total_spend"])
        frame["spend_365d"] = frame["spend_365d"].clip(
            lower=frame["spend_180d"], upper=frame["prior_total_spend"])
    elif how == "flag":
        frame = frame.join(bad.add_suffix("_invalid").astype(int))
    return frame


def rebuild_means(frame):
    """Replace missing or inconsistent averages with total spend / purchase count."""
    frame = frame.copy()
    mean = frame["prior_total_spend"] / frame["prior_purchase_count"].replace(0, np.nan)
    bad = (frame["prior_mean_purchase_value"] - mean).abs() > CENT
    frame.loc[bad, "prior_mean_purchase_value"] = np.nan
    frame["prior_mean_purchase_value"] = frame["prior_mean_purchase_value"].fillna(mean)
    return frame


def ratio(a, b):
    return a / b.replace(0, np.nan)


def add_features(df):
    """The eight features explored in Data Understanding."""
    df = df.copy()
    df["gap_ratio"] = ratio(df["days_since_previous_purchase"], df["prior_mean_gap_days"])
    df["gap_z"] = ratio(df["days_since_previous_purchase"] - df["prior_mean_gap_days"],
                        df["prior_std_gap_days"])
    df["spend_share_90d"] = ratio(df["spend_90d"], df["spend_365d"])
    df["count_share_90d"] = ratio(df["purchase_count_90d"], df["purchase_count_365d"])
    df["purchases_per_year"] = ratio(df["prior_purchase_count"],
                                     df["customer_tenure_days"] / 365.25)
    df["margin"] = ratio(df["Total Liquido"] - df["Custo"], df["Total Liquido"])
    df["discount_share"] = ratio(df["Total Desc_ Global"] + df["Total Desc_ Linha"],
                                 df["Total Bruto"])
    df["value_per_line"] = ratio(df["Total Liquido"], df["N_ Detalhes"])
    return df


def clean_rows(frame, recipe):
    """All row rules, in order."""
    if recipe["zero_cost"] == "blank":
        frame = frame.assign(Custo=frame["Custo"].mask(frame["Custo"] == 0))
    frame = treat_invalid(frame, recipe["invalid"])
    return add_features(rebuild_means(frame))


# -------------------------------------------------------------------------
# Cleaning log (adapted from the course helpers; kept in the notebook only)
# -------------------------------------------------------------------------

@dataclass
class CleaningStep:
    """One recorded cleaning decision: what, to which column, why, how much."""

    column: str
    action: str
    reason: str
    changed: str


class CleaningLog:
    """A written record of the cleaning decisions, in order.

    The log does not clean anything. The notebook cleans, then records what
    it did and why, so the decision is visible next to the result.
    """

    def __init__(self, dataset):
        self.dataset = dataset
        self.steps = []

    def record(self, column, action, reason, changed):
        """Append one decision. Every step needs a stated reason."""
        if not reason.strip():
            raise ValueError("every cleaning step needs a stated reason")
        self.steps.append(CleaningStep(column, action, reason, str(changed)))

    def table(self):
        """The log as a table, one row per step."""
        return pd.DataFrame([vars(step) for step in self.steps])


# -------------------------------------------------------------------------
# Time-ordered folds
# -------------------------------------------------------------------------

def temporal_folds(dates, first, last, months=6, gap=90):
    """Expanding time-ordered folds, as (training positions, validation positions).

    Validation blocks are `months` long, from `first` up to `last`. Each fold
    trains on every row dated at least `gap` days before its block starts, so
    every training outcome (a purchase within 90 days) is known by then.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    starts = pd.date_range(first, last, freq=f"{months}MS")
    folds = []
    for start, end in zip(starts[:-1], starts[1:]):
        train = np.flatnonzero(dates < start - pd.Timedelta(days=gap))
        valid = np.flatnonzero((dates >= start) & (dates < end))
        folds.append((train, valid))
    return folds


def inner_folds(dates, n=3, months=6, gap=90):
    """The last `n` blocks of `months` inside one training part, as positions.

    Built like temporal_folds, but counted back from the part's last date, so
    a search inside an outer fold never sees that fold's validation block.
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    end = dates.max().normalize() + pd.Timedelta(days=1)
    edges = [end - pd.DateOffset(months=months * k) for k in range(n, -1, -1)]
    folds = []
    for start, stop in zip(edges[:-1], edges[1:]):
        train = np.flatnonzero(dates < start - pd.Timedelta(days=gap))
        valid = np.flatnonzero((dates >= start) & (dates < stop))
        folds.append((train, valid))
    return folds


def floor_f1(y):
    """F1 of predicting a repeat purchase for every row: the score to beat."""
    return f1_score(y, np.ones(len(y), dtype=int))


# -------------------------------------------------------------------------
# Fills, encoders and outliers
# -------------------------------------------------------------------------

class ProportionalImputer:
    """Fill each missing label with one drawn from its column's training labels,
    in their training shares (week 3)."""

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, frame, y=None):
        frame = pd.DataFrame(frame)
        self.shares = {c: frame[c].value_counts(normalize=True) for c in frame}
        return self

    def transform(self, frame):
        draws = np.random.default_rng(self.random_state)
        frame = pd.DataFrame(frame).copy()
        for column, shares in self.shares.items():
            gaps = frame[column].isna()
            if gaps.any():
                frame.loc[gaps, column] = draws.choice(
                    shares.index, size=gaps.sum(), p=shares.to_numpy())
        return frame


class CountEncoder(TransformerMixin, BaseEstimator):
    """Replace each label with its share of the training rows; unseen labels get 0.

    A short stand-in for category_encoders' CountEncoder, which the practicals
    use but the project's package rules do not list.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.shares_ = [X[c].value_counts(normalize=True) for c in X]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X.iloc[:, i].map(shares).fillna(0).to_numpy(float)
                                for i, shares in enumerate(self.shares_)])


def outside_fences(frame, columns, rule="iqr", k=1.5):
    """True for rows with a named column beyond its fences (week 3).

    `rule="iqr"` draws the fences k IQRs beyond the quartiles, `rule="zscore"`
    k standard deviations from the mean. A missing value counts as inside.
    """
    values = frame[columns]
    if rule == "iqr":
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    else:
        mean, sd = values.mean(), values.std(ddof=0)
        low, high = mean - k * sd, mean + k * sd
    within = values.ge(low) & values.le(high)
    return ~(within | values.isna()).all(axis=1)


ENCODERS = {
    "one-hot": OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    "count": CountEncoder(),
    # The splitter of its internal cross-fitting, seeded so runs repeat.
    "target": TargetEncoder(cv=StratifiedKFold(5, shuffle=True,
                                               random_state=RANDOM_STATE)),
}
SCALERS = {"none": None, "standard": StandardScaler,
           "min-max": MinMaxScaler, "robust": RobustScaler}

# The training quantiles each outlier treatment clips to; None clips nothing.
# The "drop" treatments remove training rows, so they run in the fold loop.
OUTLIER_QUANTILES = {"keep": None, "winsorize 1/99": (0.01, 0.99)}


def as_labels(frame):
    """Text columns as plain objects with np.nan gaps, which every imputer reads."""
    block = frame.astype(object)
    return block.where(frame.notna(), np.nan)


# -------------------------------------------------------------------------
# The recipe, fitted inside each training fold (adapted from week 13)
# -------------------------------------------------------------------------

class FoldPreprocessor(TransformerMixin, BaseEstimator):
    """Fit a recipe's preprocessing on training rows and apply it to any rows.

    The recipe names the numeric and categorical columns, the fills, whether
    to add missing-value flags, the outlier treatment, the log1p columns, the
    encoding (with its rare-category threshold and one-hot's dropped level)
    and the scaler. Missing-value flags stay 0/1 and are not scaled.
    """

    def __init__(self, recipe):
        self.recipe = recipe

    def _categorical_block(self, frame, fit=False):
        """Fill the label columns."""
        block = as_labels(frame[self.categorical_])
        if fit:
            self.categorical_imputer_.fit(block)
        return pd.DataFrame(self.categorical_imputer_.transform(block),
                            columns=self.categorical_, index=frame.index)

    def _numeric_block(self, frame, fit=False):
        """Clip, flag, fill and log1p the numeric columns."""
        if not self.numeric_:
            # A recipe of label columns only: nothing to fill or scale.
            return np.empty((len(frame), 0)), np.empty((len(frame), 0))
        block = frame[self.numeric_].astype(float)
        if fit:
            limits = OUTLIER_QUANTILES.get(self.recipe["outliers"])
            # Quantiles come from the observed values, before filling.
            self.outlier_bounds_ = (None if limits is None
                                    else (block.quantile(limits[0]),
                                          block.quantile(limits[1])))
            if self.indicator_ is not None:
                self.indicator_.fit(block)
        if self.outlier_bounds_ is not None:
            block = block.clip(*self.outlier_bounds_, axis=1)
        flags = (self.indicator_.transform(block).astype(float)
                 if self.indicator_ is not None else np.empty((len(block), 0)))
        if self.standardiser_ is None:
            if fit:
                self.numeric_imputer_.fit(block)
            filled = self.numeric_imputer_.transform(block)
        else:
            # KNN and iterative fills work on standardised columns, then
            # return to the columns' own units.
            if fit:
                self.numeric_imputer_.fit(self.standardiser_.fit(block).transform(block))
            filled = self.standardiser_.inverse_transform(
                self.numeric_imputer_.transform(self.standardiser_.transform(block)))
        filled = np.asarray(filled, dtype=float)
        # log1p is undefined below -1, so negatives go to 0 first.
        where = [self.numeric_.index(c) for c in self.recipe["log1p"] if c in self.numeric_]
        filled[:, where] = np.log1p(np.clip(filled[:, where], 0, None))
        return filled, flags

    def fit(self, X, y=None):
        """Learn every step of the recipe from these rows."""
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        """Learn every step from these rows and return them transformed.

        Target encoding uses scikit-learn's cross-fitting here, so a training
        row's code never comes from its own outcome.
        """
        self.categorical_ = list(self.recipe["categorical"])
        self.numeric_ = list(self.recipe["numeric"])
        missing = set(self.categorical_ + self.numeric_).difference(X.columns)
        if missing:
            raise ValueError(f"recipe columns missing from frame: {sorted(missing)}")

        fill = self.recipe["fill"]
        imputers = {
            "median": SimpleImputer(strategy="median", keep_empty_features=True),
            "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
            "zero": SimpleImputer(strategy="constant", fill_value=0,
                                  keep_empty_features=True),
            "KNN": KNNImputer(n_neighbors=5, keep_empty_features=True),
            "iterative": IterativeImputer(max_iter=10, random_state=RANDOM_STATE,
                                          keep_empty_features=True),
            "mode": SimpleImputer(strategy="most_frequent"),
            "own level": SimpleImputer(strategy="constant", fill_value="Missing"),
            "proportional": ProportionalImputer(RANDOM_STATE),
        }
        self.numeric_imputer_ = imputers[fill["numeric"]]
        self.categorical_imputer_ = imputers[fill["categorical"]]
        self.standardiser_ = (StandardScaler() if fill["numeric"] in ("KNN", "iterative")
                              else None)
        self.indicator_ = (MissingIndicator(features="missing-only", error_on_new=False)
                           if self.recipe["flags"] else None)

        encoding = self.recipe["encoding"]
        self.encoder_ = clone(ENCODERS[encoding]) if self.categorical_ else None
        if encoding in ("one-hot", "ordinal") and self.encoder_ is not None:
            # Levels seen fewer times than this in training share one code.
            self.encoder_.set_params(min_frequency=self.recipe["min_frequency"])
        if encoding == "one-hot" and self.encoder_ is not None:
            self.encoder_.set_params(drop=self.recipe["drop"])
        labels = np.empty((len(X), 0))
        if self.encoder_ is not None:
            block = self._categorical_block(X, fit=True)
            if encoding == "target":
                labels = self.encoder_.fit_transform(block, y)
            else:
                labels = self.encoder_.fit(block, y).transform(block)
            labels = np.asarray(labels, dtype=float)

        numbers, flags = self._numeric_block(X, fit=True)
        make = SCALERS[self.recipe["scaler"]]
        self.scaler_ = make().fit(numbers) if make is not None and self.numeric_ else None
        if self.scaler_ is not None:
            numbers = self.scaler_.transform(numbers)
        # An encoding other than one-hot is a number, so it is scaled too.
        self.label_scaler_ = None
        if make is not None and self.encoder_ is not None and encoding != "one-hot":
            self.label_scaler_ = make().fit(labels)
            labels = self.label_scaler_.transform(labels)
            # Optional: codes of new purchases are clipped to the range seen in
            # training, as the practicals clip to training limits (week 3).
            if self.recipe.get("clip_codes") and hasattr(self.label_scaler_, "clip"):
                self.label_scaler_.clip = True

        names = (list(self.encoder_.get_feature_names_out(self.categorical_))
                 if encoding == "one-hot" and self.encoder_ is not None
                 else list(self.categorical_))
        flagged = ([f"{self.numeric_[i]}_missing" for i in self.indicator_.features_]
                   if self.indicator_ is not None else [])
        self.names_ = np.asarray(names + self.numeric_ + flagged, dtype=object)
        return np.hstack([labels, numbers, flags])

    def transform(self, X):
        """Transform rows with the fitted recipe."""
        check_is_fitted(self, "names_")
        labels = np.empty((len(X), 0))
        if self.encoder_ is not None:
            labels = np.asarray(self.encoder_.transform(self._categorical_block(X)),
                                dtype=float)
            if self.label_scaler_ is not None:
                labels = self.label_scaler_.transform(labels)
        numbers, flags = self._numeric_block(X)
        if self.scaler_ is not None:
            numbers = self.scaler_.transform(numbers)
        return np.hstack([labels, numbers, flags])

    def get_feature_names_out(self, input_features=None):
        """The names of the columns `transform` returns, in order."""
        check_is_fitted(self, "names_")
        return self.names_


# -------------------------------------------------------------------------
# Scoring and comparing (adapted from week 4)
# -------------------------------------------------------------------------

def heldout_f1(frame, y, folds, recipe, rows=None):
    """F1 and AUC on each fold's validation rows, one row per fold.

    `rows(train, valid, recipe)` applies the row-level treatment under test;
    it may drop training rows, never validation rows. FoldPreprocessor then
    fits every learned step on the training rows only. The model is a plain
    logistic regression: a measuring instrument, not a result. F1 uses the
    cutoff of 0.5; AUC (week 5) needs no cutoff.
    """
    out = []
    for train_at, valid_at in folds:
        train, valid = frame.iloc[train_at], frame.iloc[valid_at]
        if rows is not None:
            train, valid = rows(train, valid, recipe)
        y_train = y.loc[train.index]
        prep = FoldPreprocessor(recipe)
        A_train = prep.fit_transform(train, y_train)
        A_valid = prep.transform(valid)
        model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        model.fit(A_train, y_train)
        y_valid = y.loc[valid.index]
        out.append({"n": A_train.shape[1],
                    "F1": f1_score(y_valid, model.predict(A_valid)),
                    "AUC": roc_auc_score(y_valid, model.predict_proba(A_valid)[:, 1])})
    return pd.DataFrame(out)


def paired_delta(scores, reference):
    """Mean fold-by-fold difference from `reference`, its SEM, wins and verdict."""
    delta = np.asarray(scores) - np.asarray(reference)
    sem = delta.std(ddof=1) / np.sqrt(len(delta))
    # Two standard errors separate a difference from noise; a delta that is
    # zero on every fold is no difference at all.
    verdict = ("identical on every fold" if not delta.any()
               else "inside the noise" if abs(delta.mean()) <= 2 * sem
               else "better" if delta.mean() > 0 else "worse")
    return {"dF1": delta.mean(), "SEM": sem,
            "wins": f"{int((delta > 0).sum())}/{len(delta)}", "verdict": verdict}


def compare(runs, reference):
    """One row per option: mean F1 and the paired difference from `reference`.

    When every run counts the model's inputs (`n`), their mean over the folds
    comes first. When every run also has AUC, its mean, paired difference and
    verdict follow, as a check that does not depend on the cutoff.
    """
    with_auc = all("AUC" in run for run in runs.values())
    with_inputs = all("n" in run for run in runs.values())
    board = {}
    for name, run in runs.items():
        board[name] = {"inputs": run["n"].mean()} if with_inputs else {}
        board[name].update({"F1": run["F1"].mean(),
                            **paired_delta(run["F1"], runs[reference]["F1"])})
        if with_auc:
            auc = paired_delta(run["AUC"], runs[reference]["AUC"])
            board[name].update({"AUC": run["AUC"].mean(), "dAUC": auc["dF1"],
                                "AUC verdict": auc["verdict"]})
    board = pd.DataFrame(board).T
    board.loc[reference, ["dF1", "SEM", "wins", "verdict"]] = ["", "", "", "current choice"]
    if with_auc:
        board.loc[reference, ["dAUC", "AUC verdict"]] = ["", ""]
    return board


def pick(board, reference):
    """The best option that beats `reference` beyond the noise in F1, else `reference`.

    When several do, those that also rank better beyond the noise in AUC come
    first, because AUC needs no cutoff; the highest F1 among them wins.
    """
    better = board[board["verdict"] == "better"]
    if "AUC verdict" in board and (better["AUC verdict"] == "better").any():
        better = better[better["AUC verdict"] == "better"]
    return better["F1"].astype(float).idxmax() if len(better) else reference


def pick_columns(board, reference):
    """For a choice of columns: an option better beyond the noise wins as in `pick`;
    otherwise the option with the fewest inputs that is worse beyond the noise in
    neither F1 nor AUC. With equal scores the simpler model is preferred (week 2).
    """
    better = pick(board, reference)
    if better != reference:
        return better
    level = board[(board["verdict"] != "worse") & (board["AUC verdict"] != "worse")]
    fewest = level["inputs"].astype(float).min()
    if board.loc[reference, "inputs"] == fewest:
        return reference
    return level.loc[level["inputs"] == fewest, "F1"].astype(float).idxmax()


# -------------------------------------------------------------------------
# Feature selection rules (adapted from week 4)
# -------------------------------------------------------------------------

class CorrelationFilter(SelectorMixin, BaseEstimator):
    """Keep up to `k` inputs by relevance, skipping near-copies of kept ones.

    Relevance is the absolute correlation with the 0/1 outcome. An input is
    skipped when it correlates above `redundancy` with one already kept. None
    removes either limit.
    """

    def __init__(self, k=None, redundancy=None):
        self.k = k
        self.redundancy = redundancy

    def fit(self, X, y):
        """Choose the inputs on these rows."""
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        # A constant input has no correlation; it counts as 0.
        with np.errstate(invalid="ignore", divide="ignore"):
            between = np.nan_to_num(np.abs(np.corrcoef(np.column_stack([X, y]), rowvar=False)))
        relevance, between = between[-1, :-1], between[:-1, :-1]
        keep = []
        for candidate in np.argsort(relevance, kind="stable")[::-1]:
            if len(keep) == self.k:
                break
            if self.redundancy is not None and any(
                    between[candidate, chosen] > self.redundancy for chosen in keep):
                continue
            keep.append(int(candidate))
        self.support_ = np.isin(np.arange(X.shape[1]), keep)
        return self

    def _get_support_mask(self):
        return self.support_


class Sequence(SelectorMixin, BaseEstimator):
    """Apply (name, rule) stages in turn, each to the inputs the previous one kept."""

    def __init__(self, stages):
        self.stages = stages

    def fit(self, X, y):
        """Fit each stage on the inputs still kept."""
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        support = np.ones(X.shape[1], dtype=bool)
        for _, stage in self.stages:
            support[np.flatnonzero(support)] = clone(stage).fit(X[:, support], y).get_support()
        self.support_ = support
        return self

    def _get_support_mask(self):
        return self.support_


class Vote(SelectorMixin, BaseEstimator):
    """Keep the inputs that at least `minimum` of the (name, rule) members select."""

    def __init__(self, members, minimum=2):
        self.members = members
        self.minimum = minimum

    def fit(self, X, y):
        """Fit every member on the same rows and count the votes."""
        self.n_features_in_ = X.shape[1]
        self.votes_ = np.array([clone(member).fit(X, y).get_support()
                                for _, member in self.members])
        self.support_ = self.votes_.sum(axis=0) >= self.minimum
        return self

    def _get_support_mask(self):
        return self.support_


# -------------------------------------------------------------------------
# Scoring models on the folds (adapted from weeks 6 and 13)
# -------------------------------------------------------------------------

def prepared_folds(preprocessor, folds, X, y):
    """One dict per fold: 'X_fit', 'y_fit', 'X_score' and 'y_score'.

    A copy of `preprocessor` is fitted on each fold's training rows alone. The
    training side comes from fit_transform, as in a Pipeline, so its target
    encoding is cross-fitted.
    """
    out = []
    for fit_at, score_at in folds:
        fitted = clone(preprocessor)
        out.append({"X_fit": fitted.fit_transform(X.iloc[fit_at], y.iloc[fit_at]),
                    "y_fit": y.iloc[fit_at],
                    "X_score": fitted.transform(X.iloc[score_at]),
                    "y_score": y.iloc[score_at]})
    return out


def model_pipeline(model, select=None, recipe=None):
    """The recipe, an optional selection step and the model, as one Pipeline."""
    return Pipeline([("prepare", FoldPreprocessor(RECIPE if recipe is None else recipe)),
                     ("select", "passthrough" if select is None else select),
                     ("model", model)])


# Every cutoff a search may choose, from 0.01 to 0.99.
CUTOFFS = np.round(np.arange(0.01, 1.00, 0.01), 2)


def inner_cutoff(model, X, y, recipe=None):
    """The cutoff with the best F1 on the inner folds of these training rows.

    `model` takes prepared rows (a selection step and a model). The recipe and
    the model are fitted on each inner training part, and the inner validation
    probabilities are pooled before the cutoffs are compared.
    """
    inner = prepared_folds(FoldPreprocessor(RECIPE if recipe is None else recipe),
                           inner_folds(X["purchase_date"]), X, y)
    y_all, prob_all = [], []
    for fold in inner:
        fitted = clone(model).fit(fold["X_fit"], fold["y_fit"])
        y_all.append(fold["y_score"])
        prob_all.append(fitted.predict_proba(fold["X_score"])[:, 1])
    y_all, prob_all = np.concatenate(y_all), np.concatenate(prob_all)
    f1 = [f1_score(y_all, (prob_all > c).astype(int)) for c in CUTOFFS]
    return CUTOFFS[int(np.argmax(f1))]


def predict_one_fold(model, fold):
    """Fit a copy of `model` on one prepared fold and predict both sides."""
    fitted = clone(model).fit(fold["X_fit"], fold["y_fit"])
    select = (fitted.named_steps.get("select") if isinstance(fitted, Pipeline)
              else None)
    inputs = (int(select.get_support().sum())
              if select not in (None, "passthrough") else fold["X_fit"].shape[1])
    return {"inputs": inputs,
            "train_prob": fitted.predict_proba(fold["X_fit"])[:, 1],
            "prob": fitted.predict_proba(fold["X_score"])[:, 1]}


def fold_predictions(model, prepared):
    """The model's probabilities on every fold. Four folds run at a time."""
    return Parallel(n_jobs=4)(delayed(predict_one_fold)(model, fold) for fold in prepared)


def scores_at(predictions, prepared, cutoff=0.5):
    """Score the output of fold_predictions at a cutoff, without refitting.

    A purchase counts as a predicted repeat when its probability is above the
    cutoff: one number for every fold, or a list with one per fold. One row per
    fold: the inputs the model saw, the cutoff, the training F1 and the
    validation F1, AUC, precision, recall and balanced accuracy.
    """
    cutoffs = cutoff if np.ndim(cutoff) else [cutoff] * len(prepared)
    rows = []
    for fold, made, cut in zip(prepared, predictions, cutoffs):
        y_true, prob = fold["y_score"], made["prob"]
        pred = (prob > cut).astype(int)
        rows.append({"inputs": made["inputs"], "cutoff": cut,
                     "train F1": f1_score(fold["y_fit"], (made["train_prob"] > cut).astype(int)),
                     "F1": f1_score(y_true, pred),
                     "AUC": roc_auc_score(y_true, prob),
                     "precision": precision_score(y_true, pred, zero_division=0),
                     "recall": recall_score(y_true, pred),
                     "balanced accuracy": balanced_accuracy_score(y_true, pred)})
    return pd.DataFrame(rows)


def fold_scores(model, prepared, cutoff=0.5):
    """Fit a copy of `model` on each prepared fold and score it at a cutoff."""
    return scores_at(fold_predictions(model, prepared), prepared, cutoff)


# The cutoff search goes from coarse to fine: every 0.1, then every 0.01
# within 0.1 of the best one.
COARSE_CUTOFFS = np.round(np.arange(0.1, 1.0, 0.1), 1)


def fine_cutoffs(center):
    """Cutoffs every 0.01 within 0.1 of `center`."""
    around = np.round(np.arange(center - 0.1, center + 0.101, 0.01), 2)
    return around[(around > 0) & (around < 1)]


def mean_f1(y_blocks, prob_blocks, cutoffs):
    """The F1 at each cutoff, averaged over the validation blocks."""
    by_block = []
    for y, prob in zip(y_blocks, prob_blocks):
        # One column per cutoff; F1 = 2 hits / (predicted repeats + actual repeats).
        predicted = np.asarray(prob)[:, None] > np.asarray(cutoffs)
        hits = predicted[np.asarray(y) == 1].sum(axis=0)
        by_block.append(2 * hits / (predicted.sum(axis=0) + np.sum(y)))
    return np.mean(by_block, axis=0)


def search_cutoff(y_blocks, prob_blocks):
    """The cutoff with the highest mean F1 over the blocks, from coarse to fine."""
    coarse = COARSE_CUTOFFS[mean_f1(y_blocks, prob_blocks, COARSE_CUTOFFS).argmax()]
    fine = fine_cutoffs(coarse)
    return float(fine[mean_f1(y_blocks, prob_blocks, fine).argmax()])


def known_rows(prepared, k):
    """For each block before block `k`, which of its purchases fold `k` trains on.

    A fold leaves out the 90 days before its block, whose outcomes are not
    known yet, so a choice made on these rows uses nothing the fold could not.
    """
    trained_on = prepared[k]["y_fit"].index
    return [fold["y_score"].index.isin(trained_on) for fold in prepared[:k]]


def earlier_cutoffs(prepared, predictions):
    """One cutoff per block, searched on the earlier blocks' known purchases.

    The first block has none before it and keeps 0.5.
    """
    cutoffs = [0.5]
    for k in range(1, len(prepared)):
        rows = known_rows(prepared, k)
        cutoffs.append(search_cutoff(
            [fold["y_score"].to_numpy()[known] for fold, known in zip(prepared, rows)],
            [made["prob"][known] for made, known in zip(predictions, rows)]))
    return cutoffs


def record(log, name, scores, floor, estimate):
    """Add one model's row to the results log and return the log as a table.

    `scores` and `floor` come from fold_scores. The gain is the paired
    difference in validation F1 from the floor. `estimate` says how the
    settings were chosen. Running a cell again replaces its row.
    """
    gain = paired_delta(scores["F1"], floor["F1"])
    row = {"model": name, "estimate": estimate, "inputs": scores["inputs"].mean(),
           "train F1": scores["train F1"].mean(), "validation F1": scores["F1"].mean(),
           "gain": gain["dF1"], "SEM": gain["SEM"], "wins": gain["wins"],
           "verdict": gain["verdict"],
           **{metric: scores[metric].mean()
              for metric in ["AUC", "precision", "recall", "balanced accuracy"]}}
    log[:] = [old for old in log if old["model"] != name]
    log.append(row)
    return pd.DataFrame(log).set_index("model").round(4)


# -------------------------------------------------------------------------
# What a search or a stack ranks candidates by (weeks 5 and 13)
# -------------------------------------------------------------------------

def neg_log_loss(y_true, prob):
    """Log loss with its sign changed, so that higher is better, as for the others."""
    return -log_loss(y_true, prob, labels=[0, 1])


def balanced_accuracy_at_half(y_true, prob):
    """Balanced accuracy with the cutoff at 0.5."""
    return balanced_accuracy_score(y_true, np.asarray(prob) > 0.5)


def f1_at_half(y_true, prob):
    """F1 with the cutoff at 0.5."""
    return f1_score(y_true, np.asarray(prob) > 0.5)


def f1_at_best_cutoff(y_true, prob):
    """F1 at the cutoff, from 0.01 to 0.99, that gives these purchases the highest F1."""
    return mean_f1([np.asarray(y_true)], [np.asarray(prob)], CUTOFFS).max()


CHOOSERS = {"AUC": roc_auc_score, "average precision": average_precision_score,
            "log loss": neg_log_loss, "balanced accuracy at 0.5": balanced_accuracy_at_half,
            "F1 at 0.5": f1_at_half, "F1 at its best cutoff": f1_at_best_cutoff}


# -------------------------------------------------------------------------
# A stack in date order (the course's FoldStacking, week 11)
# -------------------------------------------------------------------------

# The values of C that the second model of a stack chooses from.
STACK_CS = (0.01, 0.1, 1.0)


def second_model(tables, outcomes, C, final_estimator=None):
    """The stack's second model on the members' probabilities.

    A logistic regression with this C, or, when `final_estimator` is given, a copy
    of it (C is then not used), as the practicals' `final_estimator` (week 11).
    """
    model = (LogisticRegression(C=C, max_iter=5000) if final_estimator is None
             else clone(final_estimator))
    return model.fit(np.vstack(tables), np.concatenate(outcomes))


def stack_in_date_order(tables, outcomes, dates, starts, gap=90, Cs=STACK_CS, scoring="AUC",
                        final_estimator=None):
    """The second model of a stack, learned in date order from its members' predictions.

    `tables[j]` holds the members' probabilities (one column each) for the
    purchases of block j the stack may learn from, `outcomes[j]` their outcomes,
    `dates[j]` their dates and `starts[j]` the block's first day. Each block is
    predicted by a second model fitted on the purchases of the earlier blocks
    known when it starts (dated at least `gap` days before); the first block, with
    none before it, by the members' mean. C is chosen the same way: the value with
    the best mean score (`scoring`, one of CHOOSERS) over the earlier blocks, ties
    going to the smaller C; with nothing to score yet, C keeps its default of 1.
    With `final_estimator`, the second model is a copy of it and no C is chosen.

    Returns the second model fitted on every block (None when there is no block),
    its C (None with `final_estimator`), and each block's prediction as it would
    have been made at the time.
    """
    if final_estimator is not None:
        Cs = (None,)
    score = CHOOSERS[scoring]
    blocks = range(len(tables))
    default = 1.0 if 1.0 in Cs else Cs[0]
    if not len(tables):
        return None, None, []

    def known(i, j):
        """Which purchases of block i are known when block j starts."""
        return np.asarray(pd.DatetimeIndex(dates[i]) < starts[j] - pd.Timedelta(days=gap))

    # Every block predicted, for each C, by a second model fitted on the blocks before it.
    ahead = {C: [np.mean(tables[0], axis=1)] for C in Cs}
    for C in Cs:
        for j in blocks[1:]:
            second = second_model([tables[i][known(i, j)] for i in range(j)],
                                  [outcomes[i][known(i, j)] for i in range(j)], C,
                                  final_estimator)
            ahead[C].append(second.predict_proba(tables[j])[:, 1])

    def choose(scored, rows):
        """The C with the best mean score over these blocks, on these purchases."""
        means = {}
        for C in Cs:
            values = [score(outcomes[i][rows(i)], ahead[C][i][rows(i)]) for i in scored
                      if len(np.unique(outcomes[i][rows(i)])) == 2]
            if values:
                means[C] = np.mean(values)
        return max(Cs, key=means.get) if means else default

    made = [ahead[Cs[0]][0]]
    for j in blocks[1:]:
        made.append(ahead[choose(range(1, j), lambda i, j=j: known(i, j))][j])
    C = choose(blocks[1:], lambda i: np.ones(len(outcomes[i]), dtype=bool))
    return second_model(tables, outcomes, C, final_estimator), C, made


def stack_on_folds(made, prepared, dates, starts, gap=90, Cs=STACK_CS, scoring="AUC",
                   final_estimator=None):
    """A stack's predictions on every fold, from its members' predictions.

    `made(k, j)` returns the predictions (from predict_one_fold) of the members
    fold k uses, fitted on fold j's training part, for every j up to k. Fold k's
    block is predicted by the second model learned on the earlier blocks'
    purchases that fold k trains on, which is what DatedStack learns from fold
    k's training part, and its cutoff is searched on those blocks' predictions
    as made at the time (the first block keeps 0.5). `dates` holds every
    purchase's date and `starts` each block's first day. `final_estimator`, when
    given, replaces the logistic regression as the second model.

    Returns the predictions (as fold_predictions does), the cutoffs and each fold's C.
    """
    predictions, cutoffs, chosen = [], [], []
    for k in range(len(prepared)):
        rows = known_rows(prepared, k)
        tables = [np.column_stack([one["prob"] for one in made(k, j)])[known]
                  for j, known in enumerate(rows)]
        outcomes = [prepared[j]["y_score"].to_numpy()[known] for j, known in enumerate(rows)]
        when = [dates.loc[prepared[j]["y_score"].index[known]] for j, known in enumerate(rows)]
        second, C, at_the_time = stack_in_date_order(tables, outcomes, when, starts[:k], gap,
                                                     Cs, scoring, final_estimator)
        own = made(k, k)
        sides = {}
        for side in ["train_prob", "prob"]:
            table = np.column_stack([one[side] for one in own])
            sides[side] = (table.mean(axis=1) if second is None
                           else second.predict_proba(table)[:, 1])
        predictions.append({"inputs": max(one["inputs"] for one in own), **sides})
        cutoffs.append(0.5 if k == 0 else search_cutoff(outcomes, at_the_time))
        chosen.append(C)
    return predictions, cutoffs, chosen


def member_probability(member, X_fit, y_fit, X_score):
    """Fit a copy of one member and give its probabilities for other purchases."""
    return clone(member).fit(X_fit, y_fit).predict_proba(X_score)[:, 1]


class DatedStack(ClassifierMixin, BaseEstimator):
    """The course's stacking (FoldStacking, week 11), with blocks in date order.

    FoldStacking learns its second model from predictions made on shuffled
    folds, so a member may predict purchases dated before the ones it learned
    from. Here each half-year from `start` is predicted by members fitted on the
    purchases dated at least `gap` days before it; the second model and its C
    are learned from those predictions (stack_in_date_order); then the members
    are refitted on every row. With no half-year to learn from, the stack is the
    members' mean, like an equal vote. `final_estimator`, when given, replaces the
    logistic regression as the second model, and no C is chosen.
    """

    def __init__(self, estimators, Cs=STACK_CS, scoring="AUC", start="2018-01-01", months=6,
                 gap=90, n_jobs=None, final_estimator=None):
        self.estimators = estimators
        self.Cs = Cs
        self.scoring = scoring
        self.start = start
        self.months = months
        self.gap = gap
        self.n_jobs = n_jobs
        self.final_estimator = final_estimator

    def fit(self, X, y):
        """Learn the second model in date order, then refit the members on every row."""
        y = pd.Series(np.asarray(y), index=X.index)
        dates = pd.to_datetime(X["purchase_date"])
        edges = pd.date_range(self.start, dates.max() + pd.DateOffset(months=self.months),
                              freq=f"{self.months}MS")
        blocks = []
        for first, stop in zip(edges[:-1], edges[1:]):
            at = np.flatnonzero((dates >= first) & (dates < stop))
            before = np.flatnonzero(dates < first - pd.Timedelta(days=self.gap))
            if len(at) and len(before):
                blocks.append((first, before, at))
        probs = Parallel(n_jobs=self.n_jobs)(
            delayed(member_probability)(member, X.iloc[before], y.iloc[before], X.iloc[at])
            for _, before, at in blocks for _, member in self.estimators)
        size = len(self.estimators)
        tables = [np.column_stack(probs[j * size:(j + 1) * size]) for j in range(len(blocks))]
        self.second_, self.C_, _ = stack_in_date_order(
            tables, [y.iloc[at].to_numpy() for _, _, at in blocks],
            [dates.iloc[at] for _, _, at in blocks], [first for first, _, _ in blocks],
            self.gap, self.Cs, self.scoring, self.final_estimator)
        self.estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(clone(member).fit)(X, y) for _, member in self.estimators)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        """The second model's probability, or the members' mean without one."""
        table = np.column_stack([member.predict_proba(X)[:, 1] for member in self.estimators_])
        prob = (table.mean(axis=1) if self.second_ is None
                else self.second_.predict_proba(table)[:, 1])
        return np.column_stack([1 - prob, prob])

    def predict(self, X):
        """Repeat purchase above a probability of 0.5."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
