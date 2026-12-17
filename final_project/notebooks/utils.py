import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFE, SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "repeat_purchase_90d"
GAP = pd.Timedelta(days=90)
RANDOM_STATE = 42

# Not features: identifiers, the date and the target
NOT_FEATURES = ["ID", "customer_id", "purchase_date", TARGET]

# Almost the same information as "Total a Pagar" (Spearman above 0.99)
REDUNDANT = ["Total Bruto", "Total Liquido"]

# Numeric columns without a long right tail, so they do not need the log
NO_LOG = ["random_noise", "customer_since_year", "customer_tenure_days",
          "recent_count_share", "first_purchase"]


def load_data(name):
    """Read train or test and join the customer table."""
    df = pd.read_csv(f"../data/{name}.csv", parse_dates=["purchase_date"])
    clientes = pd.read_csv("../data/clientes.csv")

    # customer_type is empty; the others identify almost one customer each
    clientes = clientes.drop(columns=["customer_type", "company_name", "address", "street", "postal_code"])

    return df.merge(clientes, on="customer_id", how="left", validate="many_to_one")


def clean_data(df):
    """Fix impossible values using only the information in the same row."""
    df = df.copy()

    # The mean has to be total / count, so we can always recalculate it
    count = df["prior_purchase_count"].replace(0, np.nan)
    df["prior_mean_purchase_value"] = df["prior_total_spend"] / count

    # Negative number of days is impossible
    for col in ["days_since_previous_purchase", "prior_mean_gap_days"]:
        df.loc[df[col] < 0, col] = np.nan

    # One past purchase cannot be bigger than all past purchases together
    too_big = df["prior_max_purchase_value"] > df["prior_total_spend"] + 0.01
    df.loc[too_big, "prior_max_purchase_value"] = np.nan

    # Negative spend: the sign was flipped
    df["spend_365d"] = df["spend_365d"].abs()

    # Spend in 365 days must be between the spend in 180 days and the total
    too_small = df["spend_365d"] < df["spend_180d"] - 0.01
    too_big = df["spend_365d"] > df["prior_total_spend"] + 0.01
    df.loc[too_small | too_big, "spend_365d"] = np.nan

    return df


def add_features(df):
    """Create features that compare the customer with their own past."""
    df = df.copy()
    mean_gap = df["prior_mean_gap_days"].replace(0, np.nan)

    # Is the customer late compared to their usual rhythm?
    df["overdue_ratio"] = df["days_since_previous_purchase"] / mean_gap

    # Does the customer buy at regular intervals?
    df["gap_variation"] = df["prior_std_gap_days"] / mean_gap

    # How often does the customer buy? (+30 days so new customers do not explode)
    df["purchases_per_year"] = 365 * df["prior_purchase_count"] / (df["customer_tenure_days"] + 30)

    # Is the customer speeding up or slowing down?
    df["recent_count_share"] = (df["purchase_count_90d"] / df["purchase_count_365d"].replace(0, np.nan)).fillna(0)

    # Is this purchase bigger than usual?
    df["value_vs_usual"] = df["Total a Pagar"] / df["prior_mean_purchase_value"]

    # Customers without history
    df["first_purchase"] = (df["prior_purchase_count"] == 0).astype(int)

    # Season of the year, as text because month 12 is not "more" than month 1
    df["month"] = df["purchase_date"].dt.month.astype(str)

    return df


def add_past_return_share(df):
    """Share of past purchases of the customer that were followed by another one in 90 days."""
    df = df.sort_values(["customer_id", "purchase_date"]).reset_index(drop=True)

    # The gap before each purchase tells if the customer came back after the previous one
    gap = df["days_since_previous_purchase"]
    df["came_back"] = (gap <= 90).astype(int)
    df["has_gap"] = gap.notna().astype(int)

    # Count from the first purchase of the customer until the current one
    by_customer = df.groupby("customer_id")
    returns = by_customer["came_back"].cumsum()
    gaps = by_customer["has_gap"].cumsum()

    # +1 and +2 keep customers with few purchases close to 50%
    df["past_return_share"] = (returns + 1) / (gaps + 2)

    return df.drop(columns=["came_back", "has_gap"])


def split_holdout(df):
    """Keep the last 20% of the purchases for the end, with a 90-day gap before them."""
    df = df.sort_values(["purchase_date", "ID"]).reset_index(drop=True)
    cut = df["purchase_date"].quantile(0.8).normalize()
    dev = df[df["purchase_date"] < cut - GAP].reset_index(drop=True)
    holdout = df[df["purchase_date"] >= cut].reset_index(drop=True)
    return dev, holdout


def make_folds(dates):
    """3 temporal folds. Training stops 90 days before the validation starts."""
    # Split the days and not the rows, so one day is never in two folds
    days = np.sort(dates.unique())
    splitter = TimeSeriesSplit(n_splits=3)

    folds = []
    for _, valid_positions in splitter.split(days):
        valid_days = days[valid_positions]
        start = valid_days[0]
        end = valid_days[-1]

        is_train = dates < start - GAP
        is_valid = (dates >= start) & (dates <= end)
        folds.append((np.where(is_train)[0], np.where(is_valid)[0]))

    return folds


def baseline_f1(y, folds):
    """F1 in each fold if we say that everyone comes back."""
    scores = []
    for _, valid in folds:
        y_valid = y.iloc[valid]
        scores.append(f1_score(y_valid, np.ones(len(y_valid))))
    return scores


def best_cutoff(y, prob):
    """Cutoff with the highest F1."""
    cutoffs = np.arange(0.20, 0.71, 0.01)
    scores = [f1_score(y, prob >= c) for c in cutoffs]
    return cutoffs[np.argmax(scores)]


def evaluate(model, X, y, folds):
    """Metrics of a model in each fold."""
    train_y, train_prob = [], []
    valid_y, valid_prob = [], []

    for train, valid in folds:
        fitted = clone(model)
        fitted.fit(X.iloc[train], y.iloc[train])

        train_y.append(y.iloc[train])
        train_prob.append(fitted.predict_proba(X.iloc[train])[:, 1])
        valid_y.append(y.iloc[valid])
        valid_prob.append(fitted.predict_proba(X.iloc[valid])[:, 1])

    rows = []
    for i in range(len(folds)):
        # The cutoff comes from the other folds. Using the same fold would give an optimistic F1
        other_y = np.concatenate(valid_y[:i] + valid_y[i + 1:])
        other_prob = np.concatenate(valid_prob[:i] + valid_prob[i + 1:])
        cutoff = best_cutoff(other_y, other_prob)

        prediction = valid_prob[i] >= cutoff
        rows.append({
            "fold": i + 1,
            "cutoff": cutoff,
            "train_f1": f1_score(train_y[i], train_prob[i] >= cutoff),
            "f1": f1_score(valid_y[i], prediction),
            "precision": precision_score(valid_y[i], prediction),
            "recall": recall_score(valid_y[i], prediction),
            "auc": roc_auc_score(valid_y[i], valid_prob[i]),
        })

    return pd.DataFrame(rows).set_index("fold")


def compare(scores, reference):
    """Mean of each option and its difference to the reference, fold by fold."""
    rows = []
    for name, score in scores.items():
        row = {"option": name}
        for metric in ["f1", "auc"]:
            delta = score[metric] - scores[reference][metric]
            standard_error = delta.std() / np.sqrt(len(delta))

            row[metric] = score[metric].mean()
            row[metric + "_delta"] = delta.mean()
            row[metric + "_2sem"] = 2 * standard_error
        rows.append(row)
    return pd.DataFrame(rows).set_index("option").round(4)


class CapOutliers(TransformerMixin, BaseEstimator):
    """Cap extreme values. The limits are learned only from the training rows."""

    def __init__(self, method="percentile"):
        self.method = method

    def fit(self, X, y=None):
        if self.method == "percentile":
            self.low_ = X.quantile(0.01)
            self.high_ = X.quantile(0.99)
        else:
            q1 = X.quantile(0.25)
            q3 = X.quantile(0.75)
            iqr = q3 - q1
            self.low_ = q1 - 1.5 * iqr
            self.high_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        return X.clip(self.low_, self.high_, axis=1)


def log_skewed(X):
    """log1p in the columns with a long right tail."""
    X = X.copy()
    cols = [c for c in X.columns if c not in NO_LOG]
    X[cols] = np.log1p(X[cols])
    return X


def make_preprocess(X, impute="median", log=True, cap=None, scaler=StandardScaler()):
    """Preprocessing for numeric and text columns, to use inside a Pipeline."""
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]

    # add_indicator creates a 0/1 column that says where the value was missing
    if impute == "median":
        imputer = SimpleImputer(strategy="median", add_indicator=True)
    elif impute == "zero":
        imputer = SimpleImputer(strategy="constant", fill_value=0, add_indicator=True)
    else:
        imputer = KNNImputer(n_neighbors=10, add_indicator=True)

    steps = []
    if log:
        steps.append(("log", FunctionTransformer(log_skewed, feature_names_out="one-to-one")))
    if cap:
        steps.append(("cap", CapOutliers(cap)))

    # KNN uses distances, so the scaling has to come before the imputation
    if impute == "knn":
        steps += [("scale", scaler), ("impute", imputer)]
    else:
        steps += [("impute", imputer), ("scale", scaler)]

    # Categories with fewer than 20 rows are joined in one group
    encoder = OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist", sparse_output=False)
    text = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                     ("encode", encoder)])

    return ColumnTransformer([("num", Pipeline(steps), num), ("cat", text, cat)],
                             verbose_feature_names_out=False)


def mann_whitney(X, y):
    """Score of the Mann-Whitney test for each column. A small p-value gives a high score."""
    p_values = mannwhitneyu(X[y == 0], X[y == 1]).pvalue
    return -np.log10(p_values + 1e-300)


def mutual_info(X, y):
    """Mutual information with a fixed seed."""
    return mutual_info_classif(X, y, random_state=RANDOM_STATE)


class VoteSelector(TransformerMixin, BaseEstimator):
    """Keep the columns chosen by at least 2 of 3 families: filter, wrapper, embedded."""

    def __init__(self, k=40):
        self.k = k

    def fit(self, X, y):
        y = np.asarray(y)

        # Filter: the 3 tests are similar, so together they count as one vote
        anova = SelectKBest(f_classif, k=self.k).fit(X, y)
        whitney = SelectKBest(mann_whitney, k=self.k).fit(X, y)
        mutual = SelectKBest(mutual_info, k=self.k).fit(X, y)
        times_chosen = anova.get_support().astype(int) + whitney.get_support() + mutual.get_support()

        # Wrapper: remove the weakest 10 columns at a time until k are left
        rfe = RFE(LogisticRegression(C=0.1, max_iter=2000), n_features_to_select=self.k, step=10)
        rfe.fit(X, y)

        # Embedded: L1 puts the coefficients of weak columns at zero
        lasso = LogisticRegression(l1_ratio=1, solver="liblinear", C=0.1, random_state=RANDOM_STATE)
        lasso.fit(X, y)

        self.votes_ = pd.DataFrame({
            "filter": times_chosen >= 2,
            "wrapper": rfe.support_,
            "embedded": lasso.coef_[0] != 0,
        })
        self.keep_ = (self.votes_.sum(axis=1) >= 2).to_numpy()
        return self

    def transform(self, X):
        return X[:, self.keep_]

    def get_feature_names_out(self, names=None):
        return np.asarray(names)[self.keep_]
