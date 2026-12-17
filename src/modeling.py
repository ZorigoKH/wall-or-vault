"""Model-building code shared by the modeling notebook."""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import features as F

SEED = 42

# 5 folds that keep all works by one artist together, so a model is always
# scored on artists it did not see in training (see the modeling notebook)
FOLDS = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def artist_groups(df):
    """The artist of each work (works with no artist form their own group)."""
    return df["first_artist_id"].fillna("work " + df["object_id"].astype(str)).to_numpy()


def oof_predict(make, df, features=None):
    """Out-of-fold predicted probabilities: each work is scored by a model
    trained on the other four folds. `make()` returns a fresh, unfitted model."""
    data = df if features is None else df[features]
    prob = np.zeros(len(df))
    for fit_idx, score_idx in FOLDS.split(df, df[F.TARGET], artist_groups(df)):
        model = make().fit(data.iloc[fit_idx], df[F.TARGET].iloc[fit_idx])
        prob[score_idx] = model.predict_proba(data.iloc[score_idx])[:, 1]
    return prob


def make_preprocessor(features=F.MODEL_FEATURES):
    """Categories -> 0/1 columns (values seen fewer than 50 times are pooled as
    "infrequent"). Numbers -> missing values filled with the median (plus a 0/1
    "was missing" column), then rescaled. Flags pass through."""
    cats = [c for c in F.CATEGORICAL_FEATURES if c in features]
    nums = [c for c in F.NUMERIC_FEATURES if c in features]
    flags = [c for c in F.FLAG_FEATURES if c in features]
    return make_column_transformer(
        (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cats),
        (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), nums),
        ("passthrough", flags),
    )


def make_model(kind, settings, features=F.MODEL_FEATURES):
    """Preprocessing followed by one of the model types with the given settings."""
    if kind == "Logistic regression":
        model = LogisticRegression(max_iter=3000, **settings)
    elif kind == "Decision tree":
        model = DecisionTreeClassifier(random_state=SEED, **settings)
    elif kind == "Random forest":
        model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED, **settings)
    elif kind == "XGBoost":
        model = XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              eval_metric="logloss", n_jobs=-1, random_state=SEED, **settings)
    else:
        raise ValueError(f"unknown model type: {kind}")
    return Pipeline([("prep", make_preprocessor(features)), ("model", model)])


class GroupRate:
    """A lookup table: predict the share of training works with the same values
    of `keys` that were on view a year later. Groups with fewer than `min_count`
    training works, or not seen in training, get the overall rate.

    keys = []                 -> the baseline (same rate for every work)
    keys = ['on_view_now']    -> "same as today": one rate for works on view, one for the rest
    """

    def __init__(self, keys, min_count=50):
        self.keys = keys
        self.min_count = min_count

    def fit(self, X, y):
        self.overall_ = float(np.mean(y))
        if self.keys:
            stats = X[self.keys].astype(str).assign(y=np.asarray(y))
            grouped = stats.groupby(self.keys)["y"].agg(["mean", "size"])
            self.rates_ = grouped.loc[grouped["size"] >= self.min_count, "mean"]
        return self

    def predict_proba(self, X):
        if not self.keys:
            p = np.full(len(X), self.overall_)
        else:
            keys = X[self.keys].astype(str)
            index = pd.MultiIndex.from_frame(keys) if len(self.keys) > 1 else pd.Index(keys.iloc[:, 0])
            p = self.rates_.reindex(index).to_numpy(dtype=float)
            p = np.where(np.isnan(p), self.overall_, p)
        p = np.clip(p, 1e-4, 1 - 1e-4)   # keep log loss finite
        return np.column_stack([1 - p, p])
