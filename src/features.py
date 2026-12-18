"""Cleaning, target and feature code shared by every notebook.

One row = one artwork in MoMA's collection on a snapshot day.
Target: on_view_next = 1 if the work is on view about one year later, else 0.

Every input comes from the snapshot MoMA published on the earlier day, so it was
public before the outcome happened. The later snapshot is used only for the target.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = ROOT / "data" / "snapshots"
SNAPSHOT_URL = ("https://raw.githubusercontent.com/ZorigoKH/wall-or-vault/main/"
                "data/snapshots/moma_{date}.csv.gz")

# Each pair is (day the inputs were published, day the outcome is read).
# "train" is used to tune and choose the models. "second" is only added to the
# training data for the final fit: its inputs (Dec 2024) come before the training
# outcome (Feb 2025), so it cannot fairly score a model trained on "train".
# "test" is the final check. It was scored twice (see the modeling notebook).
PAIRS = {
    "train": ("2024-02-20", "2025-02-11"),
    "second": ("2024-12-31", "2025-12-30"),
    "test": ("2025-12-30", "2026-12-15"),
}
ALL_DATES = sorted({day for pair in PAIRS.values() for day in pair})

TARGET = "on_view_next"

CATEGORICAL_FEATURES = ["department", "classification", "medium", "nationality",
                        "credit_type", "artist_gender"]
NUMERIC_FEATURES = ["log_artist_works", "log_artist_other_on_view", "n_artists", "artist_age",
                    "work_age", "years_owned", "log_area"]
FLAG_FEATURES = ["on_view_now", "artist_alive", "has_depth", "has_duration", "has_image",
                 "cataloged"]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + FLAG_FEATURES


def load_snapshot(date):
    """Read one saved snapshot; fall back to the copy on GitHub (for Colab)."""
    path = SNAPSHOT_DIR / f"moma_{date}.csv.gz"
    source = path if path.exists() else SNAPSHOT_URL.format(date=date)
    return pd.read_csv(source, low_memory=False)


def first_item(series):
    """First entry of a field that lists one value per artist, e.g. '(1930) (1945)' -> '1930'."""
    return series.astype(str).str.extract(r"\(([^)]*)\)")[0]


def credit_type(credit_line):
    """Sort the credit line into a few ways a work can enter the collection."""
    text = credit_line.fillna("").str.lower()
    return pd.Series(np.select(
        [text.str.contains("gift of the artist"), text.str.contains("gift"),
         text.str.contains("purchase"), text.str.contains("fund"),
         text.str.contains("bequest")],
        ["Gift of the artist", "Gift", "Purchase", "Fund", "Bequest"], default="Other"),
        index=credit_line.index)


def artist_gender(gender):
    """female / male / mixed (several artists of different genders) / unknown."""
    text = gender.fillna("").str.lower()
    female = text.str.contains(r"\(female\)")
    male = text.str.contains(r"\(male\)")
    return pd.Series(np.select([female & male, female, male], ["mixed", "female", "male"],
                               default="unknown"), index=gender.index)


def add_features(snapshot, date):
    """Build the model inputs from one snapshot, as of its publication day."""
    day = pd.Timestamp(date)
    df = pd.DataFrame({"object_id": snapshot["ObjectID"], "title": snapshot["Title"],
                       "artist": snapshot["Artist"]})

    df["on_view_now"] = snapshot["OnView"].notna().astype(int)
    df["department"] = snapshot["Department"].fillna("Unknown")
    df["classification"] = snapshot["Classification"].fillna("Unknown")
    df["medium"] = snapshot["Medium"].fillna("Unknown").str.lower().str.strip()
    df["credit_type"] = credit_type(snapshot["CreditLine"])

    # the artist (for works with several artists, the first one listed)
    ids = snapshot["ConstituentID"].fillna("").astype(str)
    df["first_artist_id"] = ids.str.split(",").str[0].str.strip().replace("", np.nan)
    df["n_artists"] = ids.str.count(",") + (ids != "").astype(int)
    df["nationality"] = first_item(snapshot["Nationality"]).replace("", np.nan).fillna("Unknown")
    df["artist_gender"] = artist_gender(snapshot["Gender"])
    born = pd.to_numeric(first_item(snapshot["BeginDate"]), errors="coerce").replace(0, np.nan)
    died = pd.to_numeric(first_item(snapshot["EndDate"]), errors="coerce")
    df["artist_age"] = day.year - born            # years since the artist's birth
    df["artist_alive"] = ((died == 0) & born.notna()).astype(int)

    # how many works by this artist MoMA owns, and how many others are on view today
    by_artist = df.groupby("first_artist_id")["on_view_now"]
    df["artist_works"] = by_artist.transform("size").fillna(1)
    df["artist_other_on_view"] = (by_artist.transform("sum") - df["on_view_now"]).fillna(0)
    df["log_artist_works"] = np.log1p(df["artist_works"])
    df["log_artist_other_on_view"] = np.log1p(df["artist_other_on_view"])

    # the work itself
    year_made = pd.to_numeric(snapshot["Date"].astype(str).str.extract(r"(\d{4})")[0],
                              errors="coerce")
    df["work_age"] = day.year - year_made
    acquired = pd.to_datetime(snapshot["DateAcquired"], errors="coerce")
    df["years_owned"] = (day - acquired).dt.days / 365.25
    # acquired in the last two years: used by one reference rule, not a model input
    df["new_arrival"] = (df["years_owned"] <= 2).astype(int)
    height = pd.to_numeric(snapshot["Height (cm)"], errors="coerce")
    width = pd.to_numeric(snapshot["Width (cm)"], errors="coerce")
    df["log_area"] = np.log1p(height * width)
    df["has_depth"] = (pd.to_numeric(snapshot["Depth (cm)"], errors="coerce") > 0).astype(int)
    df["has_duration"] = (pd.to_numeric(snapshot["Duration (sec.)"], errors="coerce") > 0).astype(int)

    # the state of the online record on that day
    df["has_image"] = snapshot["HasImage"].astype(int)
    df["cataloged"] = (snapshot["Cataloged"] == "Y").astype(int)
    return df


def build_pair(feature_date, outcome_date):
    """Inputs from the earlier snapshot, target from the later one.

    A work that is no longer in the later file (for example, removed from the
    collection) counts as not on view.
    """
    df = add_features(load_snapshot(feature_date), feature_date)
    later = load_snapshot(outcome_date)
    on_view_later = set(later.loc[later["OnView"].notna(), "ObjectID"])
    df[TARGET] = df["object_id"].isin(on_view_later).astype(int)
    df["still_listed"] = df["object_id"].isin(set(later["ObjectID"])).astype(int)
    df["gallery_next"] = df["object_id"].map(later.set_index("ObjectID")["OnView"])
    df["feature_date"], df["outcome_date"] = feature_date, outcome_date
    return df


def build_all():
    """The three pairs: {'train': table, 'second': table, 'test': table}."""
    return {name: build_pair(*dates) for name, dates in PAIRS.items()}
