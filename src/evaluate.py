"""Evaluation helpers shared by the modeling notebook.

Gain and lift follow the definition in the course's ensemble lesson: sort works
from highest to lowest predicted chance, take the top share, and ask what share
of all works that end up on view is in it (gain) and how many times better that
is than picking at random (lift). The class looked at the top 20%. Only about 1%
of works are on view, so here we look at the top 1% and the top 5%. Works with
exactly the same score share the cut in proportion (the class version simply
takes the first rows), so a constant score gets a lift of exactly 1.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def expected_hits(y_true, probability, n_take):
    """Expected number of positives among the `n_take` highest-scored works."""
    y_true = np.asarray(y_true, dtype=float)
    probability = np.round(np.asarray(probability, dtype=float), 8)
    order = np.argsort(-probability, kind="stable")
    y_sorted, p_sorted = y_true[order], probability[order]
    n_take = int(round(n_take))
    if n_take <= 0:
        return 0.0
    if n_take >= len(y_true):
        return float(y_true.sum())
    edge = p_sorted[n_take - 1]
    above = p_sorted > edge
    tied = p_sorted == edge
    return float(y_sorted[above].sum() + y_sorted[tied].mean() * (n_take - above.sum()))


def gain_lift(y_true, probability, fraction):
    """Gain and lift when we take the top `fraction` of works."""
    gain = expected_hits(y_true, probability, fraction * len(y_true)) / np.sum(y_true)
    return gain, gain / fraction


def score_model(name, y_true, probability, wall_size=None):
    """One row of the comparison table.

    wall_size: the number of works to put on a "predicted wall" list
    (we use the number of works on view on the day of the prediction).
    """
    gain_1pct, lift_1pct = gain_lift(y_true, probability, 0.01)
    row = {
        "model": name,
        "log_loss": log_loss(y_true, probability, labels=[0, 1]),
        "roc_auc": roc_auc_score(y_true, probability),
        "avg_precision": average_precision_score(y_true, probability),
        "gain_top_1pct": gain_1pct,
        "lift_top_1pct": lift_1pct,
        "gain_top_5pct": gain_lift(y_true, probability, 0.05)[0],
        "mean_predicted": float(np.mean(probability)),
        "actual_rate": float(np.mean(y_true)),
    }
    if wall_size:
        row["wall_list_hits"] = expected_hits(y_true, probability, wall_size)
        row["wall_list_precision"] = row["wall_list_hits"] / wall_size
    return row


def gain_curve(y_true, probability):
    """Share of works taken (x) and share of next year's wall found (y).

    Works with exactly the same score share their hits evenly, as in
    `expected_hits`, so the curve does not depend on the order of the rows.
    A block of tied works shows as a straight line.
    """
    scored = pd.DataFrame({
        "actual": np.asarray(y_true, dtype=float),
        "p": np.round(np.asarray(probability, dtype=float), 8),
    })
    block_rate = scored.groupby("p")["actual"].transform("mean").to_numpy()
    order = np.argsort(-scored["p"].to_numpy(), kind="stable")
    x = np.arange(1, len(scored) + 1) / len(scored)
    found = np.cumsum(block_rate[order]) / scored["actual"].sum()
    return np.insert(x, 0, 0), np.insert(found, 0, 0)


def bootstrap_by_artist(table, y_col, prob_cols, score, n_boot=300, seed=42):
    """95% intervals for a score, resampling whole artists with replacement
    (works by one artist tend to go on view together, so they are not independent).

    score(y, p) -> number.  Returns {column: (low, high)} for each column in
    prob_cols, plus {'difference': (low, high)} for the first column minus the
    second when two columns are given.
    """
    rng = np.random.default_rng(seed)
    groups = table["first_artist_id"].fillna("work " + table["object_id"].astype(str))
    codes, _ = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    y = table[y_col].to_numpy()
    probs = {c: np.asarray(table[c]) for c in prob_cols}
    draws = {c: [] for c in prob_cols}
    n_groups = codes.max() + 1
    for _ in range(n_boot):
        picked = rng.integers(0, n_groups, n_groups)
        rows = np.concatenate([order[starts[g]:starts[g + 1]] for g in picked])
        if y[rows].sum() == 0:
            continue
        for c in prob_cols:
            draws[c].append(score(y[rows], probs[c][rows]))
    out = {c: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for c, v in draws.items()}
    if len(prob_cols) == 2:
        diff = np.asarray(draws[prob_cols[0]]) - np.asarray(draws[prob_cols[1]])
        out["difference"] = (np.percentile(diff, 2.5), np.percentile(diff, 97.5))
    return out
