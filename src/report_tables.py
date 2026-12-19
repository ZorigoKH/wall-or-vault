"""Show the saved result tables with plain-English names (used by the final report)."""
from pathlib import Path

import pandas as pd

MODELS = Path(__file__).resolve().parents[1] / "models"

# plain-English names for the columns of the saved tables
NAMES = {
    'log_loss': 'Log loss', 'roc_auc': 'ROC AUC', 'avg_precision': 'Average precision',
    'gain_top_1pct': 'Top 1% of all works: gain', 'gain_top_5pct': 'Top 5% of all works: gain',
    'gain_top_10pct': 'Top 10% of all works: gain', 'wall_list_hits': 'Wall-sized list: hits',
    'mean_predicted': 'Mean predicted',
    'actual_rate': 'Actual rate', 'list_size': 'List size', 'hits': 'On view a year later',
    'precision': 'Precision', 'share_caught': 'Share caught, of the works that came out of storage',
    'final_low': 'Final: 95% low', 'final_high': 'Final: 95% high',
    'reference_low': 'Rule: 95% low', 'reference_high': 'Rule: 95% high',
    'difference_low': 'Difference: 95% low', 'difference_high': 'Difference: 95% high',
    'final model': 'Final model', 'reference': 'Rule', 'works': 'Works',
    'on_view_next': 'On view a year later', 'auc_reference': 'AUC: department rule', 'auc_new_arrival': 'AUC: new-arrival rule', 'auc_final': 'AUC: final model',
    'caught_by_top_5pct_shortlist': 'Caught by the top-5% shortlist',
    'stored_gain_top_5pct': 'Shortlist (top 5% of works in storage): share caught',
    'works_from_storage': 'Works that came out of storage',
    'in_top_5pct_of_stored': 'In top 5% of works in storage', 'in_top_10pct_of_stored': 'In top 10% of works in storage',
}


# row labels from the saved tables
ROWS = {'Same as today + department': 'Department rule',
        'Same as today + department + new arrival': 'New-arrival rule',
        'new faces': 'Works by never-shown artists',
        'ROC AUC, all works': 'ROC AUC: against the department rule',
        'Gain, top 5% of stored works': 'Shortlist share: against the department rule',
        'ROC AUC, all works: against the new-arrival rule': 'ROC AUC: against the new-arrival rule',
        'Gain, top 5% of stored works: against the new-arrival rule': 'Shortlist share: against the new-arrival rule',
        'top 1% of stored': 'Top 1% of works in storage', 'top 5% of stored': 'Top 5% of works in storage',
        'top 10% of stored': 'Top 10% of works in storage'}
# columns that are counts of works: shown as whole numbers
# (where models give tied chances, a list's hits are an expected count, so they are rounded)
COUNTS = ['list_size', 'hits', 'wall_list_hits', 'works', 'on_view_next', 'caught_by_top_5pct_shortlist', 'works_from_storage',
          'in_top_5pct_of_stored', 'in_top_10pct_of_stored']


def show(name, columns=None, index_col=0, stored=False):
    """Load a saved result table and give it readable names.

    stored=True is for tables about works in storage only: there the top 1%, 5%
    and 10% are shares of stored works, so the column names say so.
    """
    table = pd.read_csv(MODELS / f'{name}.csv', index_col=index_col)
    if columns:
        table = table[columns]
    for column in table.columns:
        if column in COUNTS:
            table[column] = table[column].round().astype(int)
        elif column in ('log_loss', 'mean_predicted', 'actual_rate'):
            table[column] = table[column].round(4)
        elif table[column].dtype.kind == 'f':
            table[column] = table[column].round(3)
    table = table.rename(columns=NAMES, index={**NAMES, **ROWS})
    if stored:
        table = table.rename(columns=lambda label: label.replace('of all works: gain', 'of works in storage: share caught'))
    table.index.names = [None] * table.index.nlevels
    return table
