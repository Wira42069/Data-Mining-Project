"""
The model-selection rule (frozen in stage 02, applied in stage 04).

1. Rank the tuned variants by cross-validated mean PR-AUC (training split only).
2. Every variant within config.NEAR_TIE_MARGIN (0.005) of the top score counts as a tie.
3. Among the tied variants choose the most interpretable model
   (config.INTERPRETABILITY_ORDER); remaining ties go to the higher PR-AUC.
"""
from __future__ import annotations

import pandas as pd

from . import config


def select_variant(table: pd.DataFrame, margin: float = config.NEAR_TIE_MARGIN,
                   metric: str = "pr_auc_mean") -> tuple[pd.Series, pd.DataFrame]:
    """
    Apply the rule to a table with columns variant, model and `metric`. Returns the chosen
    row and the ranked table with the columns near_tie, is_top and selected.
    """
    if table.empty:
        raise ValueError("No variants to select from")
    ranked = table.sort_values(metric, ascending=False).reset_index(drop=True)
    top = ranked.iloc[0]
    ranked["near_tie"] = ranked[metric] >= top[metric] - margin
    rank = {m: i for i, m in enumerate(config.INTERPRETABILITY_ORDER)}
    ranked["interpretability_rank"] = ranked["model"].map(rank).fillna(len(rank)).astype(int)
    candidates = ranked[ranked["near_tie"]].sort_values(
        ["interpretability_rank", metric], ascending=[True, False])
    chosen = candidates.iloc[0].copy()
    ranked["is_top"] = ranked["variant"] == top["variant"]
    ranked["selected"] = ranked["variant"] == chosen["variant"]
    return chosen, ranked


def select_from_frozen(table: pd.DataFrame, frozen: dict) -> tuple[pd.Series, pd.DataFrame]:
    """select_variant() with the metric and margin read from reports/frozen_criteria.json."""
    return select_variant(table, frozen["near_tie_margin"], f"{frozen['primary_metric']}_mean")
