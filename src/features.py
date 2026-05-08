from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class AggregationSpec:
    key_col: str
    value_col: str
    method: str


def add_row_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    num_cols = frame.select_dtypes(include=["number"]).columns.tolist()

    if not num_cols:
        return frame

    frame["num_mean"] = frame[num_cols].mean(axis=1)
    frame["num_std"] = frame[num_cols].std(axis=1).fillna(0)
    frame["num_sum"] = frame[num_cols].sum(axis=1)
    frame["num_nonzero"] = (frame[num_cols] != 0).sum(axis=1)
    return frame


def fit_group_aggregations(train_df: pd.DataFrame, target_col: str) -> list[AggregationSpec]:
    categorical_cols = train_df.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = train_df.select_dtypes(include=["number"]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col != target_col]

    specs: list[AggregationSpec] = []
    for cat_col in categorical_cols[:3]:
        for num_col in numeric_cols[:3]:
            specs.append(AggregationSpec(key_col=cat_col, value_col=num_col, method="mean"))
            specs.append(AggregationSpec(key_col=cat_col, value_col=num_col, method="median"))
    return specs


def apply_group_aggregations(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    specs: list[AggregationSpec],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_frame = train_df.copy()
    valid_frame = valid_df.copy()

    for spec in specs:
        agg_name = f"agg_{spec.key_col}_{spec.value_col}_{spec.method}"
        mapping = train_frame.groupby(spec.key_col, dropna=False)[spec.value_col].agg(spec.method)
        global_value = float(train_frame[spec.value_col].agg(spec.method))

        train_frame[agg_name] = train_frame[spec.key_col].map(mapping).fillna(global_value)
        valid_frame[agg_name] = valid_frame[spec.key_col].map(mapping).fillna(global_value)

    return train_frame, valid_frame


def clip_outliers_iqr(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_frame = train_df.copy()
    valid_frame = valid_df.copy()

    numeric_cols = train_frame.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        q1, q3 = train_frame[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0 or np.isnan(iqr):
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        train_frame[col] = train_frame[col].clip(lower, upper)
        valid_frame[col] = valid_frame[col].clip(lower, upper)

    return train_frame, valid_frame
