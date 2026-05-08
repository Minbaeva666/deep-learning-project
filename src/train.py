from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import load_dataframe, split_data
from .features import add_row_aggregates, apply_group_aggregations, clip_outliers_iqr, fit_group_aggregations


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_features = x.select_dtypes(include=["number"]).columns
    categorical_features = x.select_dtypes(include=["object", "category"]).columns

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def build_models(random_state: int = 42):
    rf = RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)
    et = ExtraTreesRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)
    gbr = GradientBoostingRegressor(random_state=random_state)

    stacking = StackingRegressor(
        estimators=[("rf", rf), ("et", et), ("gbr", gbr)],
        final_estimator=RidgeCV(alphas=np.logspace(-3, 2, 25)),
        passthrough=False,
        n_jobs=-1,
    )

    return {
        "random_forest": rf,
        "extra_trees": et,
        "gradient_boosting": gbr,
        "stacking": stacking,
    }


def train_and_select_best(
    data_path: str,
    artifacts_dir: str = "artifacts",
    country: str | None = None,
    city: str | None = None,
    country_col: str | None = None,
    city_col: str | None = None,
) -> dict:
    df = load_dataframe(
        data_path,
        country=country,
        city=city,
        country_col=country_col,
        city_col=city_col,
    )

    x_train, x_valid, y_train, y_valid = split_data(df, target_col="price")
    validation_frame = x_valid.copy()
    train_df = x_train.copy()
    train_df["price"] = y_train.values

    x_train = add_row_aggregates(x_train)
    x_valid = add_row_aggregates(x_valid)

    train_with_target = x_train.copy()
    train_with_target["price"] = y_train.values
    specs = fit_group_aggregations(train_with_target, target_col="price")
    x_train, x_valid = apply_group_aggregations(x_train, x_valid, specs)
    x_train, x_valid = clip_outliers_iqr(x_train, x_valid)

    preprocessor = build_preprocessor(x_train)
    models = build_models()

    scores: dict[str, dict[str, float]] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for model_name, model in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipeline.fit(x_train, y_train)
        pred = pipeline.predict(x_valid)

        mae = mean_absolute_error(y_valid, pred)
        r2 = r2_score(y_valid, pred)
        scores[model_name] = {"mae": float(mae), "r2": float(r2)}
        trained_pipelines[model_name] = pipeline

    best_model_name = sorted(scores.items(), key=lambda item: item[1]["mae"])[0][0]
    best_pipeline = trained_pipelines[best_model_name]
    best_pred = best_pipeline.predict(x_valid)

    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    model_path = artifacts / "best_model.joblib"
    meta_path = artifacts / "metrics.json"
    pred_path = artifacts / "validation_predictions.csv"

    joblib.dump(
        {
            "pipeline": best_pipeline,
            "aggregation_specs": specs,
        },
        model_path,
    )

    summary = {
        "best_model": best_model_name,
        "scores": scores,
        "model_path": str(model_path),
        "predictions_path": str(pred_path),
        "train_rows": int(len(train_df)),
        "country_filter": country,
        "city_filter": city,
    }

    predictions_df = validation_frame.reset_index().copy()
    predictions_df["actual_price"] = y_valid.values
    predictions_df["predicted_price"] = best_pred
    predictions_df["abs_error"] = np.abs(y_valid.values - best_pred)
    predictions_df.to_csv(pred_path, index=False)

    meta_path.write_text(pd.Series(summary).to_json(force_ascii=False, indent=2), encoding="utf-8")
    return summary
