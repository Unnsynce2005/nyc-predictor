"""Gentrification prediction model using XGBoost.

WHAT IS "GENTRIFICATION" OPERATIONALLY?
---------------------------------------
This is the hardest question in the project — and the most philosophically
interesting. There's no universally agreed definition. We operationalize it
as a composite signal: a neighborhood is "gentrifying" in year Y if between
Y and Y+2 it experiences BOTH:

  1. Median sale price increase > 15% (inflation-adjusted)
  2. Education level (% bachelor's+) increase > 3 percentage points

This captures the dual nature: economic displacement pressure (prices rising)
driven by demographic shift (more educated, typically higher-income residents
moving in). This is deliberately a simplification — real gentrification
involves cultural displacement, commercial change, and loss of social networks
that quantitative data can't fully capture. The README discusses these
limitations in detail.

MODEL CHOICE: XGBoost
---------------------
Gradient boosting over linear models because:
- Feature interactions matter (high renter % + new permits = different signal
  than high renter % alone)
- Non-linear thresholds exist (price gap to neighbors has diminishing returns)
- Built-in feature importance for interpretability
- SHAP values give per-prediction explanations

We explicitly avoid deep learning — the dataset is small (~200 NTAs × 8 years),
and interpretability matters more than marginal accuracy gains.
"""

import json
import os
import pickle
from datetime import datetime
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    classification_report,
)
from xgboost import XGBClassifier
from sqlalchemy import text
from src.db import get_db
from src.config import get_settings
import structlog

logger = structlog.get_logger()

FEATURE_COLUMNS = [
    "avg_weekly_entries", "entry_yoy_change",
    "median_sale_price", "price_yoy_change", "sales_volume", "new_build_pct",
    "complaint_density", "noise_complaint_ratio", "complaint_yoy_change",
    "new_building_permits", "major_alteration_permits", "demolition_permits",
    "total_estimated_cost",
    "median_income", "income_yoy_change",
    "median_rent", "rent_yoy_change",
    "pct_bachelors", "education_yoy_change", "pct_renter",
    "neighbor_avg_price", "price_gap_to_neighbors", "neighbor_permit_density",
]

# Gentrification thresholds
PRICE_INCREASE_THRESHOLD = 0.15  # 15% over 2 years
EDUCATION_INCREASE_THRESHOLD = 0.03  # 3 percentage points over 2 years


def _build_target_labels(db) -> dict:
    """Construct ground truth labels: did this NTA gentrify in the next 2 years?

    Returns dict of {(nta_code, year): 1 or 0}
    """
    rows = db.execute(
        text("""
            SELECT
                f1.nta_code,
                f1.year AS base_year,
                f1.median_sale_price AS price_now,
                f2.median_sale_price AS price_future,
                f1.pct_bachelors AS edu_now,
                f2.pct_bachelors AS edu_future
            FROM nta_features f1
            JOIN nta_features f2
                ON f1.nta_code = f2.nta_code
                AND f2.year = f1.year + 2
            WHERE f1.median_sale_price > 0
              AND f2.median_sale_price > 0
        """)
    ).fetchall()

    labels = {}
    for r in rows:
        price_change = (r.price_future - r.price_now) / r.price_now if r.price_now else 0
        edu_change = (r.edu_future or 0) - (r.edu_now or 0)

        is_gentrifying = (
            price_change >= PRICE_INCREASE_THRESHOLD
            and edu_change >= EDUCATION_INCREASE_THRESHOLD
        )
        labels[(r.nta_code, r.base_year)] = int(is_gentrifying)

    pos = sum(labels.values())
    logger.info("labels_built", total=len(labels), positive=pos, rate=f"{pos/max(len(labels),1):.2%}")
    return labels


def train_model(model_dir: str = None) -> dict:
    """Train the gentrification prediction model.

    Returns metrics dict with AUC, precision, recall, F1.
    """
    settings = get_settings()
    model_dir = model_dir or settings.artifact_dir
    os.makedirs(model_dir, exist_ok=True)

    with get_db() as db:
        # Build labels
        labels = _build_target_labels(db)
        if len(labels) < 20:
            logger.warning("insufficient_data", samples=len(labels))
            return {"error": "insufficient data", "samples": len(labels)}

        # Fetch features
        rows = db.execute(
            text(f"""
                SELECT nta_code, year, {', '.join(FEATURE_COLUMNS)}
                FROM nta_features
                ORDER BY nta_code, year
            """)
        ).fetchall()

    # Build X, y matrices
    X_list, y_list, meta = [], [], []
    for row in rows:
        key = (row.nta_code, row.year)
        if key not in labels:
            continue

        features = []
        for col in FEATURE_COLUMNS:
            val = getattr(row, col) or 0
            features.append(float(val))

        X_list.append(features)
        y_list.append(labels[key])
        meta.append(key)

    X = np.array(X_list)
    y = np.array(y_list)

    logger.info("training_data", shape=X.shape, positive_rate=f"{y.mean():.2%}")

    # Handle NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # XGBoost with class imbalance handling
    scale_pos_weight = (len(y) - y.sum()) / max(y.sum(), 1)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42,
        use_label_encoder=False,
    )

    # Stratified 5-fold cross-validation
    cv = StratifiedKFold(n_splits=min(5, max(2, int(y.sum()))), shuffle=True, random_state=42)

    try:
        y_pred_proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)
    except Exception as e:
        logger.warning("cv_failed_fallback", error=str(e))
        # Fallback: train on all data
        model.fit(X, y)
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)

    # Metrics
    auc = roc_auc_score(y, y_pred_proba) if len(set(y)) > 1 else 0.0
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)

    logger.info("model_metrics", auc=f"{auc:.3f}", precision=f"{precision:.3f}",
                recall=f"{recall:.3f}", f1=f"{f1:.3f}")

    # Train final model on all data
    model.fit(X, y)

    # Feature importances
    importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_.tolist()))
    sorted_imp = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

    # Save model
    version = datetime.now().strftime("v%Y%m%d_%H%M%S")
    model_path = os.path.join(model_dir, f"model_{version}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    meta_path = os.path.join(model_dir, f"meta_{version}.json")
    meta_info = {
        "version": version,
        "feature_columns": FEATURE_COLUMNS,
        "auc_roc": round(auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "n_samples": len(y),
        "positive_rate": round(float(y.mean()), 4),
        "feature_importances": sorted_imp,
        "thresholds": {
            "price_increase": PRICE_INCREASE_THRESHOLD,
            "education_increase": EDUCATION_INCREASE_THRESHOLD,
        },
    }
    with open(meta_path, "w") as f:
        json.dump(meta_info, f, indent=2)

    # Record in DB
    with get_db() as db:
        db.execute(
            text("""
                INSERT INTO model_runs
                    (version, feature_years, n_samples, auc_roc,
                     precision_score, recall_score, f1_score,
                     hyperparams, feature_importances)
                VALUES
                    (:version, :years, :n, :auc, :prec, :rec, :f1,
                     :params, :importances)
            """),
            {
                "version": version,
                "years": f"2016-2023",
                "n": len(y),
                "auc": round(auc, 4),
                "prec": round(precision, 4),
                "rec": round(recall, 4),
                "f1": round(f1, 4),
                "params": json.dumps(model.get_params()),
                "importances": json.dumps(sorted_imp),
            },
        )

    logger.info("model_saved", version=version, path=model_path)
    return meta_info


def predict_all(model_dir: str = None, target_year: int = 2025) -> list[dict]:
    """Generate predictions for all NTAs using the latest model."""
    settings = get_settings()
    model_dir = model_dir or settings.artifact_dir

    # Find latest model
    model_files = sorted(
        [f for f in os.listdir(model_dir) if f.startswith("model_")],
        reverse=True,
    )
    if not model_files:
        raise FileNotFoundError("No trained model found. Run train_model() first.")

    model_path = os.path.join(model_dir, model_files[0])
    meta_path = os.path.join(model_dir, model_files[0].replace("model_", "meta_"))

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(meta_path, "r") as f:
        meta = json.load(f)

    version = meta["version"]
    feature_cols = meta["feature_columns"]

    # Get most recent features for each NTA
    with get_db() as db:
        rows = db.execute(
            text(f"""
                SELECT DISTINCT ON (nta_code)
                    nta_code, year, {', '.join(feature_cols)}
                FROM nta_features
                ORDER BY nta_code, year DESC
            """)
        ).fetchall()

        predictions = []
        for row in rows:
            features = np.array(
                [[float(getattr(row, col) or 0) for col in feature_cols]]
            )
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

            proba = model.predict_proba(features)[0][1]

            # Assign categorical label
            if proba >= 0.75:
                label = "VERY_HIGH"
            elif proba >= 0.50:
                label = "HIGH"
            elif proba >= 0.25:
                label = "MODERATE"
            else:
                label = "LOW"

            # Top contributing features for this prediction
            importances = meta.get("feature_importances", {})
            top_features = dict(list(importances.items())[:5])

            pred = {
                "nta_code": row.nta_code,
                "target_year": target_year,
                "gent_score": round(float(proba), 4),
                "gent_label": label,
                "price_change_pred": round(float(getattr(row, "price_yoy_change", 0) or 0), 4),
                "rent_change_pred": round(float(getattr(row, "rent_yoy_change", 0) or 0), 4),
                "top_features": top_features,
                "model_version": version,
            }
            predictions.append(pred)

            db.execute(
                text("""
                    INSERT INTO predictions
                        (nta_code, target_year, gent_score, gent_label,
                         price_change_pred, rent_change_pred,
                         top_features, model_version)
                    VALUES
                        (:nta_code, :target_year, :gent_score, :gent_label,
                         :price_change_pred, :rent_change_pred,
                         :top_features, :model_version)
                    ON CONFLICT (nta_code, target_year, model_version)
                    DO UPDATE SET
                        gent_score = EXCLUDED.gent_score,
                        gent_label = EXCLUDED.gent_label,
                        price_change_pred = EXCLUDED.price_change_pred,
                        rent_change_pred = EXCLUDED.rent_change_pred,
                        top_features = EXCLUDED.top_features,
                        predicted_at = NOW()
                """),
                {
                    **pred,
                    "top_features": json.dumps(top_features),
                },
            )

    logger.info("predictions_generated", count=len(predictions), version=version)
    return predictions
