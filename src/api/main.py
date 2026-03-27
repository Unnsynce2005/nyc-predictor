"""FastAPI REST API for NYC Neighborhood Change Predictor.

Endpoints:
  GET  /api/health                     — service health + DB connectivity
  GET  /api/predictions                — all NTA predictions (with optional filters)
  GET  /api/predictions/{nta_code}     — single NTA prediction + full feature breakdown
  GET  /api/neighborhoods              — all NTAs with latest scores (GeoJSON)
  GET  /api/neighborhoods/{nta_code}   — single NTA detail
  GET  /api/features/{nta_code}        — time series of features for an NTA
  GET  /api/model/info                 — latest model metadata and performance
  POST /api/ingest/{source}            — trigger data ingestion for a source
  POST /api/train                      — trigger model training
  POST /api/predict                    — generate predictions with current model
"""

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session
from src.db import get_db_dependency
from src.config import get_settings
import json
import structlog

logger = structlog.get_logger()

app = FastAPI(
    title="NYC Neighborhood Change Predictor",
    description=(
        "Predicts neighborhood-level gentrification risk across NYC "
        "by integrating MTA ridership, property sales, 311 complaints, "
        "building permits, and Census demographics."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Health ----

@app.get("/api/health")
def health(db: Session = Depends(get_db_dependency)):
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    counts = {}
    if db_ok:
        for table in ["neighborhoods", "mta_turnstile", "property_sales",
                       "complaints_311", "building_permits", "census_acs",
                       "nta_features", "predictions"]:
            try:
                r = db.execute(text(f"SELECT COUNT(*) FROM {table}"))
                counts[table] = r.scalar()
            except Exception:
                counts[table] = -1

    return {"status": "ok" if db_ok else "degraded", "database": db_ok, "row_counts": counts}


# ---- Predictions ----

@app.get("/api/predictions")
def list_predictions(
    borough: str = Query(None, description="Filter by borough name"),
    min_score: float = Query(0.0, ge=0, le=1),
    label: str = Query(None, description="LOW, MODERATE, HIGH, VERY_HIGH"),
    db: Session = Depends(get_db_dependency),
):
    query = """
        SELECT p.nta_code, n.nta_name, n.borough,
               p.gent_score, p.gent_label,
               p.price_change_pred, p.rent_change_pred,
               p.top_features, p.model_version, p.predicted_at
        FROM predictions p
        JOIN neighborhoods n ON p.nta_code = n.nta_code
        WHERE p.gent_score >= :min_score
    """
    params = {"min_score": min_score}

    if borough:
        query += " AND LOWER(n.borough) = LOWER(:borough)"
        params["borough"] = borough
    if label:
        query += " AND p.gent_label = :label"
        params["label"] = label.upper()

    query += " ORDER BY p.gent_score DESC"

    rows = db.execute(text(query), params).fetchall()
    return [
        {
            "nta_code": r.nta_code,
            "nta_name": r.nta_name,
            "borough": r.borough,
            "gent_score": r.gent_score,
            "gent_label": r.gent_label,
            "price_change_pred": r.price_change_pred,
            "rent_change_pred": r.rent_change_pred,
            "top_features": r.top_features,
            "model_version": r.model_version,
            "predicted_at": str(r.predicted_at),
        }
        for r in rows
    ]


@app.get("/api/predictions/{nta_code}")
def get_prediction(nta_code: str, db: Session = Depends(get_db_dependency)):
    row = db.execute(
        text("""
            SELECT p.*, n.nta_name, n.borough
            FROM predictions p
            JOIN neighborhoods n ON p.nta_code = n.nta_code
            WHERE p.nta_code = :nta
            ORDER BY p.predicted_at DESC LIMIT 1
        """),
        {"nta": nta_code},
    ).fetchone()

    if not row:
        raise HTTPException(404, f"No prediction found for NTA {nta_code}")

    # Also fetch latest features
    features = db.execute(
        text("""
            SELECT * FROM nta_features
            WHERE nta_code = :nta
            ORDER BY year DESC LIMIT 1
        """),
        {"nta": nta_code},
    ).fetchone()

    return {
        "nta_code": row.nta_code,
        "nta_name": row.nta_name,
        "borough": row.borough,
        "gent_score": row.gent_score,
        "gent_label": row.gent_label,
        "price_change_pred": row.price_change_pred,
        "rent_change_pred": row.rent_change_pred,
        "top_features": row.top_features,
        "model_version": row.model_version,
        "latest_features": {
            col: getattr(features, col)
            for col in [
                "year", "avg_weekly_entries", "median_sale_price",
                "complaint_density", "new_building_permits",
                "median_income", "median_rent", "pct_bachelors",
                "price_gap_to_neighbors",
            ]
        } if features else None,
    }


# ---- Neighborhoods GeoJSON ----

@app.get("/api/neighborhoods")
def list_neighborhoods_geojson(db: Session = Depends(get_db_dependency)):
    """Return all neighborhoods as GeoJSON with prediction scores."""
    rows = db.execute(
        text("""
            SELECT
                n.nta_code, n.nta_name, n.borough, n.area_sq_km,
                ST_AsGeoJSON(n.geom)::json AS geometry,
                p.gent_score, p.gent_label
            FROM neighborhoods n
            LEFT JOIN LATERAL (
                SELECT gent_score, gent_label
                FROM predictions
                WHERE nta_code = n.nta_code
                ORDER BY predicted_at DESC LIMIT 1
            ) p ON TRUE
            WHERE n.geom IS NOT NULL
        """)
    ).fetchall()

    features = []
    for r in rows:
        features.append({
            "type": "Feature",
            "geometry": r.geometry,
            "properties": {
                "nta_code": r.nta_code,
                "nta_name": r.nta_name,
                "borough": r.borough,
                "area_sq_km": r.area_sq_km,
                "gent_score": r.gent_score,
                "gent_label": r.gent_label,
            },
        })

    return {"type": "FeatureCollection", "features": features}


@app.get("/api/neighborhoods/{nta_code}")
def get_neighborhood(nta_code: str, db: Session = Depends(get_db_dependency)):
    row = db.execute(
        text("""
            SELECT nta_code, nta_name, borough, area_sq_km,
                   ST_AsGeoJSON(geom)::json AS geometry
            FROM neighborhoods WHERE nta_code = :nta
        """),
        {"nta": nta_code},
    ).fetchone()

    if not row:
        raise HTTPException(404, f"NTA {nta_code} not found")
    return dict(row._mapping)


# ---- Feature time series ----

@app.get("/api/features/{nta_code}")
def get_feature_timeseries(nta_code: str, db: Session = Depends(get_db_dependency)):
    rows = db.execute(
        text("SELECT * FROM nta_features WHERE nta_code = :nta ORDER BY year"),
        {"nta": nta_code},
    ).fetchall()

    if not rows:
        raise HTTPException(404, f"No features for NTA {nta_code}")

    return [
        {col: getattr(r, col) for col in r._fields}
        for r in rows
    ]


# ---- Model info ----

@app.get("/api/model/info")
def model_info(db: Session = Depends(get_db_dependency)):
    row = db.execute(
        text("SELECT * FROM model_runs ORDER BY trained_at DESC LIMIT 1")
    ).fetchone()

    if not row:
        return {"status": "no model trained yet"}

    return {
        "version": row.version,
        "trained_at": str(row.trained_at),
        "n_samples": row.n_samples,
        "metrics": {
            "auc_roc": row.auc_roc,
            "precision": row.precision_score,
            "recall": row.recall_score,
            "f1": row.f1_score,
        },
        "feature_importances": row.feature_importances,
    }


# ---- Pipeline triggers ----

@app.post("/api/ingest/{source}")
def trigger_ingestion(source: str):
    """Trigger data ingestion for a specific source."""
    from src.ingestion.complaints_311 import Complaints311Ingestor
    from src.ingestion.property_sales import PropertySalesIngestor
    from src.ingestion.building_permits import BuildingPermitsIngestor
    from src.ingestion.mta_turnstile import MTATurnstileIngestor
    from src.ingestion.census_acs import CensusACSIngestor

    ingestors = {
        "311": Complaints311Ingestor,
        "property_sales": PropertySalesIngestor,
        "permits": BuildingPermitsIngestor,
        "mta": MTATurnstileIngestor,
        "census": CensusACSIngestor,
    }

    if source not in ingestors:
        raise HTTPException(400, f"Unknown source: {source}. Valid: {list(ingestors.keys())}")

    ingestor = ingestors[source]()
    result = ingestor.run()
    return result


@app.post("/api/train")
def trigger_training():
    from src.model.predictor import train_model
    return train_model()


@app.post("/api/predict")
def trigger_prediction(target_year: int = 2025):
    from src.model.predictor import predict_all
    predictions = predict_all(target_year=target_year)
    return {"count": len(predictions), "target_year": target_year}
