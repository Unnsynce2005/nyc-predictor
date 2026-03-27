#!/usr/bin/env python3
"""CLI runner for the NYC Neighborhood Change Predictor pipeline.

Usage:
    python -m scripts.run_pipeline --step all        # Run everything
    python -m scripts.run_pipeline --step load_nta   # Load NTA boundaries only
    python -m scripts.run_pipeline --step ingest      # Run all ingestors
    python -m scripts.run_pipeline --step features    # Compute features
    python -m scripts.run_pipeline --step train       # Train model
    python -m scripts.run_pipeline --step predict     # Generate predictions
"""

import argparse
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import structlog
structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
)
logger = structlog.get_logger()


def load_neighborhoods():
    logger.info("=== Loading NTA boundaries ===")
    from src.ingestion.neighborhoods import load_neighborhoods as _load
    count = _load()
    logger.info("neighborhoods_done", count=count)


def run_ingestors():
    logger.info("=== Running data ingestors ===")
    from src.ingestion.complaints_311 import Complaints311Ingestor
    from src.ingestion.property_sales import PropertySalesIngestor
    from src.ingestion.building_permits import BuildingPermitsIngestor
    from src.ingestion.mta_turnstile import MTATurnstileIngestor
    from src.ingestion.census_acs import CensusACSIngestor

    ingestors = [
        Complaints311Ingestor(),
        PropertySalesIngestor(),
        BuildingPermitsIngestor(),
        MTATurnstileIngestor(),
        CensusACSIngestor(),
    ]

    for ing in ingestors:
        result = ing.run()
        logger.info("ingestor_done", source=ing.SOURCE_NAME, **result)


def compute_features():
    logger.info("=== Computing features ===")
    from src.features.engineer import compute_all_features
    compute_all_features()
    logger.info("features_done")


def train():
    logger.info("=== Training model ===")
    from src.model.predictor import train_model
    result = train_model()
    logger.info("training_done", **{k: v for k, v in result.items() if k != "feature_importances"})


def predict():
    logger.info("=== Generating predictions ===")
    from src.model.predictor import predict_all
    preds = predict_all()
    logger.info("prediction_done", count=len(preds))

    # Print top 10
    top = sorted(preds, key=lambda p: p["gent_score"], reverse=True)[:10]
    logger.info("=== TOP 10 GENTRIFICATION RISK ===")
    for i, p in enumerate(top, 1):
        logger.info(
            f"#{i}",
            nta=p["nta_code"],
            score=f"{p['gent_score']:.3f}",
            label=p["gent_label"],
        )


def run_all():
    load_neighborhoods()
    run_ingestors()
    compute_features()
    train()
    predict()
    logger.info("=== PIPELINE COMPLETE ===")


def main():
    parser = argparse.ArgumentParser(description="NYC Neighborhood Change Predictor Pipeline")
    parser.add_argument(
        "--step",
        choices=["all", "load_nta", "ingest", "features", "train", "predict"],
        default="all",
        help="Which pipeline step to run",
    )
    args = parser.parse_args()

    steps = {
        "all": run_all,
        "load_nta": load_neighborhoods,
        "ingest": run_ingestors,
        "features": compute_features,
        "train": train,
        "predict": predict,
    }
    steps[args.step]()


if __name__ == "__main__":
    main()
