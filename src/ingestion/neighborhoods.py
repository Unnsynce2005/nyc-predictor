"""Load NYC Neighborhood Tabulation Areas (NTAs) boundaries."""

from sqlalchemy import text
from src.db import get_db
import httpx
import json
import structlog

logger = structlog.get_logger()

NTA_URL = "https://data.cityofnewyork.us/resource/9nt8-h7nd.geojson?$limit=500"


def load_neighborhoods():
    logger.info("loading_neighborhoods")

    client = httpx.Client(timeout=120.0, follow_redirects=True)
    resp = client.get(NTA_URL)
    resp.raise_for_status()
    geojson = resp.json()
    client.close()

    features = geojson.get("features", [])
    logger.info("nta_features_fetched", count=len(features))

    inserted = 0
    with get_db() as db:
        for feature in features:
            props = feature.get("properties", {})
            geom = feature.get("geometry")

            nta_code = props.get("nta2020", "")
            nta_name = props.get("ntaname", "")
            borough = props.get("boroname", "")
            nta_type = props.get("ntatype", "")

            if not nta_code or not geom:
                continue

            # Skip non-residential NTAs (parks, airports, cemeteries)
            if nta_type and nta_type != "0":
                continue

            geom_str = json.dumps(geom)

            db.execute(
                text("""
                    INSERT INTO neighborhoods (nta_code, nta_name, borough, geom, area_sq_km)
                    VALUES (
                        :nta_code, :nta_name, :borough,
                        ST_Multi(ST_SetSRID(ST_GeomFromGeoJSON(:geom), 4326)),
                        ST_Area(ST_Transform(
                            ST_SetSRID(ST_GeomFromGeoJSON(:geom), 4326), 32618
                        )) / 1e6
                    )
                    ON CONFLICT (nta_code) DO UPDATE SET
                        nta_name = EXCLUDED.nta_name,
                        borough = EXCLUDED.borough,
                        geom = EXCLUDED.geom,
                        area_sq_km = EXCLUDED.area_sq_km
                """),
                {
                    "nta_code": nta_code[:6],
                    "nta_name": nta_name[:128],
                    "borough": borough[:20],
                    "geom": geom_str,
                },
            )
            inserted += 1

    logger.info("neighborhoods_loaded", count=inserted)
    return inserted
