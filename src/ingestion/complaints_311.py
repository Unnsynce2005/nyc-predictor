"""Ingest 311 Service Request data from NYC Open Data.

Source: https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-Present/erm2-nwe9
Fields used: unique_key, created_date, complaint_type, descriptor, status,
             borough, latitude, longitude
"""

from sqlalchemy import text
from src.ingestion.base import BaseIngestor
from src.config import get_settings
from src.db import get_db
import structlog

logger = structlog.get_logger()


class Complaints311Ingestor(BaseIngestor):
    SOURCE_NAME = "311"

    # Complaint types that signal neighborhood change
    SIGNAL_TYPES = [
        "Noise - Residential",
        "Noise - Commercial",
        "Noise - Street/Sidewalk",
        "Illegal Parking",
        "Street Condition",
        "HEAT/HOT WATER",
        "PLUMBING",
        "PAINT/PLASTER",
        "Blocked Driveway",
        "Derelict Vehicle",
        "Rodent",
        "Sanitation Condition",
        "Building/Use",
        "General Construction/Plumbing",
        "Noise",
        "New Tree Request",
        "Street Light Condition",
    ]

    def ingest(self, start_year: int = 2015, end_year: int = 2024):
        settings = get_settings()

        type_filter = " OR ".join(
            f"complaint_type='{t}'" for t in self.SIGNAL_TYPES
        )

        for year in range(start_year, end_year + 1):
            params = {
                "$where": (
                    f"created_date >= '{year}-01-01T00:00:00' "
                    f"AND created_date < '{year + 1}-01-01T00:00:00' "
                    f"AND ({type_filter}) "
                    f"AND latitude IS NOT NULL"
                ),
                "$select": (
                    "unique_key,created_date,complaint_type,descriptor,"
                    "status,borough,latitude,longitude"
                ),
                "$limit": 50000,
            }

            rows = self._socrata_fetch(
                settings.socrata_base, settings.dataset_311, params
            )
            logger.info("fetched_311", year=year, count=len(rows))

            if rows:
                self._bulk_insert(rows)

    def _bulk_insert(self, rows: list[dict]):
        with get_db() as db:
            for i in range(0, len(rows), self.BATCH_SIZE):
                batch = rows[i : i + self.BATCH_SIZE]
                values = []
                for r in batch:
                    lat = r.get("latitude")
                    lon = r.get("longitude")
                    if not lat or not lon:
                        continue
                    values.append({
                        "unique_key": r["unique_key"],
                        "created_date": r["created_date"],
                        "complaint_type": r["complaint_type"],
                        "descriptor": r.get("descriptor", ""),
                        "status": r.get("status", ""),
                        "borough": r.get("borough", ""),
                        "lat": float(lat),
                        "lon": float(lon),
                    })

                if values:
                    db.execute(
                        text("""
                            INSERT INTO complaints_311
                                (unique_key, created_date, complaint_type, descriptor,
                                 status, borough, geom)
                            VALUES
                                (:unique_key, :created_date, :complaint_type, :descriptor,
                                 :status, :borough, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326))
                            ON CONFLICT (unique_key) DO NOTHING
                        """),
                        values,
                    )
                    self.rows_ingested += len(values)

            # Spatial join to assign NTA codes
            db.execute(text("""
                UPDATE complaints_311 c
                SET nta_code = n.nta_code
                FROM neighborhoods n
                WHERE c.nta_code IS NULL
                  AND ST_Within(c.geom, n.geom)
            """))
