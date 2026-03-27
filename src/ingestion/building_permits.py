"""Ingest DOB building permits (Job Application Filings)."""

from datetime import datetime
from sqlalchemy import text
from src.ingestion.base import BaseIngestor
from src.db import get_db
import structlog

logger = structlog.get_logger()


def parse_date(val):
    """Parse MM/DD/YYYY date strings from DOB data."""
    if not val:
        return None
    try:
        # Handle "MM/DD/YYYY" or "MM/DD/YYYY HH:MM:SS"
        clean = val.strip().split(" ")[0]
        dt = datetime.strptime(clean, "%m/%d/%Y")
        return dt.strftime("%Y-%m-%d")
    except (ValueError, AttributeError):
        return None


def clean_cost(val):
    """Parse '$1,234.00' style cost strings."""
    if not val:
        return 0
    try:
        return int(float(str(val).replace("$", "").replace(",", "")))
    except (ValueError, TypeError):
        return 0


class BuildingPermitsIngestor(BaseIngestor):
    SOURCE_NAME = "permits"

    def ingest(self, start_year: int = 2015, end_year: int = 2024):
        base = "https://data.cityofnewyork.us/resource"
        dataset = "ic3t-wcy2"

        # Pull all NB/A1/DM permits with coordinates, filter by year in Python
        for job_type in ["NB", "A1", "DM"]:
            offset = 0
            total = 0
            while True:
                params = {
                    "$where": (
                        f"job_type='{job_type}' "
                        f"AND gis_latitude IS NOT NULL"
                    ),
                    "$select": (
                        "job__,job_type,pre__filing_date,"
                        "initial_cost,borough,"
                        "proposed_dwelling_units,"
                        "gis_latitude,gis_longitude"
                    ),
                    "$limit": 50000,
                    "$offset": offset,
                }

                rows = self._socrata_fetch(base, dataset, params)
                if not rows:
                    break

                # Filter by year in Python
                filtered = []
                for r in rows:
                    parsed = parse_date(r.get("pre__filing_date", ""))
                    if parsed:
                        year = int(parsed[:4])
                        if start_year <= year <= end_year:
                            r["_parsed_date"] = parsed
                            filtered.append(r)

                if filtered:
                    self._bulk_insert(filtered)
                    total += len(filtered)

                logger.info("fetched_permits", job_type=job_type, batch=len(rows), kept=len(filtered))

                if len(rows) < 50000:
                    break
                offset += len(rows)

            logger.info("permits_type_done", job_type=job_type, total=total)

    def _bulk_insert(self, rows: list[dict]):
        with get_db() as db:
            for i in range(0, len(rows), self.BATCH_SIZE):
                batch = rows[i : i + self.BATCH_SIZE]
                values = []
                for r in batch:
                    try:
                        lat = float(r["gis_latitude"])
                        lon = float(r["gis_longitude"])
                    except (ValueError, TypeError, KeyError):
                        continue

                    job_num = r.get("job__", "")
                    if not job_num:
                        continue

                    cost = clean_cost(r.get("initial_cost", 0))
                    dwelling = 0
                    try:
                        dwelling = int(float(r.get("proposed_dwelling_units", 0) or 0))
                    except (ValueError, TypeError):
                        pass

                    values.append({
                        "job_number": str(job_num)[:32],
                        "job_type": r.get("job_type", "")[:4],
                        "filing_date": r.get("_parsed_date", ""),
                        "permit_type": "",
                        "residential": dwelling > 0,
                        "estimated_cost": cost,
                        "borough": r.get("borough", "")[:20],
                        "lat": lat,
                        "lon": lon,
                    })

                if values:
                    db.execute(
                        text("""
                            INSERT INTO building_permits
                                (job_number, job_type, filing_date, permit_type,
                                 residential, estimated_cost, borough, geom)
                            VALUES
                                (:job_number, :job_type, :filing_date, :permit_type,
                                 :residential, :estimated_cost, :borough,
                                 ST_SetSRID(ST_MakePoint(:lon, :lat), 4326))
                            ON CONFLICT (job_number) DO NOTHING
                        """),
                        values,
                    )
                    self.rows_ingested += len(values)

            db.execute(text("""
                UPDATE building_permits p
                SET nta_code = n.nta_code
                FROM neighborhoods n
                WHERE p.nta_code IS NULL
                  AND ST_Within(p.geom, n.geom)
            """))
