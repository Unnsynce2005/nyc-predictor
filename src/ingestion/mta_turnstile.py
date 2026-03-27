"""Ingest MTA ridership data from OMNY/tap data (data.ny.gov).

The old turnstile text files are no longer published.
MTA now provides ridership via NY State Open Data (dataset wujg-7c2s).
"""

from collections import defaultdict
from datetime import datetime
from sqlalchemy import text
from src.ingestion.base import BaseIngestor
from src.db import get_db
import structlog

logger = structlog.get_logger()


class MTATurnstileIngestor(BaseIngestor):
    SOURCE_NAME = "mta"

    def ingest(self, start_year: int = 2020, end_year: int = 2024):
        base = "https://data.ny.gov/resource"
        dataset = "wujg-7c2s"

        for year in range(start_year, end_year + 1):
            for month in range(1, 13):
                end_month = month + 1
                end_yr = year
                if end_month > 12:
                    end_month = 1
                    end_yr = year + 1

                params = {
                    "$where": (
                        f"transit_timestamp >= '{year}-{month:02d}-01T00:00:00' "
                        f"AND transit_timestamp < '{end_yr}-{end_month:02d}-01T00:00:00' "
                        f"AND transit_mode = 'subway' "
                        f"AND latitude IS NOT NULL"
                    ),
                    "$select": (
                        "station_complex,borough,transit_timestamp,"
                        "ridership,latitude,longitude"
                    ),
                    "$limit": 50000,
                }

                try:
                    rows = self._socrata_fetch(base, dataset, params)
                except Exception as e:
                    logger.warning("mta_fetch_error", year=year, month=month, error=str(e)[:100])
                    continue

                if rows:
                    self._aggregate_and_insert(rows, year, month)
                    logger.info("mta_month_ingested", year=year, month=month, raw_rows=len(rows))

    def _aggregate_and_insert(self, rows, year, month):
        """Aggregate daily ridership to station-week level."""
        station_data = defaultdict(lambda: {"entries": 0, "lat": None, "lon": None})

        for r in rows:
            station = r.get("station_complex", "")
            if not station:
                continue

            try:
                ridership = int(float(r.get("ridership", 0)))
                lat = float(r.get("latitude", 0))
                lon = float(r.get("longitude", 0))
            except (ValueError, TypeError):
                continue

            ts = r.get("transit_timestamp", "")[:10]
            try:
                dt = datetime.strptime(ts, "%Y-%m-%d")
                week_key = dt.strftime("%Y-W%W")
            except ValueError:
                continue

            key = f"{station}|{week_key}"
            station_data[key]["entries"] += ridership
            if station_data[key]["lat"] is None:
                station_data[key]["lat"] = lat
                station_data[key]["lon"] = lon

        with get_db() as db:
            for key, data in station_data.items():
                station, week_key = key.split("|", 1)
                if data["lat"] is None or data["lat"] == 0:
                    continue

                try:
                    yr, wk = week_key.split("-W")
                    week_start = datetime.strptime(f"{yr}-W{wk}-1", "%Y-W%W-%w").strftime("%Y-%m-%d")
                except ValueError:
                    week_start = f"{year}-{month:02d}-01"

                db.execute(
                    text("""
                        INSERT INTO mta_turnstile
                            (station_name, line_names, week_start,
                             total_entries, total_exits, geom)
                        VALUES
                            (:station, '', :week_start,
                             :entries, 0,
                             ST_SetSRID(ST_MakePoint(:lon, :lat), 4326))
                        ON CONFLICT (station_name, line_names, week_start) DO UPDATE
                        SET total_entries = EXCLUDED.total_entries
                    """),
                    {
                        "station": station[:128],
                        "week_start": week_start,
                        "entries": data["entries"],
                        "lat": data["lat"],
                        "lon": data["lon"],
                    },
                )
                self.rows_ingested += 1

            db.execute(text("""
                UPDATE mta_turnstile m
                SET nta_code = n.nta_code
                FROM neighborhoods n
                WHERE m.nta_code IS NULL
                  AND ST_Within(m.geom, n.geom)
            """))
