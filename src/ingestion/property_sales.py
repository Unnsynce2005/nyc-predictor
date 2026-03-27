"""Ingest NYC property sales from DOF Annualized Calendar Sales."""

from sqlalchemy import text
from src.ingestion.base import BaseIngestor
from src.db import get_db
import structlog

logger = structlog.get_logger()


def clean_int(val):
    try:
        return int(float(str(val).replace(",", "")))
    except (ValueError, TypeError):
        return 0


class PropertySalesIngestor(BaseIngestor):
    SOURCE_NAME = "property_sales"

    def ingest(self, start_year: int = 2015, end_year: int = 2024):
        base = "https://data.cityofnewyork.us/resource"
        dataset = "w2pb-icbu"

        for year in range(start_year, end_year + 1):
            params = {
                "$where": (
                    f"sale_date >= '{year}-01-01T00:00:00' "
                    f"AND sale_date < '{year + 1}-01-01T00:00:00' "
                    f"AND sale_price > '10000' "
                    f"AND residential_units > '0' "
                    f"AND latitude IS NOT NULL"
                ),
                "$select": (
                    "borough,neighborhood,building_class_at_time_of,"
                    "address,sale_price,sale_date,residential_units,"
                    "commercial_units,total_units,land_square_feet,"
                    "gross_square_feet,year_built,latitude,longitude,nta"
                ),
                "$limit": 50000,
            }

            rows = self._socrata_fetch(base, dataset, params)
            logger.info("fetched_property_sales", year=year, count=len(rows))

            if rows:
                self._bulk_insert(rows)

    def _bulk_insert(self, rows: list[dict]):
        with get_db() as db:
            for i in range(0, len(rows), self.BATCH_SIZE):
                batch = rows[i : i + self.BATCH_SIZE]
                values = []
                for r in batch:
                    price = clean_int(r.get("sale_price", 0))
                    if price < 10000:
                        continue

                    try:
                        lat = float(r["latitude"])
                        lon = float(r["longitude"])
                    except (ValueError, TypeError, KeyError):
                        continue

                    values.append({
                        "borough_code": clean_int(r.get("borough", 0)),
                        "neighborhood": r.get("neighborhood", "")[:128],
                        "building_class": r.get("building_class_at_time_of", "")[:4],
                        "address": r.get("address", "")[:256],
                        "sale_price": price,
                        "sale_date": r.get("sale_date", "")[:10],
                        "residential_units": clean_int(r.get("residential_units", 0)),
                        "commercial_units": clean_int(r.get("commercial_units", 0)),
                        "total_units": clean_int(r.get("total_units", 0)),
                        "land_sqft": clean_int(r.get("land_square_feet", 0)),
                        "gross_sqft": clean_int(r.get("gross_square_feet", 0)),
                        "year_built": clean_int(r.get("year_built", 0)),
                        "lat": lat,
                        "lon": lon,
                        "nta_code": r.get("nta", "")[:6] or None,
                    })

                if values:
                    db.execute(
                        text("""
                            INSERT INTO property_sales
                                (borough_code, neighborhood, building_class, address,
                                 sale_price, sale_date, residential_units, commercial_units,
                                 total_units, land_sqft, gross_sqft, year_built, geom, nta_code)
                            VALUES
                                (:borough_code, :neighborhood, :building_class, :address,
                                 :sale_price, :sale_date, :residential_units, :commercial_units,
                                 :total_units, :land_sqft, :gross_sqft, :year_built,
                                 ST_SetSRID(ST_MakePoint(:lon, :lat), 4326), :nta_code)
                        """),
                        values,
                    )
                    self.rows_ingested += len(values)

            db.execute(text("""
                UPDATE property_sales p
                SET nta_code = n.nta_code
                FROM neighborhoods n
                WHERE p.nta_code IS NULL
                  AND ST_Within(p.geom, n.geom)
            """))
