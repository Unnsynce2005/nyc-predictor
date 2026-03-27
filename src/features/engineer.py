"""Feature engineering: transform raw data into ML-ready features per NTA per year.

This is the core analytical layer. Every feature is designed to capture a
specific dimension of neighborhood change:

TRANSIT signals   — ridership trends indicate foot traffic and desirability
PROPERTY signals  — price movements and sales volume reveal market pressure
311 signals       — complaint patterns shift as demographics change
DEVELOPMENT signals — permits are leading indicators (investment precedes change)
CENSUS signals    — demographic baselines and year-over-year shifts
SPATIAL signals   — neighbor effects capture gentrification's diffusion pattern

The spatial features are the most interesting technically: we model NTAs as
nodes in a graph where edges represent spatial adjacency (shared boundary).
A neighborhood whose price is significantly below its neighbors' average
is under "price pressure" — a strong gentrification predictor.
"""

from sqlalchemy import text
from src.db import get_db
import structlog

logger = structlog.get_logger()


def compute_features(year: int):
    """Compute all features for a given year and insert into nta_features."""
    logger.info("computing_features", year=year)

    with get_db() as db:
        # Get all residential NTAs
        ntas = db.execute(
            text("SELECT nta_code, area_sq_km FROM neighborhoods")
        ).fetchall()

        for nta_code, area_sq_km in ntas:
            area = max(area_sq_km or 0.01, 0.01)

            # ---- TRANSIT FEATURES ----
            transit = db.execute(
                text("""
                    SELECT
                        AVG(total_entries) AS avg_weekly_entries,
                        SUM(total_entries) AS year_entries
                    FROM mta_turnstile
                    WHERE nta_code = :nta
                      AND EXTRACT(YEAR FROM week_start) = :year
                """),
                {"nta": nta_code, "year": year},
            ).fetchone()

            prev_transit = db.execute(
                text("""
                    SELECT SUM(total_entries) AS prev_entries
                    FROM mta_turnstile
                    WHERE nta_code = :nta
                      AND EXTRACT(YEAR FROM week_start) = :prev_year
                """),
                {"nta": nta_code, "prev_year": year - 1},
            ).fetchone()

            avg_weekly_entries = float(transit.avg_weekly_entries or 0)
            curr_entries = float(transit.year_entries or 0)
            prev_entries = float(prev_transit.prev_entries or 0) if prev_transit else 0
            entry_yoy = (
                (curr_entries - prev_entries) / prev_entries
                if prev_entries > 0
                else 0.0
            )

            # ---- PROPERTY MARKET FEATURES ----
            prop = db.execute(
                text("""
                    SELECT
                        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sale_price)
                            AS median_price,
                        COUNT(*) AS volume,
                        COUNT(*) FILTER (WHERE year_built >= :year - 3)::FLOAT
                            / NULLIF(COUNT(*), 0) AS new_build_pct
                    FROM property_sales
                    WHERE nta_code = :nta
                      AND EXTRACT(YEAR FROM sale_date) = :year
                      AND sale_price > 10000
                """),
                {"nta": nta_code, "year": year},
            ).fetchone()

            prev_prop = db.execute(
                text("""
                    SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sale_price)
                        AS prev_median
                    FROM property_sales
                    WHERE nta_code = :nta
                      AND EXTRACT(YEAR FROM sale_date) = :prev_year
                      AND sale_price > 10000
                """),
                {"nta": nta_code, "prev_year": year - 1},
            ).fetchone()

            median_price = float(prop.median_price or 0)
            prev_median = float(prev_prop.prev_median or 0) if prev_prop else 0
            price_yoy = (
                (median_price - prev_median) / prev_median
                if prev_median > 0
                else 0.0
            )

            # ---- 311 COMPLAINT FEATURES ----
            complaints = db.execute(
                text("""
                    SELECT
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE complaint_type LIKE 'Noise%%')
                            AS noise_count
                    FROM complaints_311
                    WHERE nta_code = :nta
                      AND EXTRACT(YEAR FROM created_date) = :year
                """),
                {"nta": nta_code, "year": year},
            ).fetchone()

            prev_complaints = db.execute(
                text("""
                    SELECT COUNT(*) AS prev_total
                    FROM complaints_311
                    WHERE nta_code = :nta
                      AND EXTRACT(YEAR FROM created_date) = :prev_year
                """),
                {"nta": nta_code, "prev_year": year - 1},
            ).fetchone()

            complaint_total = int(complaints.total or 0)
            complaint_density = complaint_total / area
            noise_ratio = (
                int(complaints.noise_count or 0) / max(complaint_total, 1)
            )
            prev_complaint_total = int(prev_complaints.prev_total or 0) if prev_complaints else 0
            complaint_yoy = (
                (complaint_total - prev_complaint_total) / max(prev_complaint_total, 1)
                if prev_complaint_total > 0
                else 0.0
            )

            # ---- BUILDING PERMIT FEATURES ----
            permits = db.execute(
                text("""
                    SELECT
                        COUNT(*) FILTER (WHERE job_type = 'NB') AS new_bldg,
                        COUNT(*) FILTER (WHERE job_type = 'A1') AS major_alt,
                        COUNT(*) FILTER (WHERE job_type = 'DM') AS demolition,
                        COALESCE(SUM(estimated_cost), 0) AS total_cost
                    FROM building_permits
                    WHERE nta_code = :nta
                      AND EXTRACT(YEAR FROM filing_date) = :year
                """),
                {"nta": nta_code, "year": year},
            ).fetchone()

            # ---- CENSUS FEATURES ----
            census = db.execute(
                text("""
                    SELECT median_income, median_rent, pct_bachelors, pct_renter
                    FROM census_acs
                    WHERE nta_code = :nta AND year = :year
                """),
                {"nta": nta_code, "year": year},
            ).fetchone()

            prev_census = db.execute(
                text("""
                    SELECT median_income, median_rent, pct_bachelors
                    FROM census_acs
                    WHERE nta_code = :nta AND year = :prev_year
                """),
                {"nta": nta_code, "prev_year": year - 1},
            ).fetchone()

            c_income = int(census.median_income or 0) if census else 0
            c_rent = int(census.median_rent or 0) if census else 0
            c_bach = float(census.pct_bachelors or 0) if census else 0
            c_renter = float(census.pct_renter or 0) if census else 0

            p_income = int(prev_census.median_income or 0) if prev_census else 0
            p_rent = int(prev_census.median_rent or 0) if prev_census else 0
            p_bach = float(prev_census.pct_bachelors or 0) if prev_census else 0

            income_yoy = (c_income - p_income) / max(p_income, 1) if p_income else 0
            rent_yoy = (c_rent - p_rent) / max(p_rent, 1) if p_rent else 0
            edu_yoy = (c_bach - p_bach) if p_bach else 0

            # ---- SPATIAL FEATURES (neighbor effects) ----
            # Find NTAs that share a boundary (ST_Touches or ST_Intersects)
            neighbors = db.execute(
                text("""
                    SELECT
                        AVG(ps.median_price) AS neighbor_avg_price,
                        AVG(ps.permit_density) AS neighbor_permit_density
                    FROM (
                        SELECT
                            n2.nta_code,
                            (SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sale_price)
                             FROM property_sales
                             WHERE nta_code = n2.nta_code
                               AND EXTRACT(YEAR FROM sale_date) = :year
                               AND sale_price > 10000) AS median_price,
                            (SELECT COUNT(*)::FLOAT / NULLIF(n2.area_sq_km, 0)
                             FROM building_permits
                             WHERE nta_code = n2.nta_code
                               AND EXTRACT(YEAR FROM filing_date) = :year) AS permit_density
                        FROM neighborhoods n1
                        JOIN neighborhoods n2
                            ON ST_Intersects(n1.geom, n2.geom)
                            AND n1.nta_code != n2.nta_code
                        WHERE n1.nta_code = :nta
                    ) ps
                """),
                {"nta": nta_code, "year": year},
            ).fetchone()

            neighbor_avg_price = float(neighbors.neighbor_avg_price or 0) if neighbors else 0
            neighbor_permit_density = float(neighbors.neighbor_permit_density or 0) if neighbors else 0
            price_gap = median_price - neighbor_avg_price if neighbor_avg_price > 0 else 0

            # ---- INSERT FEATURES ----
            db.execute(
                text("""
                    INSERT INTO nta_features (
                        nta_code, year,
                        avg_weekly_entries, entry_yoy_change,
                        median_sale_price, price_yoy_change, sales_volume, new_build_pct,
                        complaint_density, noise_complaint_ratio, complaint_yoy_change,
                        new_building_permits, major_alteration_permits, demolition_permits,
                        total_estimated_cost,
                        median_income, income_yoy_change,
                        median_rent, rent_yoy_change,
                        pct_bachelors, education_yoy_change, pct_renter,
                        neighbor_avg_price, price_gap_to_neighbors, neighbor_permit_density
                    ) VALUES (
                        :nta_code, :year,
                        :avg_weekly_entries, :entry_yoy,
                        :median_price, :price_yoy, :volume, :new_build_pct,
                        :complaint_density, :noise_ratio, :complaint_yoy,
                        :new_bldg, :major_alt, :demolition, :total_cost,
                        :income, :income_yoy,
                        :rent, :rent_yoy,
                        :bach, :edu_yoy, :renter,
                        :neighbor_avg_price, :price_gap, :neighbor_permit_density
                    )
                    ON CONFLICT (nta_code, year) DO UPDATE SET
                        avg_weekly_entries = EXCLUDED.avg_weekly_entries,
                        entry_yoy_change = EXCLUDED.entry_yoy_change,
                        median_sale_price = EXCLUDED.median_sale_price,
                        price_yoy_change = EXCLUDED.price_yoy_change,
                        sales_volume = EXCLUDED.sales_volume,
                        new_build_pct = EXCLUDED.new_build_pct,
                        complaint_density = EXCLUDED.complaint_density,
                        noise_complaint_ratio = EXCLUDED.noise_complaint_ratio,
                        complaint_yoy_change = EXCLUDED.complaint_yoy_change,
                        new_building_permits = EXCLUDED.new_building_permits,
                        major_alteration_permits = EXCLUDED.major_alteration_permits,
                        demolition_permits = EXCLUDED.demolition_permits,
                        total_estimated_cost = EXCLUDED.total_estimated_cost,
                        median_income = EXCLUDED.median_income,
                        income_yoy_change = EXCLUDED.income_yoy_change,
                        median_rent = EXCLUDED.median_rent,
                        rent_yoy_change = EXCLUDED.rent_yoy_change,
                        pct_bachelors = EXCLUDED.pct_bachelors,
                        education_yoy_change = EXCLUDED.education_yoy_change,
                        pct_renter = EXCLUDED.pct_renter,
                        neighbor_avg_price = EXCLUDED.neighbor_avg_price,
                        price_gap_to_neighbors = EXCLUDED.price_gap_to_neighbors,
                        neighbor_permit_density = EXCLUDED.neighbor_permit_density,
                        computed_at = NOW()
                """),
                {
                    "nta_code": nta_code, "year": year,
                    "avg_weekly_entries": round(avg_weekly_entries, 2),
                    "entry_yoy": round(entry_yoy, 4),
                    "median_price": round(median_price, 2),
                    "price_yoy": round(price_yoy, 4),
                    "volume": int(prop.volume or 0),
                    "new_build_pct": round(float(prop.new_build_pct or 0), 4),
                    "complaint_density": round(complaint_density, 2),
                    "noise_ratio": round(noise_ratio, 4),
                    "complaint_yoy": round(complaint_yoy, 4),
                    "new_bldg": int(permits.new_bldg or 0),
                    "major_alt": int(permits.major_alt or 0),
                    "demolition": int(permits.demolition or 0),
                    "total_cost": int(permits.total_cost or 0),
                    "income": c_income, "income_yoy": round(income_yoy, 4),
                    "rent": c_rent, "rent_yoy": round(rent_yoy, 4),
                    "bach": round(c_bach, 4), "edu_yoy": round(edu_yoy, 4),
                    "renter": round(c_renter, 4),
                    "neighbor_avg_price": round(neighbor_avg_price, 2),
                    "price_gap": round(price_gap, 2),
                    "neighbor_permit_density": round(neighbor_permit_density, 2),
                },
            )

        logger.info("features_computed", year=year, ntas=len(ntas))


def compute_all_features(start_year: int = 2016, end_year: int = 2023):
    """Compute features for all available years.
    Starts at 2016 because YoY features need the previous year's data.
    """
    for year in range(start_year, end_year + 1):
        compute_features(year)
