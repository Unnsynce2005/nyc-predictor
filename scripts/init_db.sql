-- Enable PostGIS
CREATE EXTENSION IF NOT EXISTS postgis;

-- ============================================================
-- REFERENCE: NYC Neighborhood Tabulation Areas (NTAs)
-- The fundamental spatial unit for prediction.
-- ============================================================
CREATE TABLE neighborhoods (
    nta_code        VARCHAR(6) PRIMARY KEY,
    nta_name        VARCHAR(128) NOT NULL,
    borough         VARCHAR(20) NOT NULL,
    geom            GEOMETRY(MultiPolygon, 4326),
    area_sq_km      DOUBLE PRECISION,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_neighborhoods_geom ON neighborhoods USING GIST (geom);
CREATE INDEX idx_neighborhoods_borough ON neighborhoods (borough);

-- ============================================================
-- RAW DATA: MTA Subway Turnstile Counts
-- Weekly entry/exit totals aggregated to station level.
-- ============================================================
CREATE TABLE mta_turnstile (
    id              BIGSERIAL PRIMARY KEY,
    station_name    VARCHAR(128) NOT NULL,
    line_names      VARCHAR(32),
    week_start      DATE NOT NULL,
    total_entries   BIGINT NOT NULL,
    total_exits     BIGINT NOT NULL,
    geom            GEOMETRY(Point, 4326),
    nta_code        VARCHAR(6) REFERENCES neighborhoods(nta_code),
    ingested_at     TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(station_name, line_names, week_start)
);

CREATE INDEX idx_mta_geom ON mta_turnstile USING GIST (geom);
CREATE INDEX idx_mta_nta ON mta_turnstile (nta_code, week_start);

-- ============================================================
-- RAW DATA: NYC Property Sales (DOF Rolling Sales)
-- Individual property transactions.
-- ============================================================
CREATE TABLE property_sales (
    id              BIGSERIAL PRIMARY KEY,
    borough_code    SMALLINT NOT NULL,
    neighborhood    VARCHAR(128),
    building_class  VARCHAR(4),
    address         VARCHAR(256),
    sale_price      BIGINT,
    sale_date       DATE,
    residential_units  INT,
    commercial_units   INT,
    total_units     INT,
    land_sqft       BIGINT,
    gross_sqft      BIGINT,
    year_built      SMALLINT,
    geom            GEOMETRY(Point, 4326),
    nta_code        VARCHAR(6) REFERENCES neighborhoods(nta_code),
    ingested_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_sales_nta ON property_sales (nta_code, sale_date);
CREATE INDEX idx_sales_date ON property_sales (sale_date);
CREATE INDEX idx_sales_geom ON property_sales USING GIST (geom);

-- ============================================================
-- RAW DATA: 311 Service Requests
-- Noise, quality-of-life, infrastructure complaints.
-- ============================================================
CREATE TABLE complaints_311 (
    id              BIGSERIAL PRIMARY KEY,
    unique_key      VARCHAR(32) UNIQUE NOT NULL,
    created_date    TIMESTAMPTZ NOT NULL,
    complaint_type  VARCHAR(128) NOT NULL,
    descriptor      VARCHAR(256),
    status          VARCHAR(32),
    borough         VARCHAR(20),
    geom            GEOMETRY(Point, 4326),
    nta_code        VARCHAR(6) REFERENCES neighborhoods(nta_code),
    ingested_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_311_nta ON complaints_311 (nta_code, created_date);
CREATE INDEX idx_311_type ON complaints_311 (complaint_type);
CREATE INDEX idx_311_geom ON complaints_311 USING GIST (geom);

-- ============================================================
-- RAW DATA: DOB Building Permits
-- New construction and renovation permits.
-- ============================================================
CREATE TABLE building_permits (
    id              BIGSERIAL PRIMARY KEY,
    job_number      VARCHAR(32) UNIQUE NOT NULL,
    job_type        VARCHAR(4),          -- NB=new building, A1=major alteration, DM=demolition
    filing_date     DATE,
    permit_type     VARCHAR(4),
    residential     BOOLEAN DEFAULT FALSE,
    estimated_cost  BIGINT,
    borough         VARCHAR(20),
    geom            GEOMETRY(Point, 4326),
    nta_code        VARCHAR(6) REFERENCES neighborhoods(nta_code),
    ingested_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_permits_nta ON building_permits (nta_code, filing_date);
CREATE INDEX idx_permits_type ON building_permits (job_type);
CREATE INDEX idx_permits_geom ON building_permits USING GIST (geom);

-- ============================================================
-- RAW DATA: Census ACS 5-Year Estimates
-- Demographic and economic indicators per tract, mapped to NTA.
-- ============================================================
CREATE TABLE census_acs (
    id              BIGSERIAL PRIMARY KEY,
    nta_code        VARCHAR(6) REFERENCES neighborhoods(nta_code),
    year            SMALLINT NOT NULL,
    total_pop       INT,
    median_income   INT,
    median_rent     INT,
    pct_bachelors   DOUBLE PRECISION,    -- % with bachelor's or higher
    pct_white       DOUBLE PRECISION,
    pct_poverty     DOUBLE PRECISION,
    median_age      DOUBLE PRECISION,
    pct_renter      DOUBLE PRECISION,    -- % renter-occupied housing
    ingested_at     TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(nta_code, year)
);

-- ============================================================
-- FEATURES: Engineered features per NTA per time window
-- One row per (nta, year) — the ML model's input.
-- ============================================================
CREATE TABLE nta_features (
    id                      BIGSERIAL PRIMARY KEY,
    nta_code                VARCHAR(6) REFERENCES neighborhoods(nta_code),
    year                    SMALLINT NOT NULL,

    -- Transit signals
    avg_weekly_entries      DOUBLE PRECISION,
    entry_yoy_change        DOUBLE PRECISION,   -- year-over-year % change

    -- Property market signals
    median_sale_price       DOUBLE PRECISION,
    price_yoy_change        DOUBLE PRECISION,
    sales_volume            INT,
    new_build_pct           DOUBLE PRECISION,    -- % sales that are new construction

    -- 311 signals
    complaint_density       DOUBLE PRECISION,    -- complaints per sq km
    noise_complaint_ratio   DOUBLE PRECISION,    -- noise complaints / total
    complaint_yoy_change    DOUBLE PRECISION,

    -- Development signals
    new_building_permits    INT,
    major_alteration_permits INT,
    demolition_permits      INT,
    total_estimated_cost    BIGINT,

    -- Census / demographic signals
    median_income           INT,
    income_yoy_change       DOUBLE PRECISION,
    median_rent             INT,
    rent_yoy_change         DOUBLE PRECISION,
    pct_bachelors           DOUBLE PRECISION,
    education_yoy_change    DOUBLE PRECISION,
    pct_renter              DOUBLE PRECISION,

    -- Spatial signals (computed from neighbors)
    neighbor_avg_price      DOUBLE PRECISION,    -- avg median price of adjacent NTAs
    price_gap_to_neighbors  DOUBLE PRECISION,    -- own price - neighbor avg (negative = undervalued)
    neighbor_permit_density DOUBLE PRECISION,

    computed_at             TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(nta_code, year)
);

CREATE INDEX idx_features_nta_year ON nta_features (nta_code, year);

-- ============================================================
-- MODEL: Predictions and gentrification scores
-- ============================================================
CREATE TABLE predictions (
    id                  BIGSERIAL PRIMARY KEY,
    nta_code            VARCHAR(6) REFERENCES neighborhoods(nta_code),
    target_year         SMALLINT NOT NULL,        -- the year being predicted
    gent_score          DOUBLE PRECISION NOT NULL, -- 0.0 to 1.0 probability
    gent_label          VARCHAR(20) NOT NULL,      -- LOW / MODERATE / HIGH / VERY_HIGH
    price_change_pred   DOUBLE PRECISION,          -- predicted YoY median price change %
    rent_change_pred    DOUBLE PRECISION,
    top_features        JSONB,                     -- SHAP or feature importance breakdown
    model_version       VARCHAR(32) NOT NULL,
    predicted_at        TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(nta_code, target_year, model_version)
);

CREATE INDEX idx_predictions_nta ON predictions (nta_code, target_year);
CREATE INDEX idx_predictions_score ON predictions (gent_score DESC);

-- ============================================================
-- MODEL: Training run metadata
-- ============================================================
CREATE TABLE model_runs (
    id              SERIAL PRIMARY KEY,
    version         VARCHAR(32) UNIQUE NOT NULL,
    trained_at      TIMESTAMPTZ DEFAULT NOW(),
    feature_years   VARCHAR(64),            -- e.g. "2015-2022"
    target_year     SMALLINT,
    n_samples       INT,
    auc_roc         DOUBLE PRECISION,
    precision_score DOUBLE PRECISION,
    recall_score    DOUBLE PRECISION,
    f1_score        DOUBLE PRECISION,
    hyperparams     JSONB,
    feature_importances JSONB
);

-- ============================================================
-- INGESTION: Job tracking (lightweight, replaces external queue)
-- ============================================================
CREATE TABLE ingestion_jobs (
    id              BIGSERIAL PRIMARY KEY,
    source          VARCHAR(32) NOT NULL,   -- mta, property_sales, 311, permits, census
    status          VARCHAR(16) NOT NULL DEFAULT 'PENDING',  -- PENDING, RUNNING, COMPLETED, FAILED
    started_at      TIMESTAMPTZ,
    completed_at    TIMESTAMPTZ,
    rows_ingested   INT DEFAULT 0,
    error_message   TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_jobs_status ON ingestion_jobs (status, source);
