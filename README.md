# NYC Neighborhood Change Predictor

A data platform that predicts neighborhood-level gentrification risk across New York City by integrating five public data sources — MTA subway ridership, property sales, 311 complaints, building permits, and Census demographics — into a spatial machine learning model.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          DATA SOURCES                                       │
│                                                                             │
│   MTA Turnstile    Property Sales    311 Complaints    DOB Permits    Census │
│   (ridership)      (DOF rolling)     (service req.)   (new/alter)    (ACS)  │
└──────┬──────────────────┬──────────────────┬──────────────┬──────────┬──────┘
       │                  │                  │              │          │
       ▼                  ▼                  ▼              ▼          ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       INGESTION LAYER                                       │
│                                                                             │
│   • Socrata API pagination      • Batch upsert (5000 rows)                  │
│   • MTA CSV parsing             • Spatial join to NTA boundaries            │
│   • Census tract aggregation    • Job tracking (audit trail)                │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   POSTGIS SPATIAL DATABASE                                   │
│                                                                             │
│   neighborhoods ──┬── mta_turnstile      Spatial indexes (GIST)             │
│   (NTA boundaries)├── property_sales     FK relationships                   │
│                   ├── complaints_311     Point-in-polygon joins              │
│                   ├── building_permits   Neighbor adjacency (ST_Intersects)  │
│                   └── census_acs                                            │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FEATURE ENGINEERING                                       │
│                                                                             │
│   Temporal signals          Spatial signals           Demographic signals    │
│   • YoY price change        • Neighbor avg price      • Income YoY change   │
│   • Ridership trend         • Price gap to neighbors   • Education shift     │
│   • Complaint density shift • Neighbor permit density  • Renter %            │
│   • Permit acceleration                                                     │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     ML PREDICTION                                           │
│                                                                             │
│   XGBoost classifier (200 trees, depth 4)                                   │
│   Target: neighborhood gentrifies within 2 years (price ↑15% AND edu ↑3pp) │
│   5-fold stratified CV  •  SHAP feature explanations  •  Model versioning   │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     SERVING LAYER                                           │
│                                                                             │
│   FastAPI REST API                    Leaflet Choropleth Map                │
│   • /api/predictions (filter/sort)    • Dark theme, click-to-inspect        │
│   • /api/neighborhoods (GeoJSON)      • Score color scale                   │
│   • /api/features/{nta} (time series) • Feature detail panel                │
│   • /api/model/info (metrics)         • Borough statistics                  │
│   • /api/ingest/{source} (trigger)                                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Why This Architecture?

### PostGIS instead of flat files
Urban data is inherently spatial. "Which neighborhood is this building in?" is a point-in-polygon query. "What are the neighboring NTAs?" is a spatial intersection. Doing this with pandas means loading entire GeoDataFrames and computing pairwise intersections in memory. PostGIS does it with indexed B-tree + R-tree lookups. The spatial join that assigns each of ~2M 311 complaints to an NTA runs in seconds with a GIST index; in pandas it would take minutes.

### NTA as the spatial unit (not zip code, not Census tract)
Zip codes are postal routes, not neighborhoods — they cross community boundaries arbitrarily. Census tracts are too granular (~2000 in NYC) and unstable across decades. NTAs (Neighborhood Tabulation Areas) are designed by NYC Department of City Planning to approximate how New Yorkers actually think about neighborhoods. There are ~190 residential NTAs, giving enough spatial resolution without drowning in noise.

### XGBoost over deep learning
The dataset is ~190 NTAs × 8 years ≈ 1500 samples. A neural network would memorize this. XGBoost handles tabular data with built-in regularization, gives feature importances out of the box, and trains in seconds. The interpretability matters — when the model says Bushwick is high-risk, we want to know *why* (is it price gap to neighbors? permit acceleration? subway ridership growth?).

### Gentrification as a two-condition test
There is no consensus definition of gentrification. We operationalize it as: **median sale price increases ≥15% AND % bachelor's degree holders increases ≥3 percentage points over 2 years**. This dual condition captures the economic pressure + demographic shift that characterizes gentrification. Price increase alone could be citywide inflation; education shift alone could be a new university. Together, they approximate what urbanists mean by gentrification. This is explicitly a simplification — the README's [Limitations](#limitations) section discusses what it misses.

## Quick Start

```bash
# 1. Clone and configure
git clone https://github.com/YOUR_USERNAME/nyc-predictor.git
cd nyc-predictor
cp .env.example .env
# Edit .env: add Census API key (free) and optionally NYC Open Data token

# 2. Start services
docker-compose up -d

# 3. Run the full pipeline
docker-compose exec api python -m scripts.run_pipeline --step all

# 4. Open the map
open http://localhost:3000
```

### Pipeline steps (can be run individually)

```bash
# Load neighborhood boundaries (must run first)
python -m scripts.run_pipeline --step load_nta

# Ingest data from all sources (~10-30 min depending on API rate limits)
python -m scripts.run_pipeline --step ingest

# Compute ML features from raw data
python -m scripts.run_pipeline --step features

# Train XGBoost model
python -m scripts.run_pipeline --step train

# Generate predictions for all neighborhoods
python -m scripts.run_pipeline --step predict
```

### API usage

```bash
# All predictions, sorted by risk
curl http://localhost:8000/api/predictions

# Filter by borough
curl http://localhost:8000/api/predictions?borough=Brooklyn

# Single NTA with full feature breakdown
curl http://localhost:8000/api/predictions/BK09

# GeoJSON for map rendering
curl http://localhost:8000/api/neighborhoods

# Feature time series
curl http://localhost:8000/api/features/BK09

# Model metrics
curl http://localhost:8000/api/model/info
```

## Data Sources

| Source | Records | Update Frequency | Key Signals |
|--------|---------|-----------------|-------------|
| **MTA Turnstile** | ~500K station-weeks | Weekly | Ridership trends, foot traffic |
| **NYC Property Sales** | ~1M transactions | Rolling | Price levels, sales velocity |
| **311 Complaints** | ~2M requests | Daily | Noise patterns, infrastructure quality |
| **DOB Permits** | ~300K permits | Rolling | New construction, major alterations |
| **Census ACS** | ~200 NTA-years | Annual (5-yr) | Income, education, demographics |

All data sourced from public APIs: [NYC Open Data](https://opendata.cityofnewyork.us/), [MTA](http://web.mta.info/developers/), [Census Bureau](https://api.census.gov/).

## Feature Engineering Details

### Spatial features (the most interesting part)

We model neighborhoods as a graph where edges represent shared boundaries. For each NTA:

- **`neighbor_avg_price`**: Mean median sale price of all adjacent NTAs. Captures "neighborhood context" — a cheap area surrounded by expensive ones is under pressure.
- **`price_gap_to_neighbors`**: Own price minus neighbor average. A large negative gap is one of the strongest gentrification predictors: it means the neighborhood is "undervalued" relative to its surroundings.
- **`neighbor_permit_density`**: Construction activity in surrounding areas. Building booms spread outward — when all your neighbors are getting new buildings, yours is next.

These spatial features capture gentrification's **diffusion pattern**: it spreads from neighborhood to neighborhood, following transit lines and price gradients.

### Temporal features

Every raw signal has a year-over-year (YoY) delta:
- Price YoY > 0 means prices are rising (but that could be citywide)
- Price YoY > citywide average *and* price gap < 0 means this neighborhood is catching up to its surroundings — that's the signal

## Tech Stack

- **Python 3.11** — data pipeline, ML model, API
- **PostgreSQL 16 + PostGIS 3.4** — spatial database with GIST indexes
- **FastAPI** — REST API with automatic OpenAPI docs
- **XGBoost** — gradient boosting classifier
- **Docker Compose** — one-command local dev environment
- **Leaflet.js** — interactive choropleth map
- **pandas, geopandas** — data transformation
- **scikit-learn** — cross-validation, metrics
- **structlog** — structured logging for pipeline observability

## Limitations

This project is a technical demonstration, not a policy tool. Important caveats:

1. **Gentrification is not just prices and degrees.** Our operational definition misses cultural displacement, commercial rent pressure, loss of community institutions, and the lived experience of long-term residents. Quantitative models flatten a complex social phenomenon.

2. **Correlation ≠ causation.** The model identifies statistical patterns, not causal mechanisms. A high score means "this neighborhood's data looks like neighborhoods that gentrified in the past," not "this neighborhood will gentrify."

3. **Census ACS has lag.** The 5-year estimates we use are smoothed and delayed — the 2022 ACS released in late 2023 reflects conditions averaged over 2018-2022. By the time demographic shifts appear in Census data, they're already well underway.

4. **Small sample size.** ~190 NTAs × 8 years gives ~1500 training samples. The model is regularized to avoid overfitting, but confidence intervals are wide.

5. **Tract-to-NTA mapping is approximate.** Census tracts don't align perfectly with NTAs. A production system would use the official DCP crosswalk tables.

## Project Structure

```
nyc-predictor/
├── docker-compose.yml          # PostGIS + API + Frontend
├── Dockerfile                  # Python app container
├── requirements.txt
├── .env.example
├── scripts/
│   ├── init_db.sql            # Full schema (10 tables, spatial indexes)
│   └── run_pipeline.py        # CLI entry point
├── src/
│   ├── config.py              # Pydantic settings
│   ├── db.py                  # SQLAlchemy engine + session mgmt
│   ├── ingestion/
│   │   ├── base.py            # Abstract ingestor with job tracking
│   │   ├── neighborhoods.py   # NTA boundary loader (GeoJSON)
│   │   ├── complaints_311.py  # 311 service requests
│   │   ├── property_sales.py  # DOF rolling sales
│   │   ├── building_permits.py # DOB permits
│   │   ├── mta_turnstile.py   # MTA subway data
│   │   └── census_acs.py      # Census ACS demographics
│   ├── features/
│   │   └── engineer.py        # Spatial + temporal feature computation
│   ├── model/
│   │   └── predictor.py       # XGBoost training, CV, prediction
│   └── api/
│       └── main.py            # FastAPI REST endpoints
├── frontend/
│   └── index.html             # Leaflet choropleth map
├── tests/
│   └── test_predictor.py      # Unit + integration tests
└── artifacts/                  # Trained model files (gitignored)
```

## License

MIT
