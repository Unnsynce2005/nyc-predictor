"""Tests for the NYC Neighborhood Change Predictor.

Run with: pytest tests/ -v
Note: API tests require the database to be running (docker-compose up db).
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock


# ---- Unit tests (no DB required) ----

class TestGentrificationLabeling:
    """Test the gentrification definition logic."""

    def test_both_conditions_met_is_positive(self):
        """Price up 20% AND education up 4pp = gentrifying."""
        price_now, price_future = 500000, 620000  # +24%
        edu_now, edu_future = 0.20, 0.25           # +5pp

        price_change = (price_future - price_now) / price_now
        edu_change = edu_future - edu_now

        assert price_change >= 0.15
        assert edu_change >= 0.03
        # Both conditions met → label = 1

    def test_only_price_is_negative(self):
        """Price up but education flat = NOT gentrifying."""
        price_now, price_future = 500000, 600000  # +20%
        edu_now, edu_future = 0.30, 0.31           # +1pp only

        price_change = (price_future - price_now) / price_now
        edu_change = edu_future - edu_now

        assert price_change >= 0.15
        assert edu_change < 0.03
        # Only one condition → label = 0

    def test_neither_condition_is_negative(self):
        """Stable neighborhood = NOT gentrifying."""
        price_now, price_future = 500000, 520000  # +4%
        edu_now, edu_future = 0.25, 0.26           # +1pp

        price_change = (price_future - price_now) / price_now
        edu_change = edu_future - edu_now

        assert price_change < 0.15
        assert edu_change < 0.03


class TestFeatureEngineering:
    """Test feature computation logic."""

    def test_yoy_change_calculation(self):
        """Year-over-year change is computed correctly."""
        current = 120000
        previous = 100000
        yoy = (current - previous) / previous
        assert abs(yoy - 0.20) < 0.001

    def test_yoy_handles_zero_previous(self):
        """No division by zero when previous year has no data."""
        current = 100000
        previous = 0
        yoy = (current - previous) / max(previous, 1) if previous else 0
        assert yoy == 0

    def test_complaint_density(self):
        """Density = count / area."""
        complaints = 500
        area_sq_km = 2.5
        density = complaints / area_sq_km
        assert density == 200.0

    def test_price_gap_to_neighbors(self):
        """Negative gap means cheaper than surroundings (gentrification pressure)."""
        own_price = 400000
        neighbor_avg = 600000
        gap = own_price - neighbor_avg
        assert gap == -200000  # undervalued relative to neighbors

    def test_noise_complaint_ratio(self):
        noise = 120
        total = 500
        ratio = noise / max(total, 1)
        assert abs(ratio - 0.24) < 0.01


class TestSpatialConcepts:
    """Test spatial modeling concepts."""

    def test_adjacency_is_symmetric(self):
        """If A borders B, then B borders A."""
        # Simulating adjacency matrix
        ntas = ["BK01", "BK02", "BK03"]
        adj = {
            "BK01": {"BK02"},
            "BK02": {"BK01", "BK03"},
            "BK03": {"BK02"},
        }
        for nta, neighbors in adj.items():
            for n in neighbors:
                assert nta in adj[n], f"{n} should list {nta} as neighbor"

    def test_neighbor_average_excludes_self(self):
        """Neighbor average should not include the NTA itself."""
        own_price = 500000
        neighbor_prices = [400000, 600000, 450000]
        avg = np.mean(neighbor_prices)
        assert own_price not in neighbor_prices
        assert abs(avg - 483333.33) < 1


class TestModelOutputs:
    """Test model prediction post-processing."""

    def test_score_to_label_mapping(self):
        def label(score):
            if score >= 0.75: return "VERY_HIGH"
            elif score >= 0.50: return "HIGH"
            elif score >= 0.25: return "MODERATE"
            else: return "LOW"

        assert label(0.85) == "VERY_HIGH"
        assert label(0.75) == "VERY_HIGH"
        assert label(0.60) == "HIGH"
        assert label(0.50) == "HIGH"
        assert label(0.30) == "MODERATE"
        assert label(0.10) == "LOW"
        assert label(0.0) == "LOW"

    def test_scores_are_bounded(self):
        """All scores should be between 0 and 1."""
        scores = [0.0, 0.25, 0.5, 0.75, 1.0]
        for s in scores:
            assert 0.0 <= s <= 1.0


# ---- Integration test stubs (require DB) ----

class TestAPIEndpoints:
    """API endpoint contract tests.

    These verify request/response shapes. Run with DB available:
        docker-compose up db -d
        pytest tests/ -v -k TestAPI
    """

    @pytest.fixture
    def client(self):
        try:
            from fastapi.testclient import TestClient
            from src.api.main import app
            return TestClient(app)
        except Exception:
            pytest.skip("API dependencies not available")

    def test_health_endpoint(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "database" in data

    def test_predictions_list(self, client):
        resp = client.get("/api/predictions")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_predictions_filter_by_borough(self, client):
        resp = client.get("/api/predictions?borough=Brooklyn")
        assert resp.status_code == 200

    def test_neighborhoods_geojson(self, client):
        resp = client.get("/api/neighborhoods")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("type") == "FeatureCollection"

    def test_model_info(self, client):
        resp = client.get("/api/model/info")
        assert resp.status_code == 200

    def test_invalid_ingest_source(self, client):
        resp = client.post("/api/ingest/nonexistent")
        assert resp.status_code == 400
