"""Base class for all data ingestors.

Every ingestor follows the same contract:
1. Record an ingestion job as RUNNING
2. Fetch data from external source
3. Transform and geocode
4. Upsert into the target table
5. Mark job COMPLETED (or FAILED with error)

This pattern gives us auditability and retry semantics
without an external job queue — the ingestion_jobs table
acts as a lightweight, Postgres-native task tracker.
"""

import abc
from datetime import datetime, timezone
from sqlalchemy import text
from src.db import get_db
import structlog
import httpx

logger = structlog.get_logger()


class BaseIngestor(abc.ABC):
    """Abstract base for all NYC data source ingestors."""

    SOURCE_NAME: str = ""  # override in subclass
    BATCH_SIZE: int = 5000

    def __init__(self):
        self.client = httpx.Client(timeout=60.0, follow_redirects=True)
        self.rows_ingested = 0

    def run(self) -> dict:
        """Execute the full ingest pipeline with job tracking."""
        job_id = self._create_job()
        try:
            self._mark_running(job_id)
            self.rows_ingested = 0

            logger.info("ingestion_started", source=self.SOURCE_NAME, job_id=job_id)
            self.ingest()
            logger.info(
                "ingestion_completed",
                source=self.SOURCE_NAME,
                job_id=job_id,
                rows=self.rows_ingested,
            )

            self._mark_completed(job_id, self.rows_ingested)
            return {"status": "completed", "rows": self.rows_ingested, "job_id": job_id}

        except Exception as e:
            logger.error("ingestion_failed", source=self.SOURCE_NAME, error=str(e))
            self._mark_failed(job_id, str(e))
            return {"status": "failed", "error": str(e), "job_id": job_id}

        finally:
            self.client.close()

    @abc.abstractmethod
    def ingest(self):
        """Subclasses implement the actual data fetching and insertion logic."""
        ...

    def _socrata_fetch(self, base_url: str, dataset_id: str, params: dict) -> list[dict]:
        """Fetch from NYC Open Data Socrata API with pagination."""
        url = f"{base_url}/{dataset_id}.json"
        all_rows = []
        offset = 0
        limit = params.get("$limit", 50000)

        while True:
            params["$offset"] = offset
            params["$limit"] = limit
            resp = self.client.get(url, params=params)
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            all_rows.extend(batch)
            offset += len(batch)
            if len(batch) < limit:
                break
            logger.info("socrata_page", source=self.SOURCE_NAME, offset=offset)

        return all_rows

    # -- Job tracking helpers --

    def _create_job(self) -> int:
        with get_db() as db:
            result = db.execute(
                text("""
                    INSERT INTO ingestion_jobs (source, status)
                    VALUES (:source, 'PENDING')
                    RETURNING id
                """),
                {"source": self.SOURCE_NAME},
            )
            return result.scalar_one()

    def _mark_running(self, job_id: int):
        with get_db() as db:
            db.execute(
                text("UPDATE ingestion_jobs SET status='RUNNING', started_at=NOW() WHERE id=:id"),
                {"id": job_id},
            )

    def _mark_completed(self, job_id: int, rows: int):
        with get_db() as db:
            db.execute(
                text("""
                    UPDATE ingestion_jobs
                    SET status='COMPLETED', completed_at=NOW(), rows_ingested=:rows
                    WHERE id=:id
                """),
                {"id": job_id, "rows": rows},
            )

    def _mark_failed(self, job_id: int, error: str):
        with get_db() as db:
            db.execute(
                text("""
                    UPDATE ingestion_jobs
                    SET status='FAILED', completed_at=NOW(), error_message=:error
                    WHERE id=:id
                """),
                {"id": job_id, "error": error[:2000]},
            )
