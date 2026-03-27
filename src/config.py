"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    database_url: str = "postgresql://nyc:changeme@localhost:5432/nyc_predictor"
    db_password: str = "changeme"
    nyc_open_data_token: str = ""
    census_api_key: str = ""
    env: str = "development"
    artifact_dir: str = "artifacts"

    # NYC Open Data Socrata API base
    socrata_base: str = "https://data.cityofnewyork.us/resource"

    # Dataset identifiers (Socrata)
    dataset_311: str = "erm2-nwe9"
    dataset_permits: str = "ipu4-2vj7"
    dataset_property_sales: str = "usep-8jbt"

    # MTA turnstile data
    mta_base_url: str = "http://web.mta.info/developers/data/nyct/turnstile"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"
        protected_namespaces = ("settings_",)

@lru_cache()
def get_settings() -> Settings:
    return Settings()
