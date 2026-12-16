import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "matchlens.db"

# PostgreSQL configuration (connection is not opened automatically)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/matchlens",
)
PG_SCHEMA_PATH = ROOT / "schema.sql"
DATA_SCHEMA_PATH = DATA_DIR / "schema.sql"