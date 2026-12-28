import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _configured_path(name: str, default: Path) -> Path:
    value = Path(os.environ.get(name, str(default))).expanduser()
    return value if value.is_absolute() else ROOT / value


DATA_DIR = _configured_path("MATCHLENS_DATA_DIR", ROOT / "data")
DATABASE_URL = os.environ.get("DATABASE_URL", "")
PG_SCHEMA_PATH = _configured_path("MATCHLENS_PG_SCHEMA_PATH", ROOT / "schema.sql")
DATA_SCHEMA_PATH = _configured_path("MATCHLENS_DATA_SCHEMA_PATH", DATA_DIR / "schema.sql")