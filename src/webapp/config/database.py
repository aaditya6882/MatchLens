"""Database configuration derived from environment variables."""

from urllib.parse import parse_qs, unquote, urlparse

from src.config import DATABASE_URL


def get_database_settings() -> dict:
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is required and must point to PostgreSQL")

    parsed = urlparse(DATABASE_URL)
    if parsed.scheme not in {"postgres", "postgresql"}:
        raise ValueError("DATABASE_URL must use the postgres or postgresql scheme")
    if not parsed.path.strip("/"):
        raise ValueError("DATABASE_URL must include a database name")

    query = parse_qs(parsed.query)
    options = {}
    for key in ("sslmode", "connect_timeout"):
        if key in query:
            options[key] = query[key][0]

    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": unquote(parsed.path.lstrip("/")),
        "USER": unquote(parsed.username or ""),
        "PASSWORD": unquote(parsed.password or ""),
        "HOST": parsed.hostname or "",
        "PORT": parsed.port or "",
        "OPTIONS": options,
    }
