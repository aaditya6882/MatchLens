import pytest

from src.webapp.config import database


def test_database_settings_parse_postgresql_url(monkeypatch):
    monkeypatch.setattr(
        database,
        "DATABASE_URL",
        "postgresql://user:password@db.example:5432/matchlens?sslmode=require",
    )

    settings = database.get_database_settings()

    assert settings["ENGINE"] == "django.db.backends.postgresql"
    assert settings["NAME"] == "matchlens"
    assert settings["HOST"] == "db.example"
    assert settings["OPTIONS"]["sslmode"] == "require"


@pytest.mark.parametrize(
    "database_url",
    ["", "sqlite:///:memory:", "mysql://db.example/matchlens", "postgresql://db.example"],
)
def test_database_settings_reject_non_postgresql_or_incomplete_urls(monkeypatch, database_url):
    monkeypatch.setattr(database, "DATABASE_URL", database_url)

    with pytest.raises(ValueError):
        database.get_database_settings()
