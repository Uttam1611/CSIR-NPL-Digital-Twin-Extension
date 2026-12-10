"""PostgreSQL connection settings, derived from :class:`app.config.Settings`.

Credentials come only from the environment (``DT_DATABASE_URL`` or the
discrete ``DT_PG_*`` variables), never from source.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..config import Settings


@dataclass(frozen=True)
class PostgresConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "digital_twin"
    user: str = "digital_twin"
    password: str = ""
    minconn: int = 1
    maxconn: int = 5
    connect_timeout: int = 5
    sslmode: str = "prefer"
    dsn: Optional[str] = None  # full URL; takes precedence over the discrete fields

    def connect_kwargs(self) -> dict:
        if self.dsn:
            return {"dsn": self.dsn, "connect_timeout": self.connect_timeout}
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
            "password": self.password,
            "connect_timeout": self.connect_timeout,
            "sslmode": self.sslmode,
        }

    def describe(self) -> str:
        """Location without credentials, safe to log."""
        if self.dsn:
            return self.dsn.split("@")[-1].split("?")[0]
        return f"{self.host}:{self.port}/{self.database}"


def load_postgres_config(settings: Settings) -> PostgresConfig:
    return PostgresConfig(
        host=settings.pg_host,
        port=settings.pg_port,
        database=settings.pg_database,
        user=settings.pg_user,
        password=settings.pg_password,
        minconn=settings.pg_minconn,
        maxconn=settings.pg_maxconn,
        connect_timeout=settings.pg_connect_timeout,
        sslmode=settings.pg_sslmode,
        dsn=settings.database_url,
    )
