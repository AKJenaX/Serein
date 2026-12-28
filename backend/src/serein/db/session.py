from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from serein.core.config import Settings
from serein.db.base import Base


def build_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy 2 engine with SQLite safety pragmas enabled."""
    sqlite_path = settings.sqlite_db_path
    if sqlite_path is not None:
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    is_sqlite = settings.database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}

    engine = create_engine(
        settings.database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.execute("PRAGMA busy_timeout=5000;")
            if sqlite_path is not None:
                cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

    return engine


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create database tables if they do not already exist."""
    # Ensure ORM models are imported and registered on Base.metadata
    import serein.db.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
