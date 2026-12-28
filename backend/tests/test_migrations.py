from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from serein.core.config import BACKEND_ROOT, Settings
from serein.db.models import Recording
from serein.db.session import build_engine, build_session_factory, init_db
from serein.domain.models import RecordingStatus


def _alembic_config(db_url: str) -> Config:
    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "migrations"))
    cfg.cmd_opts = type("CmdOpts", (), {"x": [f"db_url={db_url}"]})()
    return cfg


def test_alembic_upgrade_and_downgrade_fresh_db(tmp_path: Path) -> None:
    db_path = tmp_path / "fresh.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = _alembic_config(db_url)

    command.upgrade(cfg, "head")

    engine = create_engine(db_url)
    tables = set(inspect(engine).get_table_names())
    assert {"recordings", "audio_metadata", "processing_jobs", "alembic_version"} <= tables
    engine.dispose()

    command.downgrade(cfg, "base")

    engine = create_engine(db_url)
    tables_after = set(inspect(engine).get_table_names())
    assert "recordings" not in tables_after
    assert "audio_metadata" not in tables_after
    assert "processing_jobs" not in tables_after
    engine.dispose()


def test_alembic_stamp_existing_phase1_db_preserves_data(tmp_path: Path) -> None:
    db_path = tmp_path / "phase1.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    settings = Settings(database_url=db_url, storage_root=tmp_path / "storage")

    engine = build_engine(settings)
    init_db(engine)
    session_factory = build_session_factory(engine)
    with session_factory() as session:
        session.add(
            Recording(
                id="existing-rec-1",
                title="Pre-migration Recording",
                original_filename="ambient.wav",
                extension=".wav",
                mime_type="audio/wav",
                file_size_bytes=100,
                sha256_hash="a" * 64,
                status=RecordingStatus.READY.value,
                original_storage_key="recordings/existing-rec-1/original.wav",
            )
        )
        session.commit()
    engine.dispose()

    cfg = _alembic_config(db_url)
    command.stamp(cfg, "0001_phase1_baseline")
    command.upgrade(cfg, "head")

    reloaded = create_engine(db_url)
    with reloaded.connect() as conn:
        row = conn.exec_driver_sql("SELECT id, title FROM recordings").fetchone()
        ver = conn.exec_driver_sql("SELECT version_num FROM alembic_version").fetchone()
    reloaded.dispose()

    assert row == ("existing-rec-1", "Pre-migration Recording")
    assert ver == ("0001_phase1_baseline",)
