from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from serein.core.config import BACKEND_ROOT, Settings
from serein.db.base import Base
from serein.db.models import Recording
from serein.db.session import build_engine, build_session_factory, init_db
from serein.domain.models import RecordingStatus

PHASE1_TABLES = {"recordings", "audio_metadata", "processing_jobs", "alembic_version"}
PHASE2B_TABLES = {"audio_analyses", "event_detections", "sound_events"}
PHASE2C_TABLES = {"component_enrichments", "acoustic_components"}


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
    assert (PHASE1_TABLES | PHASE2B_TABLES | PHASE2C_TABLES) <= tables
    with engine.connect() as conn:
        ver = conn.exec_driver_sql("SELECT version_num FROM alembic_version").fetchone()
    assert ver == ("0003_phase2c_acoustic_components",)
    idx_names = {i["name"] for i in inspect(engine).get_indexes("acoustic_components")}
    assert {
        "ix_acoustic_components_job_id",
        "ix_acoustic_components_category",
        "ix_acoustic_components_first_onset_s",
        "ix_acoustic_components_priority_score",
    } <= idx_names
    engine.dispose()

    # Downgrade 0003 -> 0002 drops only Phase 2C tables
    command.downgrade(cfg, "0002_phase2b_acoustic_intelligence")
    engine = create_engine(db_url)
    tables_0002 = set(inspect(engine).get_table_names())
    assert (PHASE1_TABLES | PHASE2B_TABLES) <= tables_0002
    assert tables_0002.isdisjoint(PHASE2C_TABLES)
    engine.dispose()

    # Downgrade 0002 -> 0001 drops Phase 2B tables
    command.downgrade(cfg, "0001_phase1_baseline")
    engine = create_engine(db_url)
    tables_0001 = set(inspect(engine).get_table_names())
    assert PHASE1_TABLES <= tables_0001
    assert tables_0001.isdisjoint(PHASE2B_TABLES | PHASE2C_TABLES)
    engine.dispose()

    # Re-upgrade 0001 -> head restores Phase 2B and Phase 2C tables
    command.upgrade(cfg, "head")
    engine = create_engine(db_url)
    assert (PHASE1_TABLES | PHASE2B_TABLES | PHASE2C_TABLES) <= set(inspect(engine).get_table_names())
    engine.dispose()

    # Full downgrade to base drops all application tables
    command.downgrade(cfg, "base")
    engine = create_engine(db_url)
    tables_after = set(inspect(engine).get_table_names())
    assert tables_after.isdisjoint((PHASE1_TABLES | PHASE2B_TABLES | PHASE2C_TABLES) - {"alembic_version"})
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

    # Simulate Phase 1 DB without Phase 2B/2C tables, stamp 0001, upgrade to head (0003)
    sim = create_engine(db_url)
    with sim.begin() as conn:
        for tbl in (
            "acoustic_components",
            "component_enrichments",
            "sound_events",
            "event_detections",
            "audio_analyses",
        ):
            conn.exec_driver_sql(f"DROP TABLE IF EXISTS {tbl}")
    sim.dispose()

    cfg = _alembic_config(db_url)
    command.stamp(cfg, "0001_phase1_baseline")
    command.upgrade(cfg, "head")

    reloaded = create_engine(db_url)
    with reloaded.connect() as conn:
        row = conn.exec_driver_sql("SELECT id, title FROM recordings").fetchone()
        ver = conn.exec_driver_sql("SELECT version_num FROM alembic_version").fetchone()
    tables = set(inspect(reloaded).get_table_names())
    reloaded.dispose()

    assert row == ("existing-rec-1", "Pre-migration Recording")
    assert ver == ("0003_phase2c_acoustic_components",)
    assert (PHASE2B_TABLES | PHASE2C_TABLES) <= tables


def test_alembic_head_matches_sqlalchemy_metadata(tmp_path: Path) -> None:
    db_path = tmp_path / "meta.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    cfg = _alembic_config(db_url)
    command.upgrade(cfg, "head")

    engine = create_engine(db_url)
    with engine.connect() as conn:
        ctx = MigrationContext.configure(conn)
        diffs = compare_metadata(ctx, Base.metadata)
    engine.dispose()

    assert diffs == [], f"Schema drift detected between migrations and models: {diffs}"
