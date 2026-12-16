"""Unit tests for PostgreSQL schemas, models, and repositories (no live DB connection)."""

from uuid import uuid4

import pytest

from src.db import (
    AnalysisRepository,
    AnalysisRun,
    DataAsset,
    DataRepository,
    EmbeddingRepository,
    EventCorrection,
    EventRepository,
    MatchFrame,
    MatchRecord,
    MatchTrackingRow,
    TrackingDetection,
    TrackingFrame,
    TrackingRepository,
    Video,
    VideoAnalysis,
    VideoEmbedding,
    VideoEvent,
    VideoIdentification,
    VideoRepository,
    VideoSegment,
    load_schema_sql,
)
from src.db.repository import load_all_schemas


class FakeCursor:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple]] = []

    def execute(self, sql: str, params=()) -> None:
        self.executed.append((sql, tuple(params)))

    def fetchone(self):
        return None

    def fetchall(self):
        return []


class FakeConnection:
    def __init__(self) -> None:
        self.cursors: list[FakeCursor] = []

    def cursor(self) -> FakeCursor:
        cur = FakeCursor()
        self.cursors.append(cur)
        return cur


def test_schema_files_load_and_contain_expected_tables():
    schemas = load_all_schemas()
    assert "CREATE TABLE IF NOT EXISTS videos" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS analysis_runs" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS video_identifications" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS video_analyses" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS video_segments" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS video_events" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS event_corrections" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS tracking_frames" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS tracking_detections" in schemas["core"]
    assert "CREATE TABLE IF NOT EXISTS video_embeddings" in schemas["core"]

    assert "CREATE TABLE IF NOT EXISTS matches" in schemas["data"]
    assert "CREATE TABLE IF NOT EXISTS match_tracking" in schemas["data"]
    assert "CREATE TABLE IF NOT EXISTS match_events" in schemas["data"]
    assert "CREATE TABLE IF NOT EXISTS match_event_corrections" in schemas["data"]
    assert "CREATE TABLE IF NOT EXISTS match_frames" in schemas["data"]
    assert "CREATE TABLE IF NOT EXISTS data_assets" in schemas["data"]


def test_model_validation_guards():
    vid = uuid4()
    with pytest.raises(ValueError):
        Video(source_uri="s3://bucket/v.mp4", source_type="invalid")
    with pytest.raises(ValueError):
        VideoEvent(video_id=vid, event_type="shot", start_s=10.0, end_s=5.0)
    with pytest.raises(ValueError):
        VideoEvent(video_id=vid, event_type="shot", start_s=1.0, end_s=2.0, confidence=1.5)
    with pytest.raises(ValueError):
        VideoSegment(video_id=vid, label="bad", start_s=-1.0, end_s=2.0)
    with pytest.raises(ValueError):
        DataAsset(asset_type="unknown", uri="data/foo")


def test_repositories_build_parameterized_sql():
    conn = FakeConnection()
    vid = Video(source_uri="data/incoming/match.mp4", title="Match 1")
    v_repo = VideoRepository(conn)
    assert v_repo.insert(vid) == vid.id
    v_repo.update_status(vid.id, "identified")

    run = AnalysisRun(
        video_id=vid.id,
        run_type="identify",
        agent_name="identifier_agent",
        model_name="gemini-2.5-pro",
    )
    a_repo = AnalysisRepository(conn)
    assert a_repo.create_run(run) == run.id
    a_repo.save_identification(VideoIdentification(video_id=vid.id, run_id=run.id, home_team="Home FC"))
    a_repo.save_analysis(VideoAnalysis(video_id=vid.id, run_id=run.id, executive_summary="High press."))
    a_repo.save_segment(VideoSegment(video_id=vid.id, run_id=run.id, label="Pressing trap", start_s=12.0, end_s=20.0))

    e_repo = EventRepository(conn)
    ev = VideoEvent(video_id=vid.id, run_id=run.id, event_type="shot", team="home", start_s=18.0, end_s=19.5)
    assert e_repo.insert_event(ev) == ev.id
    e_repo.log_correction(EventCorrection(event_id=ev.id, action="confirm"))

    t_repo = TrackingRepository(conn)
    t_repo.insert_frame(TrackingFrame(video_id=vid.id, frame_idx=0, time_s=0.0))
    t_repo.insert_detection(TrackingDetection(frame_id=1, video_id=vid.id, entity_type="player", team="home"))

    emb_repo = EmbeddingRepository(conn)
    emb_repo.insert_embedding(
        VideoEmbedding(
            video_id=vid.id,
            target_type="segment",
            content_text="High press in midfield",
            embedding_model="text-embedding-3-small",
            embedding=[0.1, 0.2, 0.3],
        )
    )
    emb_repo.search_similar([0.1, 0.2, 0.3], video_id=vid.id, limit=5)

    d_repo = DataRepository(conn)
    d_repo.upsert_match(MatchRecord(match_id="m1", title="Simulated M1"))
    d_repo.insert_tracking_row(MatchTrackingRow(match_id="m1", frame=0, time_s=0.0, team="home", player_id="home_1", x=-48.0, y=0.0))
    d_repo.insert_match_frame(MatchFrame(match_id="m1", frame_idx=100, image_uri="data/matches/sim_match_1/frame_100.png"))
    d_repo.register_asset(DataAsset(asset_type="truth_csv", uri="data/matches/m1/truth.csv", match_id="m1"))

    assert len(conn.cursors) == 16
    assert load_schema_sql()
