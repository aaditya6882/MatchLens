"""PostgreSQL repository layer and schema loaders for MatchLens.

All repositories accept an arbitrary DB-API compatible connection object
(e.g., psycopg / psycopg2) and never open a connection on import or init.
"""

import json
from pathlib import Path
from typing import Any, Optional, Sequence
from uuid import UUID

from src.config import DATA_SCHEMA_PATH, PG_SCHEMA_PATH
from src.db.models import (
    AnalysisRun,
    DataAsset,
    EventCorrection,
    MatchFrame,
    MatchRecord,
    MatchTrackingRow,
    TrackingDetection,
    TrackingFrame,
    Video,
    VideoAnalysis,
    VideoEmbedding,
    VideoEvent,
    VideoIdentification,
    VideoSegment,
)


def load_schema_sql(path: Path = PG_SCHEMA_PATH) -> str:
    """Read a PostgreSQL schema file from disk without executing it."""
    return Path(path).read_text(encoding="utf-8")


def load_all_schemas() -> dict[str, str]:
    """Return both the core agent/video schema and the data/ dataset schema."""
    return {
        "core": load_schema_sql(PG_SCHEMA_PATH),
        "data": load_schema_sql(DATA_SCHEMA_PATH),
    }


class _BaseRepository:
    def __init__(self, conn: Any) -> None:
        self.conn = conn

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        cur = self.conn.cursor()
        cur.execute(sql, params)
        return cur


class VideoRepository(_BaseRepository):
    def insert(self, video: Video) -> UUID:
        sql = """
            INSERT INTO videos (
                id, external_match_id, title, source_uri, source_type,
                checksum_sha256, duration_s, fps, width_px, height_px,
                codec, file_size_bytes, status, error_message, metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            RETURNING id
        """
        self._execute(
            sql,
            (
                str(video.id),
                video.external_match_id,
                video.title,
                video.source_uri,
                video.source_type,
                video.checksum_sha256,
                video.duration_s,
                video.fps,
                video.width_px,
                video.height_px,
                video.codec,
                video.file_size_bytes,
                video.status,
                video.error_message,
                json.dumps(video.metadata),
            ),
        )
        return video.id

    def update_status(
        self, video_id: UUID, status: str, error_message: Optional[str] = None
    ) -> None:
        sql = "UPDATE videos SET status = %s, error_message = %s WHERE id = %s"
        self._execute(sql, (status, error_message, str(video_id)))

    def get_by_id(self, video_id: UUID) -> Any:
        cur = self._execute("SELECT * FROM videos WHERE id = %s", (str(video_id),))
        return cur.fetchone()


class AnalysisRepository(_BaseRepository):
    def create_run(self, run: AnalysisRun) -> UUID:
        sql = """
            INSERT INTO analysis_runs (
                id, video_id, run_type, agent_name, model_name, prompt_version,
                status, input_params, tool_trace, token_usage, latency_ms, error_message
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s)
            RETURNING id
        """
        self._execute(
            sql,
            (
                str(run.id),
                str(run.video_id),
                run.run_type,
                run.agent_name,
                run.model_name,
                run.prompt_version,
                run.status,
                json.dumps(run.input_params),
                json.dumps(run.tool_trace),
                json.dumps(run.token_usage),
                run.latency_ms,
                run.error_message,
            ),
        )
        return run.id

    def save_identification(self, ident: VideoIdentification) -> UUID:
        sql = """
            INSERT INTO video_identifications (
                id, video_id, run_id, sport, competition, season, match_date,
                venue, home_team, away_team, home_score, away_score,
                camera_perspective, language, confidence, is_primary, is_verified,
                evidence, raw_response
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s::jsonb, %s::jsonb
            )
            RETURNING id
        """
        self._execute(
            sql,
            (
                str(ident.id),
                str(ident.video_id),
                str(ident.run_id) if ident.run_id else None,
                ident.sport,
                ident.competition,
                ident.season,
                ident.match_date,
                ident.venue,
                ident.home_team,
                ident.away_team,
                ident.home_score,
                ident.away_score,
                ident.camera_perspective,
                ident.language,
                ident.confidence,
                ident.is_primary,
                ident.is_verified,
                json.dumps(ident.evidence),
                json.dumps(ident.raw_response),
            ),
        )
        return ident.id

    def save_analysis(self, analysis: VideoAnalysis) -> UUID:
        sql = """
            INSERT INTO video_analyses (
                id, video_id, run_id, title, executive_summary, tactical_summary,
                key_findings, metrics, recommendations, raw_output, confidence, is_latest
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s)
            RETURNING id
        """
        self._execute(
            sql,
            (
                str(analysis.id),
                str(analysis.video_id),
                str(analysis.run_id) if analysis.run_id else None,
                analysis.title,
                analysis.executive_summary,
                analysis.tactical_summary,
                json.dumps(analysis.key_findings),
                json.dumps(analysis.metrics),
                json.dumps(analysis.recommendations),
                json.dumps(analysis.raw_output),
                analysis.confidence,
                analysis.is_latest,
            ),
        )
        return analysis.id

    def save_segment(self, seg: VideoSegment) -> UUID:
        sql = """
            INSERT INTO video_segments (
                id, video_id, run_id, segment_type, label, summary,
                start_s, end_s, confidence, tags, metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            RETURNING id
        """
        self._execute(
            sql,
            (
                str(seg.id),
                str(seg.video_id),
                str(seg.run_id) if seg.run_id else None,
                seg.segment_type,
                seg.label,
                seg.summary,
                seg.start_s,
                seg.end_s,
                seg.confidence,
                seg.tags,
                json.dumps(seg.metadata),
            ),
        )
        return seg.id


class EventRepository(_BaseRepository):
    def insert_event(self, event: VideoEvent) -> UUID:
        sql = """
            INSERT INTO video_events (
                id, video_id, run_id, segment_id, event_type, team,
                start_s, end_s, confidence, source, status,
                description, note, clip_uri, thumbnail_uri, attributes
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s::jsonb
            )
            RETURNING id
        """
        self._execute(
            sql,
            (
                str(event.id),
                str(event.video_id),
                str(event.run_id) if event.run_id else None,
                str(event.segment_id) if event.segment_id else None,
                event.event_type,
                event.team,
                event.start_s,
                event.end_s,
                event.confidence,
                event.source,
                event.status,
                event.description,
                event.note,
                event.clip_uri,
                event.thumbnail_uri,
                json.dumps(event.attributes),
            ),
        )
        return event.id

    def log_correction(self, correction: EventCorrection) -> UUID:
        sql = """
            INSERT INTO event_corrections (id, event_id, action, old_payload, new_payload, reason)
            VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s)
            RETURNING id
        """
        self._execute(
            sql,
            (
                str(correction.id),
                str(correction.event_id),
                correction.action,
                json.dumps(correction.old_payload) if correction.old_payload is not None else None,
                json.dumps(correction.new_payload) if correction.new_payload is not None else None,
                correction.reason,
            ),
        )
        return correction.id


class TrackingRepository(_BaseRepository):
    def insert_frame(self, frame: TrackingFrame) -> None:
        sql = """
            INSERT INTO tracking_frames (
                video_id, run_id, frame_idx, time_s, ball_x, ball_y,
                possession_team, frame_image_uri, metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (video_id, frame_idx) DO UPDATE
            SET time_s = EXCLUDED.time_s,
                ball_x = EXCLUDED.ball_x,
                ball_y = EXCLUDED.ball_y,
                possession_team = EXCLUDED.possession_team,
                metadata = EXCLUDED.metadata
        """
        self._execute(
            sql,
            (
                str(frame.video_id),
                str(frame.run_id) if frame.run_id else None,
                frame.frame_idx,
                frame.time_s,
                frame.ball_x,
                frame.ball_y,
                frame.possession_team,
                frame.frame_image_uri,
                json.dumps(frame.metadata),
            ),
        )

    def insert_detection(self, det: TrackingDetection) -> None:
        sql = """
            INSERT INTO tracking_detections (
                frame_id, video_id, track_id, entity_type, team, player_label,
                x, y, bbox_x1, bbox_y1, bbox_x2, bbox_y2, confidence, attributes
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
        """
        self._execute(
            sql,
            (
                det.frame_id,
                str(det.video_id),
                det.track_id,
                det.entity_type,
                det.team,
                det.player_label,
                det.x,
                det.y,
                det.bbox_x1,
                det.bbox_y1,
                det.bbox_x2,
                det.bbox_y2,
                det.confidence,
                json.dumps(det.attributes),
            ),
        )


class EmbeddingRepository(_BaseRepository):
    def insert_embedding(self, emb: VideoEmbedding) -> UUID:
        sql = """
            INSERT INTO video_embeddings (
                id, video_id, run_id, target_type, target_id, content_text,
                start_s, end_s, embedding_model, embedding, metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
            RETURNING id
        """
        vector_literal = "[" + ",".join(str(x) for x in emb.embedding) + "]"
        self._execute(
            sql,
            (
                str(emb.id),
                str(emb.video_id),
                str(emb.run_id) if emb.run_id else None,
                emb.target_type,
                str(emb.target_id) if emb.target_id else None,
                emb.content_text,
                emb.start_s,
                emb.end_s,
                emb.embedding_model,
                vector_literal,
                json.dumps(emb.metadata),
            ),
        )
        return emb.id

    def search_similar(
        self, query_embedding: Sequence[float], video_id: Optional[UUID] = None, limit: int = 10
    ) -> list[Any]:
        vector_literal = "[" + ",".join(str(x) for x in query_embedding) + "]"
        if video_id is not None:
            sql = """
                SELECT id, video_id, target_type, target_id, content_text, start_s, end_s,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM video_embeddings
                WHERE video_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            cur = self._execute(sql, (vector_literal, str(video_id), vector_literal, limit))
        else:
            sql = """
                SELECT id, video_id, target_type, target_id, content_text, start_s, end_s,
                       1 - (embedding <=> %s::vector) AS similarity
                FROM video_embeddings
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """
            cur = self._execute(sql, (vector_literal, vector_literal, limit))
        return cur.fetchall()


class DataRepository(_BaseRepository):
    """Repository for data/schema.sql tables (matches, tracking.csv, frames, assets)."""

    def upsert_match(self, match: MatchRecord) -> None:
        sql = """
            INSERT INTO matches (
                match_id, title, fps, duration_s, pitch_length_m, pitch_width_m,
                data_dir, tracking_uri, truth_uri, metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (match_id) DO UPDATE
            SET title = EXCLUDED.title,
                fps = EXCLUDED.fps,
                duration_s = EXCLUDED.duration_s,
                data_dir = EXCLUDED.data_dir,
                tracking_uri = EXCLUDED.tracking_uri,
                truth_uri = EXCLUDED.truth_uri,
                metadata = EXCLUDED.metadata
        """
        self._execute(
            sql,
            (
                match.match_id,
                match.title,
                match.fps,
                match.duration_s,
                match.pitch_length_m,
                match.pitch_width_m,
                match.data_dir,
                match.tracking_uri,
                match.truth_uri,
                json.dumps(match.metadata),
            ),
        )

    def insert_tracking_row(self, row: MatchTrackingRow) -> None:
        sql = """
            INSERT INTO match_tracking (match_id, frame, time_s, team, player_id, x, y)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        self._execute(
            sql,
            (row.match_id, row.frame, row.time_s, row.team, row.player_id, row.x, row.y),
        )

    def insert_match_frame(self, frame: MatchFrame) -> None:
        sql = """
            INSERT INTO match_frames (match_id, frame_idx, time_s, image_uri)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (match_id, frame_idx) DO UPDATE
            SET time_s = EXCLUDED.time_s,
                image_uri = EXCLUDED.image_uri
        """
        self._execute(sql, (frame.match_id, frame.frame_idx, frame.time_s, frame.image_uri))

    def register_asset(self, asset: DataAsset) -> UUID:
        sql = """
            INSERT INTO data_assets (id, match_id, asset_type, uri, metadata)
            VALUES (%s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (uri) DO UPDATE
            SET match_id = EXCLUDED.match_id,
                asset_type = EXCLUDED.asset_type,
                metadata = EXCLUDED.metadata
            RETURNING id
        """
        self._execute(
            sql,
            (str(asset.id), asset.match_id, asset.asset_type, asset.uri, json.dumps(asset.metadata)),
        )
        return asset.id
