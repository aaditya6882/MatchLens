-- =============================================================================
-- MatchLens PostgreSQL Database Schema
-- Purpose: Video ingestion, AI agent video identification, multimodal analysis,
--          timestamped events & clips, tracking/detections, and pgvector search.
-- Target:  PostgreSQL 15+ with pgvector
-- =============================================================================

BEGIN;

-- -----------------------------------------------------------------------------
-- Extensions
-- -----------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- Helper Trigger Function: automatically refresh updated_at
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- =============================================================================
-- 1. Videos & Ingestion Metadata
-- =============================================================================
CREATE TABLE IF NOT EXISTS videos (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_match_id   TEXT,                           -- optional link to external match ID (e.g. 'm1')
    title               TEXT,
    source_uri          TEXT NOT NULL,                  -- S3/GCS URI, URL, or local path
    source_type         TEXT NOT NULL DEFAULT 'upload'
                        CHECK (source_type IN ('upload', 'url', 'stream', 'local')),
    checksum_sha256     TEXT,
    duration_s          DOUBLE PRECISION CHECK (duration_s IS NULL OR duration_s >= 0),
    fps                 DOUBLE PRECISION CHECK (fps IS NULL OR fps > 0),
    width_px            INTEGER CHECK (width_px IS NULL OR width_px > 0),
    height_px           INTEGER CHECK (height_px IS NULL OR height_px > 0),
    codec               TEXT,
    file_size_bytes     BIGINT CHECK (file_size_bytes IS NULL OR file_size_bytes >= 0),
    status              TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'processing', 'identified', 'analyzed', 'failed')),
    error_message       TEXT,
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_videos_status ON videos (status);
CREATE INDEX IF NOT EXISTS idx_videos_external_match_id ON videos (external_match_id)
    WHERE external_match_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_videos_checksum
    ON videos (checksum_sha256)
    WHERE checksum_sha256 IS NOT NULL;

DROP TRIGGER IF EXISTS trg_videos_updated_at ON videos;
CREATE TRIGGER trg_videos_updated_at
    BEFORE UPDATE ON videos
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- =============================================================================
-- 2. Agent Execution Runs (Identification & Analysis Pipeline Traces)
-- =============================================================================
CREATE TABLE IF NOT EXISTS analysis_runs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    run_type            TEXT NOT NULL
                        CHECK (run_type IN (
                            'identify',
                            'full_analysis',
                            'event_detection',
                            'tracking',
                            'tactical_qa',
                            'embedding'
                        )),
    agent_name          TEXT NOT NULL,
    model_name          TEXT NOT NULL,
    prompt_version      TEXT,
    status              TEXT NOT NULL DEFAULT 'queued'
                        CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    input_params        JSONB NOT NULL DEFAULT '{}'::jsonb,
    tool_trace          JSONB NOT NULL DEFAULT '[]'::jsonb, -- ordered agent steps / tool calls
    token_usage         JSONB NOT NULL DEFAULT '{}'::jsonb, -- prompt_tokens, completion_tokens, cost_usd
    latency_ms          INTEGER CHECK (latency_ms IS NULL OR latency_ms >= 0),
    error_message       TEXT,
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_video_created
    ON analysis_runs (video_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analysis_runs_status
    ON analysis_runs (status)
    WHERE status IN ('queued', 'running');

-- =============================================================================
-- 3. Video Identification (What Video Is This?)
-- =============================================================================
CREATE TABLE IF NOT EXISTS video_identifications (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    run_id              UUID REFERENCES analysis_runs(id) ON DELETE SET NULL,
    sport               TEXT NOT NULL DEFAULT 'football',
    competition         TEXT,                           -- e.g. 'Premier League', 'Simulated Match'
    season              TEXT,
    match_date          DATE,
    venue               TEXT,
    home_team           TEXT,
    away_team           TEXT,
    home_score          INTEGER CHECK (home_score IS NULL OR home_score >= 0),
    away_score          INTEGER CHECK (away_score IS NULL OR away_score >= 0),
    camera_perspective  TEXT,                           -- e.g. 'broadcast_wide', 'tactical_cam', 'highlights'
    language            TEXT,
    confidence          DOUBLE PRECISION NOT NULL DEFAULT 1.0
                        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    is_primary          BOOLEAN NOT NULL DEFAULT TRUE,  -- active identification for this video
    is_verified         BOOLEAN NOT NULL DEFAULT FALSE, -- human-confirmed identification
    evidence            JSONB NOT NULL DEFAULT '{}'::jsonb, -- visual/OCR/audio cues used by agent
    raw_response        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- At most one primary identification per video
CREATE UNIQUE INDEX IF NOT EXISTS uq_video_identifications_primary
    ON video_identifications (video_id)
    WHERE is_primary = TRUE;

CREATE INDEX IF NOT EXISTS idx_video_identifications_teams
    ON video_identifications (home_team, away_team);

DROP TRIGGER IF EXISTS trg_video_identifications_updated_at ON video_identifications;
CREATE TRIGGER trg_video_identifications_updated_at
    BEFORE UPDATE ON video_identifications
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- =============================================================================
-- 4. Agent Video Analyses (Narrative & Structured Tactical Reports)
-- =============================================================================
CREATE TABLE IF NOT EXISTS video_analyses (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    run_id              UUID REFERENCES analysis_runs(id) ON DELETE SET NULL,
    title               TEXT,
    executive_summary   TEXT NOT NULL,
    tactical_summary    TEXT,
    key_findings        JSONB NOT NULL DEFAULT '[]'::jsonb, -- structured bullet insights with timestamps
    metrics             JSONB NOT NULL DEFAULT '{}'::jsonb, -- e.g. possession_pct, shots, xg, pressure_index
    recommendations     JSONB NOT NULL DEFAULT '[]'::jsonb, -- coaching / tactical takeaways
    raw_output          JSONB NOT NULL DEFAULT '{}'::jsonb,
    confidence          DOUBLE PRECISION NOT NULL DEFAULT 1.0
                        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    is_latest           BOOLEAN NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_video_analyses_latest
    ON video_analyses (video_id)
    WHERE is_latest = TRUE;

CREATE INDEX IF NOT EXISTS idx_video_analyses_video_created
    ON video_analyses (video_id, created_at DESC);

DROP TRIGGER IF EXISTS trg_video_analyses_updated_at ON video_analyses;
CREATE TRIGGER trg_video_analyses_updated_at
    BEFORE UPDATE ON video_analyses
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- =============================================================================
-- 5. Video Segments (Scenes, Phases of Play, Chapters)
-- =============================================================================
CREATE TABLE IF NOT EXISTS video_segments (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    run_id              UUID REFERENCES analysis_runs(id) ON DELETE SET NULL,
    segment_type        TEXT NOT NULL DEFAULT 'phase_of_play'
                        CHECK (segment_type IN (
                            'scene',
                            'phase_of_play',
                            'highlight',
                            'tactical_pattern',
                            'chapter'
                        )),
    label               TEXT NOT NULL,
    summary             TEXT,
    start_s             DOUBLE PRECISION NOT NULL CHECK (start_s >= 0),
    end_s               DOUBLE PRECISION NOT NULL,
    confidence          DOUBLE PRECISION NOT NULL DEFAULT 1.0
                        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    tags                TEXT[] NOT NULL DEFAULT '{}',
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_video_segments_time_order CHECK (end_s >= start_s)
);

CREATE INDEX IF NOT EXISTS idx_video_segments_video_time
    ON video_segments (video_id, start_s, end_s);
CREATE INDEX IF NOT EXISTS idx_video_segments_tags
    ON video_segments USING GIN (tags);

-- =============================================================================
-- 6. Timestamped Events, Clips & Human-in-the-Loop Corrections
-- =============================================================================
CREATE TABLE IF NOT EXISTS video_events (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    run_id              UUID REFERENCES analysis_runs(id) ON DELETE SET NULL,
    segment_id          UUID REFERENCES video_segments(id) ON DELETE SET NULL,
    event_type          TEXT NOT NULL,                  -- e.g. 'shot', 'attack', 'key_passage', 'goal', 'foul'
    team                TEXT NOT NULL DEFAULT 'unknown'
                        CHECK (team IN ('home', 'away', 'unknown')),
    start_s             DOUBLE PRECISION NOT NULL CHECK (start_s >= 0),
    end_s               DOUBLE PRECISION NOT NULL,
    confidence          DOUBLE PRECISION NOT NULL DEFAULT 1.0
                        CHECK (confidence >= 0.0 AND confidence <= 1.0),
    source              TEXT NOT NULL DEFAULT 'video_model'
                        CHECK (source IN ('video_model', 'rules', 'coach', 'ground_truth')),
    status              TEXT NOT NULL DEFAULT 'suggested'
                        CHECK (status IN ('suggested', 'confirmed', 'edited', 'rejected', 'added')),
    description         TEXT,
    note                TEXT NOT NULL DEFAULT '',
    clip_uri            TEXT,                           -- extracted clip asset URI
    thumbnail_uri       TEXT,                           -- keyframe thumbnail URI
    attributes          JSONB NOT NULL DEFAULT '{}'::jsonb, -- xG, pitch coordinates, involved players, etc.
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_video_events_time_order CHECK (end_s >= start_s)
);

CREATE INDEX IF NOT EXISTS idx_video_events_video_time
    ON video_events (video_id, start_s);
CREATE INDEX IF NOT EXISTS idx_video_events_type_team
    ON video_events (video_id, event_type, team)
    WHERE status <> 'rejected';
CREATE INDEX IF NOT EXISTS idx_video_events_attributes
    ON video_events USING GIN (attributes);

DROP TRIGGER IF EXISTS trg_video_events_updated_at ON video_events;
CREATE TRIGGER trg_video_events_updated_at
    BEFORE UPDATE ON video_events
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS event_corrections (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_id            UUID NOT NULL REFERENCES video_events(id) ON DELETE CASCADE,
    action              TEXT NOT NULL
                        CHECK (action IN ('confirm', 'reject', 'edit', 'add')),
    old_payload         JSONB,
    new_payload         JSONB,
    reason              TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_event_corrections_event
    ON event_corrections (event_id, created_at);

-- =============================================================================
-- 7. Frame-Level Tracking & Object Detections
-- =============================================================================
CREATE TABLE IF NOT EXISTS tracking_frames (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    run_id              UUID REFERENCES analysis_runs(id) ON DELETE SET NULL,
    frame_idx           INTEGER NOT NULL CHECK (frame_idx >= 0),
    time_s              DOUBLE PRECISION NOT NULL CHECK (time_s >= 0),
    ball_x              DOUBLE PRECISION,               -- pitch coordinates (meters)
    ball_y              DOUBLE PRECISION,
    possession_team     TEXT CHECK (possession_team IS NULL OR possession_team IN ('home', 'away', 'contested')),
    frame_image_uri     TEXT,
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT uq_tracking_frames_video_frame UNIQUE (video_id, frame_idx)
);

CREATE INDEX IF NOT EXISTS idx_tracking_frames_video_time
    ON tracking_frames (video_id, time_s);

CREATE TABLE IF NOT EXISTS tracking_detections (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    frame_id            BIGINT NOT NULL REFERENCES tracking_frames(id) ON DELETE CASCADE,
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    track_id            INTEGER,                        -- persistent tracker ID across frames
    entity_type         TEXT NOT NULL
                        CHECK (entity_type IN ('player', 'goalkeeper', 'referee', 'ball', 'other')),
    team                TEXT NOT NULL DEFAULT 'unknown'
                        CHECK (team IN ('home', 'away', 'unknown')),
    player_label        TEXT,                           -- jersey number or identifier (e.g. 'home_10')
    x                   DOUBLE PRECISION,               -- pitch x (meters)
    y                   DOUBLE PRECISION,               -- pitch y (meters)
    bbox_x1             DOUBLE PRECISION,               -- normalized or pixel bounding box
    bbox_y1             DOUBLE PRECISION,
    bbox_x2             DOUBLE PRECISION,
    bbox_y2             DOUBLE PRECISION,
    confidence          DOUBLE PRECISION CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    attributes          JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_tracking_detections_frame
    ON tracking_detections (frame_id);
CREATE INDEX IF NOT EXISTS idx_tracking_detections_video_track
    ON tracking_detections (video_id, track_id)
    WHERE track_id IS NOT NULL;

-- =============================================================================
-- 8. Semantic Embeddings (pgvector) for Video, Segment, Event & Note Search
-- =============================================================================
-- Note: vector(1536) matches common 1536-dim embedding models; adjust dimension
-- to match your chosen embedding model (e.g., 768, 1024, 1536, 3072).
CREATE TABLE IF NOT EXISTS video_embeddings (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id            UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    run_id              UUID REFERENCES analysis_runs(id) ON DELETE SET NULL,
    target_type         TEXT NOT NULL
                        CHECK (target_type IN ('analysis', 'segment', 'event', 'frame', 'transcript')),
    target_id           UUID,                           -- references the UUID of analysis/segment/event
    content_text        TEXT NOT NULL,
    start_s             DOUBLE PRECISION CHECK (start_s IS NULL OR start_s >= 0),
    end_s               DOUBLE PRECISION CHECK (end_s IS NULL OR end_s >= 0),
    embedding_model     TEXT NOT NULL,
    embedding           vector(1536) NOT NULL,
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_video_embeddings_time_order
        CHECK (start_s IS NULL OR end_s IS NULL OR end_s >= start_s)
);

CREATE INDEX IF NOT EXISTS idx_video_embeddings_video_target
    ON video_embeddings (video_id, target_type);

-- HNSW index for fast approximate nearest-neighbor cosine similarity search
CREATE INDEX IF NOT EXISTS idx_video_embeddings_hnsw_cosine
    ON video_embeddings USING hnsw (embedding vector_cosine_ops);

COMMIT;
