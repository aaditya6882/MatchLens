"""Typed dataclasses and validation for MatchLens PostgreSQL tables."""

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

VIDEO_SOURCE_TYPES = ("upload", "url", "stream", "local")
VIDEO_STATUSES = ("pending", "processing", "identified", "analyzed", "failed")
RUN_TYPES = (
    "identify",
    "full_analysis",
    "event_detection",
    "tracking",
    "tactical_qa",
    "embedding",
)
RUN_STATUSES = ("queued", "running", "completed", "failed", "cancelled")
SEGMENT_TYPES = ("scene", "phase_of_play", "highlight", "tactical_pattern", "chapter")
EVENT_TEAMS = ("home", "away", "unknown")
EVENT_SOURCES = ("video_model", "rules", "coach", "ground_truth")
EVENT_STATUSES = ("suggested", "confirmed", "edited", "rejected", "added")
CORRECTION_ACTIONS = ("confirm", "reject", "edit", "add")
ENTITY_TYPES = ("player", "goalkeeper", "referee", "ball", "other")
EMBEDDING_TARGET_TYPES = ("analysis", "segment", "event", "frame", "transcript")
ASSET_TYPES = ("incoming", "clip", "label", "frame", "tracking_csv", "truth_csv")


def _check_confidence(val: Optional[float], name: str = "confidence") -> None:
    if val is not None and not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}")


def _check_time_range(start_s: Optional[float], end_s: Optional[float]) -> None:
    if start_s is not None and start_s < 0:
        raise ValueError(f"start_s must be >= 0, got {start_s!r}")
    if end_s is not None and end_s < 0:
        raise ValueError(f"end_s must be >= 0, got {end_s!r}")
    if start_s is not None and end_s is not None and end_s < start_s:
        raise ValueError(f"end_s ({end_s}) must be >= start_s ({start_s})")


@dataclass
class Video:
    source_uri: str
    source_type: str = "upload"
    status: str = "pending"
    id: UUID = field(default_factory=uuid4)
    external_match_id: Optional[str] = None
    title: Optional[str] = None
    checksum_sha256: Optional[str] = None
    duration_s: Optional[float] = None
    fps: Optional[float] = None
    width_px: Optional[int] = None
    height_px: Optional[int] = None
    codec: Optional[str] = None
    file_size_bytes: Optional[int] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        if self.source_type not in VIDEO_SOURCE_TYPES:
            raise ValueError(f"unknown source_type: {self.source_type!r}")
        if self.status not in VIDEO_STATUSES:
            raise ValueError(f"unknown status: {self.status!r}")
        if self.duration_s is not None and self.duration_s < 0:
            raise ValueError("duration_s must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisRun:
    video_id: UUID
    run_type: str
    agent_name: str
    model_name: str
    status: str = "queued"
    id: UUID = field(default_factory=uuid4)
    prompt_version: Optional[str] = None
    input_params: Dict[str, Any] = field(default_factory=dict)
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    token_usage: Dict[str, Any] = field(default_factory=dict)
    latency_ms: Optional[int] = None
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        if self.run_type not in RUN_TYPES:
            raise ValueError(f"unknown run_type: {self.run_type!r}")
        if self.status not in RUN_STATUSES:
            raise ValueError(f"unknown status: {self.status!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoIdentification:
    video_id: UUID
    sport: str = "football"
    run_id: Optional[UUID] = None
    id: UUID = field(default_factory=uuid4)
    competition: Optional[str] = None
    season: Optional[str] = None
    match_date: Optional[date] = None
    venue: Optional[str] = None
    home_team: Optional[str] = None
    away_team: Optional[str] = None
    home_score: Optional[int] = None
    away_score: Optional[int] = None
    camera_perspective: Optional[str] = None
    language: Optional[str] = None
    confidence: float = 1.0
    is_primary: bool = True
    is_verified: bool = False
    evidence: Dict[str, Any] = field(default_factory=dict)
    raw_response: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_confidence(self.confidence)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoAnalysis:
    video_id: UUID
    executive_summary: str
    run_id: Optional[UUID] = None
    id: UUID = field(default_factory=uuid4)
    title: Optional[str] = None
    tactical_summary: Optional[str] = None
    key_findings: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[Any] = field(default_factory=list)
    raw_output: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    is_latest: bool = True

    def __post_init__(self) -> None:
        _check_confidence(self.confidence)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoSegment:
    video_id: UUID
    label: str
    start_s: float
    end_s: float
    segment_type: str = "phase_of_play"
    run_id: Optional[UUID] = None
    id: UUID = field(default_factory=uuid4)
    summary: Optional[str] = None
    confidence: float = 1.0
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.segment_type not in SEGMENT_TYPES:
            raise ValueError(f"unknown segment_type: {self.segment_type!r}")
        _check_time_range(self.start_s, self.end_s)
        _check_confidence(self.confidence)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoEvent:
    video_id: UUID
    event_type: str
    start_s: float
    end_s: float
    team: str = "unknown"
    confidence: float = 1.0
    source: str = "video_model"
    status: str = "suggested"
    run_id: Optional[UUID] = None
    segment_id: Optional[UUID] = None
    id: UUID = field(default_factory=uuid4)
    description: Optional[str] = None
    note: str = ""
    clip_uri: Optional[str] = None
    thumbnail_uri: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.team not in EVENT_TEAMS:
            raise ValueError(f"unknown team: {self.team!r}")
        if self.source not in EVENT_SOURCES:
            raise ValueError(f"unknown source: {self.source!r}")
        if self.status not in EVENT_STATUSES:
            raise ValueError(f"unknown status: {self.status!r}")
        _check_time_range(self.start_s, self.end_s)
        _check_confidence(self.confidence)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EventCorrection:
    event_id: UUID
    action: str
    id: UUID = field(default_factory=uuid4)
    old_payload: Optional[Dict[str, Any]] = None
    new_payload: Optional[Dict[str, Any]] = None
    reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.action not in CORRECTION_ACTIONS:
            raise ValueError(f"unknown action: {self.action!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrackingFrame:
    video_id: UUID
    frame_idx: int
    time_s: float
    run_id: Optional[UUID] = None
    ball_x: Optional[float] = None
    ball_y: Optional[float] = None
    possession_team: Optional[str] = None
    frame_image_uri: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: Optional[int] = None


@dataclass
class TrackingDetection:
    frame_id: int
    video_id: UUID
    entity_type: str
    team: str = "unknown"
    track_id: Optional[int] = None
    player_label: Optional[str] = None
    x: Optional[float] = None
    y: Optional[float] = None
    bbox_x1: Optional[float] = None
    bbox_y1: Optional[float] = None
    bbox_x2: Optional[float] = None
    bbox_y2: Optional[float] = None
    confidence: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.entity_type not in ENTITY_TYPES:
            raise ValueError(f"unknown entity_type: {self.entity_type!r}")
        if self.team not in EVENT_TEAMS:
            raise ValueError(f"unknown team: {self.team!r}")
        _check_confidence(self.confidence)


@dataclass
class VideoEmbedding:
    video_id: UUID
    target_type: str
    content_text: str
    embedding_model: str
    embedding: List[float]
    run_id: Optional[UUID] = None
    target_id: Optional[UUID] = None
    start_s: Optional[float] = None
    end_s: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: UUID = field(default_factory=uuid4)

    def __post_init__(self) -> None:
        if self.target_type not in EMBEDDING_TARGET_TYPES:
            raise ValueError(f"unknown target_type: {self.target_type!r}")
        _check_time_range(self.start_s, self.end_s)


@dataclass
class MatchRecord:
    match_id: str
    title: Optional[str] = None
    fps: float = 25.0
    duration_s: Optional[float] = None
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    data_dir: Optional[str] = None
    tracking_uri: Optional[str] = None
    truth_uri: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchTrackingRow:
    match_id: str
    frame: int
    time_s: float
    team: str
    player_id: str
    x: float
    y: float
    id: Optional[int] = None


@dataclass
class MatchFrame:
    match_id: str
    frame_idx: int
    image_uri: str
    time_s: Optional[float] = None
    id: Optional[int] = None


@dataclass
class DataAsset:
    asset_type: str
    uri: str
    match_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    id: UUID = field(default_factory=uuid4)

    def __post_init__(self) -> None:
        if self.asset_type not in ASSET_TYPES:
            raise ValueError(f"unknown asset_type: {self.asset_type!r}")
