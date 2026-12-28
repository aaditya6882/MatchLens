from uuid import uuid4

from django.contrib.postgres.fields import ArrayField
from django.contrib.postgres.indexes import GinIndex
from django.db import models
from django.db.models import F, Q
from pgvector.django import HnswIndex, VectorField


class Video(models.Model):
    class SourceType(models.TextChoices):
        UPLOAD = "upload"
        URL = "url"
        STREAM = "stream"
        LOCAL = "local"

    class Status(models.TextChoices):
        PENDING = "pending"
        PROCESSING = "processing"
        IDENTIFIED = "identified"
        ANALYZED = "analyzed"
        FAILED = "failed"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    external_match_id = models.TextField(null=True, blank=True)
    title = models.TextField(null=True, blank=True)
    source_uri = models.TextField()
    source_type = models.CharField(max_length=16, choices=SourceType.choices, default=SourceType.UPLOAD)
    checksum_sha256 = models.TextField(null=True, blank=True)
    duration_s = models.FloatField(null=True, blank=True)
    fps = models.FloatField(null=True, blank=True)
    width_px = models.IntegerField(null=True, blank=True)
    height_px = models.IntegerField(null=True, blank=True)
    codec = models.TextField(null=True, blank=True)
    file_size_bytes = models.BigIntegerField(null=True, blank=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    error_message = models.TextField(null=True, blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "videos"
        indexes = [
            models.Index(fields=["status"], name="idx_videos_status"),
            models.Index(
                fields=["external_match_id"],
                condition=Q(external_match_id__isnull=False),
                name="idx_videos_external_match_id",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(source_type__in=["upload", "url", "stream", "local"]),
                name="chk_videos_source_type",
            ),
            models.CheckConstraint(
                condition=Q(status__in=["pending", "processing", "identified", "analyzed", "failed"]),
                name="chk_videos_status",
            ),
            models.UniqueConstraint(
                fields=["checksum_sha256"],
                condition=Q(checksum_sha256__isnull=False),
                name="uq_videos_checksum",
            ),
            models.CheckConstraint(
                condition=Q(duration_s__isnull=True) | Q(duration_s__gte=0),
                name="chk_videos_duration",
            ),
            models.CheckConstraint(
                condition=Q(fps__isnull=True) | Q(fps__gt=0),
                name="chk_videos_fps",
            ),
            models.CheckConstraint(
                condition=Q(width_px__isnull=True) | Q(width_px__gt=0),
                name="chk_videos_width",
            ),
            models.CheckConstraint(
                condition=Q(height_px__isnull=True) | Q(height_px__gt=0),
                name="chk_videos_height",
            ),
            models.CheckConstraint(
                condition=Q(file_size_bytes__isnull=True) | Q(file_size_bytes__gte=0),
                name="chk_videos_file_size",
            ),
        ]

    def __str__(self):
        return self.title or str(self.id)


class AnalysisRun(models.Model):
    class RunType(models.TextChoices):
        IDENTIFY = "identify"
        FULL_ANALYSIS = "full_analysis"
        EVENT_DETECTION = "event_detection"
        TRACKING = "tracking"
        TACTICAL_QA = "tactical_qa"
        EMBEDDING = "embedding"

    class Status(models.TextChoices):
        QUEUED = "queued"
        RUNNING = "running"
        COMPLETED = "completed"
        FAILED = "failed"
        CANCELLED = "cancelled"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="analysis_runs")
    run_type = models.CharField(max_length=32, choices=RunType.choices)
    agent_name = models.TextField()
    model_name = models.TextField()
    prompt_version = models.TextField(null=True, blank=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.QUEUED)
    input_params = models.JSONField(default=dict)
    tool_trace = models.JSONField(default=list)
    token_usage = models.JSONField(default=dict)
    latency_ms = models.IntegerField(null=True, blank=True)
    error_message = models.TextField(null=True, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "analysis_runs"
        indexes = [
            models.Index(fields=["video", "-created_at"], name="idx_analysis_runs_v_created"),
            models.Index(fields=["status"], name="idx_analysis_runs_status"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(
                    run_type__in=[
                        "identify",
                        "full_analysis",
                        "event_detection",
                        "tracking",
                        "tactical_qa",
                        "embedding",
                    ]
                ),
                name="chk_analysis_runs_type",
            ),
            models.CheckConstraint(
                condition=Q(status__in=["queued", "running", "completed", "failed", "cancelled"]),
                name="chk_analysis_runs_status",
            ),
            models.CheckConstraint(
                condition=Q(latency_ms__isnull=True) | Q(latency_ms__gte=0),
                name="chk_analysis_runs_latency",
            ),
        ]


class VideoIdentification(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="identifications")
    run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="identifications",
    )
    sport = models.TextField(default="football")
    competition = models.TextField(null=True, blank=True)
    season = models.TextField(null=True, blank=True)
    match_date = models.DateField(null=True, blank=True)
    venue = models.TextField(null=True, blank=True)
    home_team = models.TextField(null=True, blank=True)
    away_team = models.TextField(null=True, blank=True)
    home_score = models.IntegerField(null=True, blank=True)
    away_score = models.IntegerField(null=True, blank=True)
    camera_perspective = models.TextField(null=True, blank=True)
    language = models.TextField(null=True, blank=True)
    confidence = models.FloatField(default=1.0)
    is_primary = models.BooleanField(default=True)
    is_verified = models.BooleanField(default=False)
    evidence = models.JSONField(default=dict)
    raw_response = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "video_identifications"
        indexes = [
            models.Index(fields=["home_team", "away_team"], name="idx_video_ident_teams"),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["video"],
                condition=Q(is_primary=True),
                name="uq_video_identifications_primary",
            ),
            models.CheckConstraint(
                condition=Q(confidence__gte=0, confidence__lte=1),
                name="chk_video_identifications_confidence",
            ),
            models.CheckConstraint(
                condition=Q(home_score__isnull=True) | Q(home_score__gte=0),
                name="chk_video_identifications_home_score",
            ),
            models.CheckConstraint(
                condition=Q(away_score__isnull=True) | Q(away_score__gte=0),
                name="chk_video_identifications_away_score",
            ),
        ]


class VideoAnalysis(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="analyses")
    run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="analyses",
    )
    title = models.TextField(null=True, blank=True)
    executive_summary = models.TextField()
    tactical_summary = models.TextField(null=True, blank=True)
    key_findings = models.JSONField(default=list)
    metrics = models.JSONField(default=dict)
    recommendations = models.JSONField(default=list)
    raw_output = models.JSONField(default=dict)
    confidence = models.FloatField(default=1.0)
    is_latest = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "video_analyses"
        indexes = [
            models.Index(fields=["video", "-created_at"], name="idx_video_analyses_v_created"),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=["video"],
                condition=Q(is_latest=True),
                name="uq_video_analyses_latest",
            ),
            models.CheckConstraint(
                condition=Q(confidence__gte=0, confidence__lte=1),
                name="chk_video_analyses_confidence",
            ),
        ]


class VideoSegment(models.Model):
    class SegmentType(models.TextChoices):
        SCENE = "scene"
        PHASE_OF_PLAY = "phase_of_play"
        HIGHLIGHT = "highlight"
        TACTICAL_PATTERN = "tactical_pattern"
        CHAPTER = "chapter"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="segments")
    run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="segments",
    )
    segment_type = models.CharField(
        max_length=32,
        choices=SegmentType.choices,
        default=SegmentType.PHASE_OF_PLAY,
    )
    label = models.TextField()
    summary = models.TextField(null=True, blank=True)
    start_s = models.FloatField()
    end_s = models.FloatField()
    confidence = models.FloatField(default=1.0)
    tags = ArrayField(models.TextField(), default=list)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "video_segments"
        indexes = [
            models.Index(fields=["video", "start_s", "end_s"], name="idx_video_segments_video_time"),
            GinIndex(fields=["tags"], name="idx_video_segments_tags"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(
                    segment_type__in=[
                        "scene",
                        "phase_of_play",
                        "highlight",
                        "tactical_pattern",
                        "chapter",
                    ]
                ),
                name="chk_video_segments_type",
            ),
            models.CheckConstraint(condition=Q(start_s__gte=0), name="chk_video_segments_start"),
            models.CheckConstraint(
                condition=Q(end_s__gte=F("start_s")),
                name="chk_video_segments_time_order",
            ),
            models.CheckConstraint(
                condition=Q(confidence__gte=0, confidence__lte=1),
                name="chk_video_segments_confidence",
            ),
        ]


class VideoEvent(models.Model):
    class Team(models.TextChoices):
        HOME = "home"
        AWAY = "away"
        UNKNOWN = "unknown"

    class Source(models.TextChoices):
        VIDEO_MODEL = "video_model"
        RULES = "rules"
        COACH = "coach"
        GROUND_TRUTH = "ground_truth"

    class Status(models.TextChoices):
        SUGGESTED = "suggested"
        CONFIRMED = "confirmed"
        EDITED = "edited"
        REJECTED = "rejected"
        ADDED = "added"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="events")
    run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="events",
    )
    segment = models.ForeignKey(
        VideoSegment,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="events",
    )
    event_type = models.TextField()
    team = models.CharField(max_length=16, choices=Team.choices, default=Team.UNKNOWN)
    start_s = models.FloatField()
    end_s = models.FloatField()
    confidence = models.FloatField(default=1.0)
    source = models.CharField(max_length=16, choices=Source.choices, default=Source.VIDEO_MODEL)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.SUGGESTED)
    description = models.TextField(null=True, blank=True)
    note = models.TextField(default="")
    clip_uri = models.TextField(null=True, blank=True)
    thumbnail_uri = models.TextField(null=True, blank=True)
    attributes = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "video_events"
        indexes = [
            models.Index(fields=["video", "start_s"], name="idx_video_events_video_time"),
            models.Index(
                fields=["video", "event_type", "team"],
                condition=~Q(status="rejected"),
                name="idx_video_events_type_team",
            ),
            GinIndex(fields=["attributes"], name="idx_video_events_attributes"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(team__in=["home", "away", "unknown"]),
                name="chk_video_events_team",
            ),
            models.CheckConstraint(
                condition=Q(source__in=["video_model", "rules", "coach", "ground_truth"]),
                name="chk_video_events_source",
            ),
            models.CheckConstraint(
                condition=Q(status__in=["suggested", "confirmed", "edited", "rejected", "added"]),
                name="chk_video_events_status",
            ),
            models.CheckConstraint(condition=Q(start_s__gte=0), name="chk_video_events_start"),
            models.CheckConstraint(
                condition=Q(end_s__gte=F("start_s")),
                name="chk_video_events_time_order",
            ),
            models.CheckConstraint(
                condition=Q(confidence__gte=0, confidence__lte=1),
                name="chk_video_events_confidence",
            ),
        ]


class EventCorrection(models.Model):
    class Action(models.TextChoices):
        CONFIRM = "confirm"
        REJECT = "reject"
        EDIT = "edit"
        ADD = "add"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    event = models.ForeignKey(VideoEvent, on_delete=models.CASCADE, related_name="corrections")
    action = models.CharField(max_length=16, choices=Action.choices)
    old_payload = models.JSONField(null=True, blank=True)
    new_payload = models.JSONField(null=True, blank=True)
    reason = models.TextField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "event_corrections"
        indexes = [
            models.Index(fields=["event", "created_at"], name="idx_event_corrections_event"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(action__in=["confirm", "reject", "edit", "add"]),
                name="chk_event_corrections_action",
            ),
        ]


class TrackingFrame(models.Model):
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="tracking_frames")
    run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="tracking_frames",
    )
    frame_idx = models.IntegerField()
    time_s = models.FloatField()
    ball_x = models.FloatField(null=True, blank=True)
    ball_y = models.FloatField(null=True, blank=True)
    possession_team = models.CharField(max_length=16, null=True, blank=True)
    frame_image_uri = models.TextField(null=True, blank=True)
    metadata = models.JSONField(default=dict)

    class Meta:
        db_table = "tracking_frames"
        constraints = [
            models.UniqueConstraint(fields=["video", "frame_idx"], name="uq_tracking_frames_video_frame"),
            models.CheckConstraint(condition=Q(frame_idx__gte=0), name="chk_tracking_frames_frame"),
            models.CheckConstraint(condition=Q(time_s__gte=0), name="chk_tracking_frames_time"),
            models.CheckConstraint(
                condition=Q(possession_team__isnull=True)
                | Q(possession_team__in=["home", "away", "contested"]),
                name="chk_tracking_frames_possession",
            ),
        ]
        indexes = [
            models.Index(fields=["video", "time_s"], name="idx_tracking_frames_video_time"),
        ]


class TrackingDetection(models.Model):
    class EntityType(models.TextChoices):
        PLAYER = "player"
        GOALKEEPER = "goalkeeper"
        REFEREE = "referee"
        BALL = "ball"
        OTHER = "other"

    id = models.BigAutoField(primary_key=True)
    frame = models.ForeignKey(TrackingFrame, on_delete=models.CASCADE, related_name="detections")
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="tracking_detections")
    track_id = models.IntegerField(null=True, blank=True)
    entity_type = models.CharField(max_length=16, choices=EntityType.choices)
    team = models.CharField(max_length=16, choices=VideoEvent.Team.choices, default=VideoEvent.Team.UNKNOWN)
    player_label = models.TextField(null=True, blank=True)
    x = models.FloatField(null=True, blank=True)
    y = models.FloatField(null=True, blank=True)
    bbox_x1 = models.FloatField(null=True, blank=True)
    bbox_y1 = models.FloatField(null=True, blank=True)
    bbox_x2 = models.FloatField(null=True, blank=True)
    bbox_y2 = models.FloatField(null=True, blank=True)
    confidence = models.FloatField(null=True, blank=True)
    attributes = models.JSONField(default=dict)

    class Meta:
        db_table = "tracking_detections"
        indexes = [
            models.Index(
                fields=["video", "track_id"],
                condition=Q(track_id__isnull=False),
                name="idx_track_detections_v_track",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(
                    entity_type__in=["player", "goalkeeper", "referee", "ball", "other"]
                ),
                name="chk_tracking_detections_entity",
            ),
            models.CheckConstraint(
                condition=Q(team__in=["home", "away", "unknown"]),
                name="chk_tracking_detections_team",
            ),
            models.CheckConstraint(
                condition=Q(confidence__isnull=True)
                | Q(confidence__gte=0, confidence__lte=1),
                name="chk_tracking_detections_confidence",
            ),
        ]


class VideoEmbedding(models.Model):
    class TargetType(models.TextChoices):
        ANALYSIS = "analysis"
        SEGMENT = "segment"
        EVENT = "event"
        FRAME = "frame"
        TRANSCRIPT = "transcript"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="embeddings")
    run = models.ForeignKey(
        AnalysisRun,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="embeddings",
    )
    target_type = models.CharField(max_length=16, choices=TargetType.choices)
    target_id = models.UUIDField(null=True, blank=True)
    content_text = models.TextField()
    start_s = models.FloatField(null=True, blank=True)
    end_s = models.FloatField(null=True, blank=True)
    embedding_model = models.TextField()
    embedding = VectorField(dimensions=1536)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "video_embeddings"
        indexes = [
            models.Index(fields=["video", "target_type"], name="idx_video_embed_v_target"),
            HnswIndex(
                name="idx_video_embed_hnsw",
                fields=["embedding"],
                opclasses=["vector_cosine_ops"],
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(
                    target_type__in=["analysis", "segment", "event", "frame", "transcript"]
                ),
                name="chk_video_embeddings_target",
            ),
            models.CheckConstraint(
                condition=Q(start_s__isnull=True) | Q(start_s__gte=0),
                name="chk_video_embeddings_start",
            ),
            models.CheckConstraint(
                condition=Q(end_s__isnull=True) | Q(end_s__gte=0),
                name="chk_video_embeddings_end",
            ),
            models.CheckConstraint(
                condition=Q(start_s__isnull=True)
                | Q(end_s__isnull=True)
                | Q(end_s__gte=F("start_s")),
                name="chk_video_embeddings_time_order",
            ),
        ]


class MatchRecord(models.Model):
    match_id = models.TextField(primary_key=True)
    title = models.TextField(null=True, blank=True)
    fps = models.FloatField(default=25.0)
    duration_s = models.FloatField(null=True, blank=True)
    pitch_length_m = models.FloatField(default=105.0)
    pitch_width_m = models.FloatField(default=68.0)
    data_dir = models.TextField(null=True, blank=True)
    tracking_uri = models.TextField(null=True, blank=True)
    truth_uri = models.TextField(null=True, blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "matches"
        constraints = [
            models.CheckConstraint(condition=Q(fps__gt=0), name="chk_matches_fps"),
            models.CheckConstraint(
                condition=Q(duration_s__isnull=True) | Q(duration_s__gte=0),
                name="chk_matches_duration",
            ),
            models.CheckConstraint(condition=Q(pitch_length_m__gt=0), name="chk_matches_pitch_length"),
            models.CheckConstraint(condition=Q(pitch_width_m__gt=0), name="chk_matches_pitch_width"),
        ]

    def __str__(self):
        return self.title or self.match_id


class MatchTrackingRow(models.Model):
    class Team(models.TextChoices):
        HOME = "home"
        AWAY = "away"
        BALL = "ball"

    id = models.BigAutoField(primary_key=True)
    match = models.ForeignKey(MatchRecord, on_delete=models.CASCADE, related_name="tracking_rows")
    frame = models.IntegerField()
    time_s = models.FloatField()
    team = models.CharField(max_length=8, choices=Team.choices)
    player_id = models.TextField()
    x = models.FloatField()
    y = models.FloatField()

    class Meta:
        db_table = "match_tracking"
        indexes = [
            models.Index(fields=["match", "frame"], name="idx_match_tracking_match_frame"),
            models.Index(fields=["match", "time_s"], name="idx_match_tracking_match_time"),
            models.Index(fields=["match", "player_id"], name="idx_match_tracking_player"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(team__in=["home", "away", "ball"]),
                name="chk_match_tracking_team",
            ),
            models.CheckConstraint(condition=Q(frame__gte=0), name="chk_match_tracking_frame"),
            models.CheckConstraint(condition=Q(time_s__gte=0), name="chk_match_tracking_time"),
        ]


class MatchEvent(models.Model):
    class EventType(models.TextChoices):
        SHOT = "shot"
        ATTACK = "attack"
        KEY_PASSAGE = "key_passage"

    class Team(models.TextChoices):
        HOME = "home"
        AWAY = "away"

    class Source(models.TextChoices):
        RULES = "rules"
        VIDEO_MODEL = "video_model"
        COACH = "coach"
        GROUND_TRUTH = "ground_truth"

    class Status(models.TextChoices):
        SUGGESTED = "suggested"
        CONFIRMED = "confirmed"
        EDITED = "edited"
        REJECTED = "rejected"
        ADDED = "added"

    id = models.BigAutoField(primary_key=True)
    match = models.ForeignKey(MatchRecord, on_delete=models.CASCADE, related_name="events")
    event_type = models.CharField(max_length=32, choices=EventType.choices, db_column="type")
    team = models.CharField(max_length=8, choices=Team.choices)
    start_s = models.FloatField()
    end_s = models.FloatField()
    confidence = models.FloatField(default=1.0)
    source = models.CharField(max_length=16, choices=Source.choices, default=Source.RULES)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.SUGGESTED)
    note = models.TextField(default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "match_events"
        indexes = [
            models.Index(fields=["match", "start_s"], name="idx_match_events_match_start"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(event_type__in=["shot", "attack", "key_passage"]),
                name="chk_match_events_type",
            ),
            models.CheckConstraint(
                condition=Q(team__in=["home", "away"]),
                name="chk_match_events_team",
            ),
            models.CheckConstraint(
                condition=Q(source__in=["rules", "video_model", "coach", "ground_truth"]),
                name="chk_match_events_source",
            ),
            models.CheckConstraint(
                condition=Q(status__in=["suggested", "confirmed", "edited", "rejected", "added"]),
                name="chk_match_events_status",
            ),
            models.CheckConstraint(condition=Q(start_s__gte=0), name="chk_match_events_start"),
            models.CheckConstraint(
                condition=Q(end_s__gte=F("start_s")),
                name="chk_match_events_time_order",
            ),
            models.CheckConstraint(
                condition=Q(confidence__gte=0, confidence__lte=1),
                name="chk_match_events_confidence",
            ),
        ]


class MatchEventCorrection(models.Model):
    class Action(models.TextChoices):
        CONFIRM = "confirm"
        REJECT = "reject"
        EDIT = "edit"
        ADD = "add"

    id = models.BigAutoField(primary_key=True)
    event = models.ForeignKey(MatchEvent, on_delete=models.CASCADE, related_name="corrections")
    action = models.CharField(max_length=16, choices=Action.choices)
    old_json = models.JSONField(null=True, blank=True)
    new_json = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "match_event_corrections"
        indexes = [
            models.Index(fields=["event", "created_at"], name="idx_match_event_corr_event"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(action__in=["confirm", "reject", "edit", "add"]),
                name="chk_match_event_corrections_action",
            ),
        ]


class MatchFrame(models.Model):
    id = models.BigAutoField(primary_key=True)
    match = models.ForeignKey(MatchRecord, on_delete=models.CASCADE, related_name="frames")
    frame_idx = models.IntegerField()
    time_s = models.FloatField(null=True, blank=True)
    image_uri = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "match_frames"
        constraints = [
            models.UniqueConstraint(fields=["match", "frame_idx"], name="uq_match_frames_match_idx"),
            models.CheckConstraint(condition=Q(frame_idx__gte=0), name="chk_match_frames_frame"),
            models.CheckConstraint(
                condition=Q(time_s__isnull=True) | Q(time_s__gte=0),
                name="chk_match_frames_time",
            ),
        ]


class DataAsset(models.Model):
    class AssetType(models.TextChoices):
        INCOMING = "incoming"
        CLIP = "clip"
        LABEL = "label"
        FRAME = "frame"
        TRACKING_CSV = "tracking_csv"
        TRUTH_CSV = "truth_csv"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    match = models.ForeignKey(
        MatchRecord,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="assets",
    )
    asset_type = models.CharField(max_length=16, choices=AssetType.choices)
    uri = models.TextField(unique=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "data_assets"
        indexes = [
            models.Index(fields=["match", "asset_type"], name="idx_data_assets_match_type"),
        ]
        constraints = [
            models.CheckConstraint(
                condition=Q(
                    asset_type__in=[
                        "incoming",
                        "clip",
                        "label",
                        "frame",
                        "tracking_csv",
                        "truth_csv",
                    ]
                ),
                name="chk_data_assets_type",
            ),
        ]
