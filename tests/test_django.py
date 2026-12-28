from django.test import TestCase
from django.urls import reverse

from src.webapp.models import AnalysisRun, MatchRecord, MatchTrackingRow, Video


class HealthEndpointTests(TestCase):
    def test_health_endpoint_returns_service_status(self):
        response = self.client.get(reverse("health"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"service": "MatchLens", "status": "ok"},
        )

    def test_orm_persists_video_and_match_data(self):
        video = Video.objects.create(source_uri="data/incoming/match.mp4")
        AnalysisRun.objects.create(
            video=video,
            run_type=AnalysisRun.RunType.IDENTIFY,
            agent_name="identifier",
            model_name="test-model",
        )
        match = MatchRecord.objects.create(match_id="orm-test")
        MatchTrackingRow.objects.create(
            match=match,
            frame=0,
            time_s=0,
            team=MatchTrackingRow.Team.HOME,
            player_id="home_1",
            x=0,
            y=0,
        )

        self.assertEqual(video.analysis_runs.count(), 1)
        self.assertEqual(match.tracking_rows.get().player_id, "home_1")
