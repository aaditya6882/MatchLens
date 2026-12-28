"""View helpers for formatting MatchLens HTTP responses."""

from django.http import JsonResponse


def render_health_status():
    return JsonResponse({"service": "MatchLens", "status": "ok"})
