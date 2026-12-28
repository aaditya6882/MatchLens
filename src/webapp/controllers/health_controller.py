"""Thin controller for service health requests."""

from django.http import HttpResponseNotAllowed

from src.webapp.views.health_view import render_health_status


def health(request):
    """Validate and dispatch the health request."""
    if request.method != "GET":
        return HttpResponseNotAllowed(["GET"])

    return render_health_status()
