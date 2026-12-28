"""MatchLens application routes."""

from django.urls import path

from src.webapp.controllers.health_controller import health

urlpatterns = [
    path("health/", health, name="health"),
]
