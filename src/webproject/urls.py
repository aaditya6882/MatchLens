"""Top-level MatchLens routes."""

from django.urls import include, path

urlpatterns = [
    path("", include("src.webapp.routes.urls")),
]
