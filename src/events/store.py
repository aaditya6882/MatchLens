from typing import Iterable, Optional

from django.db import transaction

from src.events.schema import Event
from src.webapp.models import MatchEvent, MatchEventCorrection, MatchRecord


class EventStore:
    """Persist match events and coach corrections through Django's PostgreSQL ORM."""

    @staticmethod
    def _row_to_event(row: MatchEvent) -> Event:
        return Event(
            id=row.pk,
            match_id=row.match_id,
            type=row.event_type,
            team=row.team,
            start_s=row.start_s,
            end_s=row.end_s,
            confidence=row.confidence,
            source=row.source,
            status=row.status,
            note=row.note,
        )

    def add(self, event: Event, log: bool = False) -> int:
        """Insert an event. Pass log=True when a coach adds a missed event."""
        with transaction.atomic():
            match, _ = MatchRecord.objects.get_or_create(match_id=event.match_id)
            row = MatchEvent.objects.create(
                match=match,
                event_type=event.type,
                team=event.team,
                start_s=event.start_s,
                end_s=event.end_s,
                confidence=event.confidence,
                source=event.source,
                status=event.status,
                note=event.note,
            )
            event.id = row.pk
            if log:
                MatchEventCorrection.objects.create(
                    event=row,
                    action=MatchEventCorrection.Action.ADD,
                    new_json=event.to_dict(),
                )
        return row.pk

    def add_many(self, events: Iterable[Event]) -> list[int]:
        with transaction.atomic():
            return [self.add(event) for event in events]

    def get(self, event_id: int) -> Optional[Event]:
        row = MatchEvent.objects.select_related("match").filter(pk=event_id).first()
        return self._row_to_event(row) if row else None

    def list_events(
        self,
        match_id: str,
        type: Optional[str] = None,
        team: Optional[str] = None,
        include_rejected: bool = False,
    ) -> list[Event]:
        rows = MatchEvent.objects.filter(match_id=match_id)
        if type:
            rows = rows.filter(event_type=type)
        if team:
            rows = rows.filter(team=team)
        if not include_rejected:
            rows = rows.exclude(status=MatchEvent.Status.REJECTED)
        return [self._row_to_event(row) for row in rows.order_by("start_s")]

    def confirm(self, event_id: int) -> Event:
        return self._update(event_id, "confirm", status=MatchEvent.Status.CONFIRMED)

    def reject(self, event_id: int) -> Event:
        return self._update(event_id, "reject", status=MatchEvent.Status.REJECTED)

    def edit(self, event_id: int, **changes) -> Event:
        allowed = {"start_s", "end_s", "type", "team", "note"}
        invalid = set(changes) - allowed
        if invalid:
            raise ValueError(f"cannot edit fields: {sorted(invalid)}")
        return self._update(event_id, "edit", status=MatchEvent.Status.EDITED, **changes)

    def _update(self, event_id: int, action: str, **changes) -> Event:
        with transaction.atomic():
            row = (
                MatchEvent.objects.select_for_update()
                .select_related("match")
                .filter(pk=event_id)
                .first()
            )
            if row is None:
                raise KeyError(f"event {event_id} not found")

            old = self._row_to_event(row)
            updated = Event(**{**old.to_dict(), **changes})
            field_map = {"type": "event_type"}
            update_fields = []
            for name, value in changes.items():
                model_field = field_map.get(name, name)
                setattr(row, model_field, value)
                update_fields.append(model_field)
            row.save(update_fields=update_fields)
            MatchEventCorrection.objects.create(
                event=row,
                action=action,
                old_json=old.to_dict(),
                new_json=updated.to_dict(),
            )
        return updated

    def corrections(self, event_id: Optional[int] = None) -> list[dict]:
        rows = MatchEventCorrection.objects.all()
        if event_id is not None:
            rows = rows.filter(event_id=event_id)
        return list(
            rows.order_by("id").values(
                "id",
                "event_id",
                "action",
                "old_json",
                "new_json",
                "created_at",
            )
        )
