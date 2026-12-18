"""In-memory event log shown in the web UI and useful when debugging a rig."""

from __future__ import annotations

import itertools
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class Event:
    seq: int
    time: str
    kind: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "time": self.time, "kind": self.kind, "message": self.message, "data": self.data}


class EventLog:
    """Bounded, thread-safe log. ``since`` lets clients poll for new events."""

    def __init__(self, capacity: int = 500) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._events: deque[Event] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._counter = itertools.count(1)

    def emit(self, kind: str, message: str, **data: Any) -> Event:
        with self._lock:
            event = Event(
                seq=next(self._counter),
                time=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                kind=kind,
                message=message,
                data=data,
            )
            self._events.append(event)
            return event

    def since(self, seq: int = 0, kind: str | None = None, limit: int = 100) -> list[Event]:
        with self._lock:
            items = [e for e in self._events if e.seq > seq and (kind is None or e.kind == kind)]
        return items[-limit:]

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)
