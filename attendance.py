# -*- coding: utf-8 -*-
"""Entry/exit decision logic (independent of camera and images, easy to test)."""
import csv
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import config
from excel_log import ENTRY, EXIT, Event, ExcelLog, ExcelLogError

REGISTERED = "registered"
TOO_SOON = "too_soon"


@dataclass
class Result:
    status: str
    event: Optional[Event] = None
    wait: float = 0.0
    pending: bool = False   # True = not written to Excel yet, waiting in the queue


GATES = ("auto", "entry", "exit")


class AttendanceTracker:
    def __init__(self, log: ExcelLog, gate: str = "auto") -> None:
        """gate: "auto" = alternate Entry/Exit per person (one camera for both directions);
        "entry" / "exit" = this camera watches only the entry lane / only the exit lane (typical for parking)."""
        if gate not in GATES:
            raise ValueError(f"gate must be one of {GATES}")
        self.log = log
        self.gate = gate
        self.last_event = {}    # id -> (datetime, kind)
        self.streak = {}        # id -> number of consecutive frames recognized
        self.last_seen = {}     # id -> time the person was last seen
        self.needs_leave = {}   # id -> after a record, no new record until the person has left the view
        self.absent = set()     # ids that were missing in at least one frame since they were last seen
        self.pending = []
        self.last_error = ""

    def load_state(self, events) -> None:
        """Restore each person's last record from Excel (so entry/exit stays correct after a restart)."""
        for e in sorted(events, key=lambda ev: ev.dt):
            self.last_event[e.person_id] = (e.dt, e.kind)

    def next_kind(self, pid: str, now: datetime) -> str:
        if self.gate == "entry":
            return ENTRY
        if self.gate == "exit":
            return EXIT
        last = self.last_event.get(pid)
        if last is None or last[0].date() != now.date() or last[1] == EXIT:
            return ENTRY
        return EXIT

    def update_frame(self, ids, now: datetime, confirm_frames: int = None):
        """Update the stability counters with the IDs seen in this frame; return the IDs ready to be logged.
        confirm_frames=1 is used with multi-frame passages (the passage already required several frames)."""
        confirm = config.CONFIRM_FRAMES if confirm_frames is None else confirm_frames
        ids = set(ids)
        for pid in list(self.streak):
            if pid not in ids:
                del self.streak[pid]
        for pid in self.last_seen:
            if pid not in ids:
                self.absent.add(pid)
        ready = []
        for pid in ids:
            prev = self.last_seen.get(pid)
            # "left the view" = really missing from frames for LEAVE_SECONDS (not just a slow frame rate)
            # (or the program saw no frames at all for a long time)
            gap = (now - prev).total_seconds() if prev is not None else 0.0
            if self.needs_leave.get(pid) and prev is not None and (
                    (pid in self.absent and gap >= config.LEAVE_SECONDS) or gap >= max(10 * config.LEAVE_SECONDS, 10.0)):
                self.needs_leave[pid] = False
            self.absent.discard(pid)
            self.last_seen[pid] = now
            self.streak[pid] = self.streak.get(pid, 0) + 1
            if self.streak[pid] >= confirm and not self.needs_leave.get(pid):
                ready.append(pid)
        return ready

    def register(self, pid: str, name: str, score: float, now: datetime) -> Result:
        last = self.last_event.get(pid)
        if last is not None:
            delta = (now - last[0]).total_seconds()
            if 0 <= delta < config.MIN_GAP_SECONDS:
                return Result(TOO_SOON, wait=config.MIN_GAP_SECONDS - delta)
        event = Event(pid, name, now.replace(microsecond=0), self.next_kind(pid, now), score)
        self.last_event[pid] = (event.dt, event.kind)
        self.needs_leave[pid] = True
        self.streak.pop(pid, None)
        self.pending.append(event)
        ok = self.flush_pending()
        return Result(REGISTERED, event=event, pending=not ok)

    def flush_pending(self) -> bool:
        if not self.pending:
            return True
        try:
            self.log.append_events(list(self.pending))
        except ExcelLogError as exc:
            self.last_error = str(exc)
            return False
        self.pending.clear()
        self.last_error = ""
        return True

    def dump_pending_csv(self, path) -> None:
        """Last resort: if Excel was never writable, the pending events are saved to a CSV file."""
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["person_id", "name", "datetime", "kind", "score"])
            for e in self.pending:
                w.writerow([e.person_id, e.name, e.dt.isoformat(sep=" "), e.kind, f"{e.score:.3f}"])
