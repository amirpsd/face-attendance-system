# -*- coding: utf-8 -*-
"""Entry/exit logging to an Excel file (sheet "Log"), an automatic daily report (sheet "Summary") and the
passages that a person should check (sheet "Review": uncertain or unknown faces, with a photo file)."""
import os
import time as time_mod
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from jalali import jalali_str

ENTRY = "Entry"
EXIT = "Exit"
LOG_SHEET = "Log"
SUMMARY_SHEET = "Summary"
REVIEW_SHEET = "Review"
REVIEW_HEADERS = ["Date (Gregorian)", "Date (Jalali)", "Time", "Status", "Best guess ID", "Best guess name",
                  "Similarity", "Frames", "Reason", "Photo", "Checked by"]
LOG_HEADERS = ["ID", "Name", "Date (Gregorian)", "Date (Jalali)", "Time", "Type", "Similarity"]
SUMMARY_HEADERS = ["ID", "Name", "Date (Jalali)", "Date (Gregorian)", "First entry",
                   "Last exit", "Total presence", "Status"]
STATUS_OK = "Complete"
STATUS_OPEN = "No exit recorded"


class ExcelLogError(Exception):
    pass


@dataclass
class ReviewItem:
    dt: datetime
    status: str             # "review" or "unknown"
    person_id: str
    name: str
    score: float
    frames: int
    reason: str
    photo: str              # file name relative to the project folder


class _FileLock:
    """Simple cross-process lock (two cameras, e.g. entry and exit lane, may write the same Excel file)."""

    def __init__(self, path: Path, timeout: float = 10.0, stale: float = 60.0) -> None:
        self.path, self.timeout, self.stale = Path(path), timeout, stale
        self.fd = None

    def __enter__(self):
        deadline = time_mod.time() + self.timeout
        while True:
            try:
                self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                try:
                    if time_mod.time() - self.path.stat().st_mtime > self.stale:
                        os.remove(self.path)   # left behind by a crashed process
                        continue
                except OSError:
                    pass
                if time_mod.time() > deadline:
                    raise ExcelLogError(f"{self.path.name} is locked by another running copy of the program.")
                time_mod.sleep(0.1)

    def __exit__(self, *exc):
        try:
            os.close(self.fd)
            os.remove(self.path)
        except OSError:
            pass


@dataclass
class Event:
    person_id: str
    name: str
    dt: datetime
    kind: str          # ENTRY or EXIT
    score: float = 0.0


# ---------------------------------------------------------------- helpers
def _parse_date(v) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return datetime.strptime(str(v).strip(), "%Y-%m-%d").date()


def _parse_time(v) -> time:
    if isinstance(v, datetime):
        return v.time().replace(microsecond=0)
    if isinstance(v, time):
        return v.replace(microsecond=0)
    if isinstance(v, timedelta):
        secs = int(v.total_seconds()) % 86400
        return time(secs // 3600, (secs % 3600) // 60, secs % 60)
    return datetime.strptime(str(v).strip(), "%H:%M:%S").time()


def format_duration(td: timedelta) -> str:
    total = int(td.total_seconds())
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def summarize(events):
    """Daily report: for each (day, person) the first entry, last exit and total time present."""
    groups = defaultdict(list)
    for e in events:
        groups[(e.dt.date(), e.person_id)].append(e)
    rows = []
    for (day, pid) in sorted(groups):
        evs = sorted(groups[(day, pid)], key=lambda e: e.dt)
        first_in = next((e.dt for e in evs if e.kind == ENTRY), None)
        last_out = next((e.dt for e in reversed(evs) if e.kind == EXIT), None)
        total, open_in = timedelta(), None
        for e in evs:
            if e.kind == ENTRY:
                if open_in is None:
                    open_in = e.dt
            elif open_in is not None:
                total += e.dt - open_in
                open_in = None
        rows.append([
            pid, evs[-1].name, jalali_str(day), day.strftime("%Y-%m-%d"),
            first_in.strftime("%H:%M:%S") if first_in else "",
            last_out.strftime("%H:%M:%S") if last_out else "",
            format_duration(total),
            STATUS_OPEN if open_in is not None else STATUS_OK,
        ])
    return rows


def _style_sheet(ws, headers, widths):
    ws.freeze_panes = "A2"
    fill = PatternFill("solid", start_color="1F4E78")
    for col, title in enumerate(headers, start=1):
        c = ws.cell(row=1, column=col, value=title)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = fill
        c.alignment = Alignment(horizontal="center", vertical="center")
    for col, w in enumerate(widths, start=1):
        ws.column_dimensions[chr(64 + col)].width = w


def _new_workbook() -> Workbook:
    wb = Workbook()
    log = wb.active
    log.title = LOG_SHEET
    _style_sheet(log, LOG_HEADERS, [14, 24, 16, 16, 12, 12, 14])
    summ = wb.create_sheet(SUMMARY_SHEET)
    _style_sheet(summ, SUMMARY_HEADERS, [14, 24, 16, 16, 14, 14, 14, 16])
    _add_review_sheet(wb)
    return wb


def _add_review_sheet(wb):
    ws = wb.create_sheet(REVIEW_SHEET)
    _style_sheet(ws, REVIEW_HEADERS, [16, 14, 10, 10, 14, 22, 11, 8, 30, 40, 14])
    return ws


# ---------------------------------------------------------------- main class
class ExcelLog:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    def ensure_exists(self) -> None:
        """Create the file. If an existing file is unreadable it is renamed to *.corrupt-*.xlsx (never deleted)."""
        if self.path.exists():
            try:
                wb = load_workbook(self.path)
                ok = LOG_SHEET in wb.sheetnames and SUMMARY_SHEET in wb.sheetnames
                wb.close()
                if ok:
                    return
            except PermissionError as exc:
                raise ExcelLogError(self._locked_msg()) from exc
            except Exception:  # noqa: BLE001  (broken zip, wrong format, ...)
                pass
            backup = self.path.with_name(f"{self.path.stem}.corrupt-{datetime.now():%Y%m%d-%H%M%S}.xlsx")
            os.replace(self.path, backup)
            print(f"Warning: the previous Excel file was unreadable and was moved to {backup.name}; a new file is created.")
        wb = _new_workbook()
        self._save(wb)

    def read_events(self):
        wb = self._load()
        try:
            return self._events_from_sheet(wb[LOG_SHEET])
        finally:
            wb.close()

    def append_events(self, events) -> None:
        if not events:
            return
        with _FileLock(self.lock_path):
            wb = self._load()
            try:
                ws = wb[LOG_SHEET]
                for e in events:
                    ws.append([e.person_id, e.name, e.dt.strftime("%Y-%m-%d"), jalali_str(e.dt.date()),
                               e.dt.strftime("%H:%M:%S"), e.kind, round(float(e.score), 3)])
                self._rebuild_summary(wb)
                self._save(wb)
            finally:
                wb.close()

    def append_reviews(self, items) -> None:
        """Uncertain / unknown passages for a person to check (never counted as attendance)."""
        if not items:
            return
        with _FileLock(self.lock_path):
            wb = self._load()
            try:
                ws = wb[REVIEW_SHEET] if REVIEW_SHEET in wb.sheetnames else _add_review_sheet(wb)
                for r in items:
                    ws.append([r.dt.strftime("%Y-%m-%d"), jalali_str(r.dt.date()), r.dt.strftime("%H:%M:%S"),
                               "Needs review" if r.status == "review" else "Unknown",
                               r.person_id or "", r.name or "", round(float(r.score), 3), int(r.frames),
                               r.reason, r.photo, ""])
                self._save(wb)
            finally:
                wb.close()

    def read_reviews(self):
        wb = self._load()
        try:
            if REVIEW_SHEET not in wb.sheetnames:
                return []
            return [row for row in wb[REVIEW_SHEET].iter_rows(min_row=2, values_only=True) if row and row[0]]
        finally:
            wb.close()

    # ---------------------------------------------------------- internals
    def _locked_msg(self) -> str:
        return f"Cannot access {self.path.name} (it is probably open in Excel). Please close it."

    def _load(self):
        try:
            return load_workbook(self.path)
        except PermissionError as exc:
            raise ExcelLogError(self._locked_msg()) from exc
        except FileNotFoundError:
            self.ensure_exists()
            return load_workbook(self.path)
        except Exception as exc:  # noqa: BLE001
            raise ExcelLogError(f"Could not read {self.path.name}: {exc}") from exc

    def _save(self, wb) -> None:
        tmp = self.path.with_name(self.path.stem + ".tmp.xlsx")
        try:
            wb.save(tmp)
            os.replace(tmp, self.path)   # atomic replace: the real file is never left half-written
        except OSError as exc:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise ExcelLogError(self._locked_msg()) from exc

    @staticmethod
    def _events_from_sheet(ws):
        events = []
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or row[0] is None:
                continue
            try:
                kind = str(row[5]).strip()
                if kind not in (ENTRY, EXIT):
                    continue
                dt = datetime.combine(_parse_date(row[2]), _parse_time(row[4]))
                score = float(row[6]) if len(row) > 6 and row[6] is not None else 0.0
                events.append(Event(str(row[0]).strip(), str(row[1] or ""), dt, kind, score))
            except (ValueError, TypeError):
                continue   # manually edited / incomplete rows are ignored
        return events

    def _rebuild_summary(self, wb) -> None:
        events = self._events_from_sheet(wb[LOG_SHEET])
        ws = wb[SUMMARY_SHEET]
        if ws.max_row > 1:
            ws.delete_rows(2, ws.max_row)
        for row in summarize(events):
            ws.append(row)
