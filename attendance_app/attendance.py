"""Headless attendance session state, schedule evaluation, and camera loop controller."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import logging
import math
import queue
import threading
from typing import Any, Callable, Literal, Mapping, Sequence

import cv2
import numpy as np

from attendance_app.config import CameraBackend, CameraSettings, normalize_camera_source
from attendance_app.recognition import FaceEngine, MatchResult
from attendance_app.storage import (
    WEEKDAYS,
    FaceDatabaseStore,
    LegacyDatabaseError,
    ScheduleStore,
)

logger = logging.getLogger(__name__)

SessionStatus = Literal["Kelgan", "Kech qolgan", "Kelmagan", "Kutilmoqda"]
ScheduleState = Literal["active", "waiting", "ended", "inactive"]
CameraMode = Literal["attendance", "surveillance"]
CameraEventType = Literal[
    "started",
    "detection",
    "timer",
    "frame",
    "error",
    "completed",
]

def _elapsed_seconds(target: datetime, reference: datetime) -> float:
    """Return elapsed seconds (target - reference) using UTC for tz-aware datetimes."""
    if target.tzinfo is not None and reference.tzinfo is not None:
        return (
            target.astimezone(timezone.utc) - reference.astimezone(timezone.utc)
        ).total_seconds()
    return (target - reference).total_seconds()


def calculate_distance_statistics(distances: Sequence[float]) -> tuple[float, float, float]:
    """Return (mean, population variance, population std_dev) for finite distances."""
    finite_vals = [float(d) for d in distances if math.isfinite(float(d))]
    if not finite_vals:
        return 0.0, 0.0, 0.0
    arr = np.asarray(finite_vals, dtype=np.float64)
    mean = float(np.mean(arr))
    variance = float(np.var(arr, ddof=0))
    std_dev = float(math.sqrt(variance))
    return mean, variance, std_dev


def format_countdown(delta_seconds: float | timedelta) -> str:
    """Format a duration cleanly as HH:MM:SS using total_seconds() without 24h wrap."""
    if isinstance(delta_seconds, timedelta):
        raw_seconds = delta_seconds.total_seconds()
    else:
        raw_seconds = float(delta_seconds)
    if not math.isfinite(raw_seconds):
        raw_seconds = 0.0
    total = max(0, int(raw_seconds))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True)
class DetectionOutcome:
    """Outcome of processing a single face recognition result in AttendanceSession."""

    student_key: str | None
    display_name: str
    status: str
    recorded_now: bool
    cooldown_skipped: bool
    rejected_reason: str | None
    probability: float
    distance: float
    timestamp: datetime


@dataclass(frozen=True)
class ScheduleWindow:
    """Resolved concrete datetime window for a single scheduled day."""

    day: str
    start: datetime
    late: datetime
    end: datetime


@dataclass(frozen=True)
class ScheduleDecision:
    """Result of evaluating weekly schedule data against a timestamp."""

    status: ScheduleState
    current_day: str
    evaluated_at: datetime
    active_window: ScheduleWindow | None = None
    next_window: ScheduleWindow | None = None
    wait_seconds: float | None = None
    remaining_seconds: float | None = None
    surveillance_recommended: bool = False

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    @property
    def is_late(self) -> bool:
        return (
            self.status == "active"
            and self.active_window is not None
            and self.evaluated_at > self.active_window.late
        )


@dataclass(frozen=True)
class CameraEvent:
    """Structured headless event emitted by CameraSessionController."""

    event_type: CameraEventType
    timestamp: datetime
    mode: CameraMode
    message: str = ""
    student_key: str | None = None
    display_name: str = ""
    status: str = ""
    recorded_now: bool = False
    probability: float = 0.0
    distance: float = 0.0
    mean_distance: float = 0.0
    variance: float = 0.0
    std_dev: float = 0.0
    remaining_seconds: float | None = None
    frame_index: int = 0
    unknown_count: int = 0
    reason: str | None = None
    records: dict[str, dict[str, Any]] | None = None
    frame: np.ndarray | None = None


class AttendanceSession:
    """Thread-safe per-session attendance state machine (zero stale state)."""

    def __init__(
        self,
        database: Mapping[str, Mapping[str, Any]],
        late_deadline: datetime,
        deadline: datetime,
        *,
        start_time: datetime | None = None,
        allow_late_entries: bool = True,
        re_detect_cooldown_sec: float = 0.0,
        mark_absent_on_finish: bool = True,
    ) -> None:
        if FaceDatabaseStore.is_legacy_dlib_db(database):
            raise LegacyDatabaseError(
                "Eski dlib/CUDA yuz bazasi aniqlandi (model_type='sface_2021dec' emas). "
                "O'quvchilarni qayta ro'yxatdan o'tkazing."
            )
        if late_deadline > deadline:
            raise ValueError("late_deadline must be <= deadline.")
        if (
            isinstance(re_detect_cooldown_sec, bool)
            or not math.isfinite(float(re_detect_cooldown_sec))
            or float(re_detect_cooldown_sec) < 0.0
        ):
            raise ValueError("re_detect_cooldown_sec must be a finite float >= 0.")

        self.start_time = start_time
        self.late_deadline = late_deadline
        self.deadline = deadline
        self.allow_late_entries = bool(allow_late_entries)
        self.re_detect_cooldown_sec = float(re_detect_cooldown_sec)
        self.mark_absent_on_finish = bool(mark_absent_on_finish)

        self._lock = threading.RLock()
        self._unknown_count = 0
        self._finalized = False
        self._records: dict[str, dict[str, Any]] = {}

        for student_key, data in database.items():
            if not isinstance(data, Mapping):
                continue
            self._records[str(student_key)] = {
                "name": str(data["name"] if data.get("name") is not None else student_key),
                "surname": str(data.get("surname", "")),
                "father_name": str(data.get("father_name", "")),
                "faculty": str(data.get("faculty", "")),
                "direction": str(data.get("direction", "")),
                "group": str(data.get("group", "")),
                "status": "Kutilmoqda",
                "arrival_time": None,
                "late_time": None,
                "recorded": False,
                "distances": [],
                "probability": 0.0,
                "similarity_prob": 0.0,
                "dissimilarity_prob": 0.0,
                "raw_score": 0.0,
                "mean_distance": 0.0,
                "variance": 0.0,
                "std_dev": 0.0,
                "detection_count": 0,
                "last_seen_at": None,
            }

    @property
    def unknown_count(self) -> int:
        with self._lock:
            return self._unknown_count

    @property
    def is_finalized(self) -> bool:
        with self._lock:
            return self._finalized

    def remaining_seconds(self, now: datetime) -> float:
        """Return non-negative remaining seconds until deadline using total_seconds()."""
        return max(0.0, _elapsed_seconds(self.deadline, now))

    def mark_detection(
        self,
        student_key: str | None,
        match_result: MatchResult,
        now: datetime,
    ) -> DetectionOutcome:
        """Record or update a detection outcome for a single face."""
        with self._lock:
            prob = float(match_result.probability)
            if not math.isfinite(prob):
                prob = 0.0
            dist = float(match_result.distance)
            raw_score = float(match_result.raw_score)
            if not math.isfinite(raw_score):
                raw_score = 0.0

            if not match_result.is_match or student_key is None:
                self._unknown_count += 1
                return DetectionOutcome(
                    student_key=None,
                    display_name=match_result.display_name or "Nomalum",
                    status="Nomalum",
                    recorded_now=False,
                    cooldown_skipped=False,
                    rejected_reason="unknown",
                    probability=prob,
                    distance=dist,
                    timestamp=now,
                )

            if student_key not in self._records:
                self._unknown_count += 1
                return DetectionOutcome(
                    student_key=student_key,
                    display_name=match_result.display_name or "Nomalum",
                    status="Nomalum",
                    recorded_now=False,
                    cooldown_skipped=False,
                    rejected_reason="unmatched_key",
                    probability=prob,
                    distance=dist,
                    timestamp=now,
                )

            rec = self._records[student_key]
            display_name = match_result.display_name or (
                f"{rec['name']} {rec['surname']}".strip() if rec["surname"] else rec["name"]
            )

            if now > self.deadline:
                return DetectionOutcome(
                    student_key=student_key,
                    display_name=display_name,
                    status=str(rec["status"]),
                    recorded_now=False,
                    cooldown_skipped=False,
                    rejected_reason="after_deadline",
                    probability=prob,
                    distance=dist,
                    timestamp=now,
                )

            if (
                rec["recorded"]
                and self.re_detect_cooldown_sec > 0.0
                and rec["last_seen_at"] is not None
                and _elapsed_seconds(now, rec["last_seen_at"]) < self.re_detect_cooldown_sec
            ):
                return DetectionOutcome(
                    student_key=student_key,
                    display_name=display_name,
                    status=str(rec["status"]),
                    recorded_now=False,
                    cooldown_skipped=True,
                    rejected_reason=None,
                    probability=prob,
                    distance=dist,
                    timestamp=now,
                )

            recorded_now = False
            if not rec["recorded"]:
                if now <= self.late_deadline:
                    rec["status"] = "Kelgan"
                    rec["arrival_time"] = now.strftime("%H:%M:%S")
                    rec["recorded"] = True
                    recorded_now = True
                else:
                    if not self.allow_late_entries:
                        return DetectionOutcome(
                            student_key=student_key,
                            display_name=display_name,
                            status="Rad etilgan",
                            recorded_now=False,
                            cooldown_skipped=False,
                            rejected_reason="late_not_allowed",
                            probability=prob,
                            distance=dist,
                            timestamp=now,
                        )
                    rec["status"] = "Kech qolgan"
                    rec["late_time"] = now.strftime("%H:%M:%S")
                    rec["recorded"] = True
                    recorded_now = True

            if math.isfinite(dist):
                rec["distances"].append(dist)
                mean_d, var_d, std_d = calculate_distance_statistics(rec["distances"])
                rec["mean_distance"] = mean_d
                rec["variance"] = var_d
                rec["std_dev"] = std_d

            clamped_prob = max(0.0, min(1.0, prob))
            rec["probability"] = clamped_prob
            rec["similarity_prob"] = clamped_prob
            rec["dissimilarity_prob"] = max(0.0, min(1.0, 1.0 - clamped_prob))
            rec["raw_score"] = raw_score
            rec["detection_count"] = int(rec["detection_count"]) + 1
            rec["last_seen_at"] = now

            return DetectionOutcome(
                student_key=student_key,
                display_name=display_name,
                status=str(rec["status"]),
                recorded_now=recorded_now,
                cooldown_skipped=False,
                rejected_reason=None,
                probability=clamped_prob,
                distance=dist,
                timestamp=now,
            )

    def finalize_absences(self, now: datetime | None = None) -> dict[str, dict[str, Any]]:
        """Mark unrecorded enrolled students as 'Kelmagan' when enabled (idempotent)."""
        del now
        with self._lock:
            if self.mark_absent_on_finish:
                for rec in self._records.values():
                    if not rec["recorded"]:
                        rec["status"] = "Kelmagan"
            self._finalized = True
            return copy.deepcopy(self._records)

    def get_records(self) -> dict[str, dict[str, Any]]:
        """Return a deep copy of current per-student attendance records."""
        with self._lock:
            return copy.deepcopy(self._records)


class ScheduleEvaluator:
    """Weekday-aware schedule evaluator with multi-day rollover and interruptible waits."""

    @staticmethod
    def _build_window(
        schedule_data: Mapping[str, Mapping[str, str]],
        day_name: str,
        target_date: date,
        tzinfo: Any,
    ) -> ScheduleWindow | None:
        entry = schedule_data.get(day_name)
        if entry is None or ScheduleStore.is_off_day(dict(entry)):
            return None
        start_t = datetime.strptime(entry["start"], "%H:%M").time()
        late_t = datetime.strptime(entry["late"], "%H:%M").time()
        end_t = datetime.strptime(entry["end"], "%H:%M").time()
        return ScheduleWindow(
            day=day_name,
            start=datetime.combine(target_date, start_t, tzinfo=tzinfo),
            late=datetime.combine(target_date, late_t, tzinfo=tzinfo),
            end=datetime.combine(target_date, end_t, tzinfo=tzinfo),
        )

    @classmethod
    def evaluate(
        cls,
        schedule_data: Mapping[str, Mapping[str, str]],
        now: datetime,
    ) -> ScheduleDecision:
        """Evaluate weekly *schedule_data* at timestamp *now*."""
        errors = ScheduleStore.validate_schedule(schedule_data, require_all_weekdays=False)
        if errors:
            raise ValueError("; ".join(errors))

        today_name = WEEKDAYS[now.weekday()]
        today_win = cls._build_window(schedule_data, today_name, now.date(), now.tzinfo)

        def _find_next_window() -> ScheduleWindow | None:
            for offset in range(1, 8):
                cand_date = now.date() + timedelta(days=offset)
                cand_name = WEEKDAYS[cand_date.weekday()]
                cand_win = cls._build_window(schedule_data, cand_name, cand_date, now.tzinfo)
                if cand_win is not None:
                    return cand_win
            return None

        if today_win is not None:
            if today_win.start <= now < today_win.end:
                return ScheduleDecision(
                    status="active",
                    current_day=today_name,
                    evaluated_at=now,
                    active_window=today_win,
                    next_window=None,
                    wait_seconds=0.0,
                    remaining_seconds=_elapsed_seconds(today_win.end, now),
                    surveillance_recommended=False,
                )
            if now < today_win.start:
                return ScheduleDecision(
                    status="waiting",
                    current_day=today_name,
                    evaluated_at=now,
                    active_window=None,
                    next_window=today_win,
                    wait_seconds=_elapsed_seconds(today_win.start, now),
                    remaining_seconds=None,
                    surveillance_recommended=False,
                )

            next_win = _find_next_window()
            wait_sec = (
                _elapsed_seconds(next_win.start, now) if next_win is not None else None
            )
            return ScheduleDecision(
                status="ended",
                current_day=today_name,
                evaluated_at=now,
                active_window=None,
                next_window=next_win,
                wait_seconds=wait_sec,
                remaining_seconds=0.0,
                surveillance_recommended=True,
            )

        next_win = _find_next_window()
        if next_win is not None:
            return ScheduleDecision(
                status="waiting",
                current_day=today_name,
                evaluated_at=now,
                active_window=None,
                next_window=next_win,
                wait_seconds=_elapsed_seconds(next_win.start, now),
                remaining_seconds=None,
                surveillance_recommended=False,
            )

        return ScheduleDecision(
            status="inactive",
            current_day=today_name,
            evaluated_at=now,
            active_window=None,
            next_window=None,
            wait_seconds=None,
            remaining_seconds=None,
            surveillance_recommended=False,
        )

    @classmethod
    def wait_for_active_window(
        cls,
        schedule_data: Mapping[str, Mapping[str, str]],
        stop_event: threading.Event,
        *,
        poll_interval_sec: float = 1.0,
        now_provider: Callable[[], datetime] = datetime.now,
        on_decision: Callable[[ScheduleDecision], None] | None = None,
    ) -> ScheduleDecision | None:
        """Interruptibly wait until an active window starts or stop_event is set."""
        if (
            isinstance(poll_interval_sec, bool)
            or not math.isfinite(float(poll_interval_sec))
            or float(poll_interval_sec) <= 0.0
        ):
            raise ValueError("poll_interval_sec must be a finite number > 0.")

        interval = float(poll_interval_sec)
        while not stop_event.is_set():
            decision = cls.evaluate(schedule_data, now_provider())
            if on_decision is not None:
                on_decision(decision)
            if decision.status in ("active", "inactive"):
                return decision

            wait_for = interval
            if decision.wait_seconds is not None:
                wait_for = min(interval, max(0.01, float(decision.wait_seconds)))
            if stop_event.wait(wait_for):
                return None

        return None


def parse_camera_source(source: int | str) -> int | str:
    """Normalize a local camera index, legacy camera label, or IP camera URL."""
    return normalize_camera_source(source)


def resolve_cv_backend(backend: CameraBackend) -> int | None:
    """Resolve configured camera backend name into an OpenCV VideoCapture API flag."""
    if backend == "auto":
        return None
    if backend == "dshow":
        return getattr(cv2, "CAP_DSHOW", None)
    if backend == "msmf":
        return getattr(cv2, "CAP_MSMF", None)
    raise ValueError(f"Unsupported camera_backend: {backend!r}.")


def open_video_capture(
    source: int | str,
    backend: CameraBackend = "auto",
    video_capture_factory: Callable[..., Any] | None = None,
) -> Any:
    """Open VideoCapture safely: pass backend flag ONLY for integer local indices."""
    parsed = parse_camera_source(source)
    api_pref = resolve_cv_backend(backend)
    factory = cv2.VideoCapture if video_capture_factory is None else video_capture_factory
    if isinstance(parsed, int):
        if api_pref is not None:
            return factory(parsed, api_pref)
        return factory(parsed)
    return factory(parsed)


def detect_available_cameras(
    max_index: int = 3,
    backend: CameraBackend = "auto",
    *,
    video_capture_factory: Callable[..., Any] | None = None,
) -> list[tuple[int, str]]:
    """Probe local camera indices 0..max_index-1 and always release VideoCapture handles."""
    if isinstance(max_index, bool) or not isinstance(max_index, int) or max_index < 1:
        raise ValueError("max_index must be an integer >= 1.")
    resolve_cv_backend(backend)

    available: list[tuple[int, str]] = []
    for idx in range(max_index):
        cap: Any = None
        try:
            cap = open_video_capture(
                idx,
                backend=backend,
                video_capture_factory=video_capture_factory,
            )
            if cap is not None and cap.isOpened():
                available.append((idx, f"Kamera {idx} (Indeks: {idx})"))
        except Exception:
            continue
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return available


def draw_face_overlay(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    color_bgr: tuple[int, int, int],
    font_scale: float = 0.8,
    thickness: int = 2,
) -> None:
    """Draw bounding box and label onto BGR frame using exact BGR colors."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    bgr = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))
    cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, int(thickness))
    text_y = max(15, y1 - 10)
    cv2.putText(
        frame,
        str(label),
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        float(font_scale),
        bgr,
        int(thickness),
    )


class CameraSessionController:
    """Headless, thread-safe camera processing loop for attendance & surveillance."""

    def __init__(
        self,
        *,
        camera_settings: CameraSettings | None = None,
        face_engine: FaceEngine | None = None,
        session: AttendanceSession | None = None,
        database: Mapping[str, Mapping[str, Any]] | None = None,
        camera_source: int | str | None = None,
        mode: CameraMode = "attendance",
        video_capture_factory: Callable[..., Any] | None = None,
        on_event: Callable[[CameraEvent], None] | None = None,
        event_queue: queue.Queue[CameraEvent] | None = None,
        now_provider: Callable[[], datetime] = datetime.now,
        emit_frames: bool = False,
        stop_event: threading.Event | None = None,
    ) -> None:
        if mode not in ("attendance", "surveillance"):
            raise ValueError(f"mode must be 'attendance' or 'surveillance', got {mode!r}.")
        if mode == "attendance":
            if session is None:
                raise ValueError("Attendance mode requires an AttendanceSession.")
            if face_engine is None:
                raise ValueError("Attendance mode requires a FaceEngine.")
            if database is None:
                raise ValueError("Attendance mode requires a student database.")

        self.camera_settings = camera_settings or CameraSettings()
        self.face_engine = face_engine
        self.session = session
        self.database = dict(database) if database is not None else None
        raw_source = (
            self.camera_settings.default_camera_source
            if camera_source is None
            else camera_source
        )
        self.camera_source = parse_camera_source(raw_source)
        self.mode: CameraMode = mode
        self.video_capture_factory = video_capture_factory
        self.on_event = on_event
        self.event_queue = event_queue
        self.now_provider = now_provider
        self.emit_frames = bool(emit_frames)

        self._lock = threading.Lock()
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: Any = None
        self._running = False
        self._stopped = False
        self._stop_reason = "completed"
        self._completed_emitted = False

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _emit(self, event: CameraEvent) -> None:
        if self.event_queue is not None:
            self.event_queue.put(event)
        if self.on_event is not None:
            self.on_event(event)

    def _release_capture(self) -> None:
        with self._lock:
            cap = self._cap
            self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def start(self) -> threading.Thread:
        """Start the camera session loop on a background daemon thread."""
        with self._lock:
            if self._running or (self._thread is not None and self._thread.is_alive()):
                raise RuntimeError("CameraSessionController is already running.")
            self._running = True
            self._thread = threading.Thread(
                target=self.run_blocking,
                name=f"camera-session-{self.mode}",
                daemon=True,
            )
            thread = self._thread
        thread.start()
        return thread

    def run_blocking(self) -> dict[str, dict[str, Any]] | None:
        """Run the camera capture/recognition loop synchronously until stopped or finished."""
        with self._lock:
            self._running = True

        records: dict[str, dict[str, Any]] | None = None
        frame_index = 0
        process_every_n = max(1, int(self.camera_settings.process_every_n_frames))
        poll_sec = max(0.001, float(self.camera_settings.frame_poll_ms) / 1000.0)

        try:
            try:
                cap = open_video_capture(
                    self.camera_source,
                    backend=self.camera_settings.camera_backend,
                    video_capture_factory=self.video_capture_factory,
                )
            except Exception as exc:
                now = self.now_provider()
                with self._lock:
                    if not self._stopped:
                        self._stop_reason = "camera_open_error"
                self._emit(
                    CameraEvent(
                        event_type="error",
                        timestamp=now,
                        mode=self.mode,
                        message=f"Kamera ochilmadi: {exc}",
                        reason="camera_open_error",
                    )
                )
                return None

            with self._lock:
                self._cap = cap

            if cap is None or not cap.isOpened():
                now = self.now_provider()
                with self._lock:
                    if not self._stopped:
                        self._stop_reason = "camera_not_opened"
                self._emit(
                    CameraEvent(
                        event_type="error",
                        timestamp=now,
                        mode=self.mode,
                        message="Kamerani ochib bo'lmadi.",
                        reason="camera_not_opened",
                    )
                )
                return None

            for prop_name, prop_val in (
                ("CAP_PROP_FRAME_WIDTH", int(self.camera_settings.frame_width)),
                ("CAP_PROP_FRAME_HEIGHT", int(self.camera_settings.frame_height)),
            ):
                prop_id = getattr(cv2, prop_name, None)
                if prop_id is not None and hasattr(cap, "set"):
                    try:
                        cap.set(prop_id, prop_val)
                    except Exception:
                        pass

            self._emit(
                CameraEvent(
                    event_type="started",
                    timestamp=self.now_provider(),
                    mode=self.mode,
                    message="Kamera sessiyasi boshlandi.",
                )
            )

            while not self._stop_event.is_set():
                now = self.now_provider()
                if self.mode == "attendance" and self.session is not None:
                    rem = self.session.remaining_seconds(now)
                    self._emit(
                        CameraEvent(
                            event_type="timer",
                            timestamp=now,
                            mode=self.mode,
                            remaining_seconds=rem,
                            unknown_count=self.session.unknown_count,
                        )
                    )
                    if now > self.session.deadline:
                        with self._lock:
                            if not self._stopped:
                                self._stop_reason = "deadline_reached"
                        break

                ret, frame = cap.read()
                if self._stop_event.is_set():
                    break
                if not ret or frame is None:
                    with self._lock:
                        if not self._stopped:
                            self._stop_reason = "camera_read_error"
                    self._emit(
                        CameraEvent(
                            event_type="error",
                            timestamp=now,
                            mode=self.mode,
                            message="Kameradan kadr o'qib bo'lmadi.",
                            reason="camera_read_error",
                        )
                    )
                    break

                frame_index += 1
                should_process = (frame_index - 1) % process_every_n == 0

                if (
                    self.mode == "attendance"
                    and should_process
                    and self.face_engine is not None
                    and self.session is not None
                    and self.database is not None
                ):
                    try:
                        faces = self.face_engine.detect_faces(frame)
                        for face in faces:
                            embedding = self.face_engine.extract_embedding(frame, face)
                            match = self.face_engine.match_embedding(embedding, self.database)
                            outcome = self.session.mark_detection(match.matched_key, match, now)

                            if outcome.status == "Kelgan":
                                color = self.camera_settings.color_ontime_bgr
                                label = f"{outcome.display_name} ({outcome.probability:.0%})"
                            elif outcome.status == "Kech qolgan":
                                color = self.camera_settings.color_late_bgr
                                label = f"{outcome.display_name} ({outcome.probability:.0%})"
                            elif outcome.status == "Rad etilgan":
                                color = self.camera_settings.color_unknown_bgr
                                label = f"{outcome.display_name} (Rad etilgan)"
                            else:
                                color = self.camera_settings.color_unknown_bgr
                                label = "Nomalum"

                            if self.camera_settings.show_overlay:
                                draw_face_overlay(
                                    frame,
                                    face.bbox,
                                    label,
                                    color,
                                    font_scale=self.camera_settings.overlay_font_scale,
                                    thickness=self.camera_settings.overlay_thickness,
                                )

                            if not outcome.cooldown_skipped:
                                mean_d = 0.0
                                var_d = 0.0
                                std_d = 0.0
                                if outcome.student_key is not None:
                                    rec = self.session.get_records().get(outcome.student_key)
                                    if rec is not None:
                                        mean_d = float(rec["mean_distance"])
                                        var_d = float(rec["variance"])
                                        std_d = float(rec["std_dev"])
                                self._emit(
                                    CameraEvent(
                                        event_type="detection",
                                        timestamp=now,
                                        mode=self.mode,
                                        message=label,
                                        student_key=outcome.student_key,
                                        display_name=outcome.display_name,
                                        status=outcome.status,
                                        recorded_now=outcome.recorded_now,
                                        probability=outcome.probability,
                                        distance=outcome.distance,
                                        mean_distance=mean_d,
                                        variance=var_d,
                                        std_dev=std_d,
                                        frame_index=frame_index,
                                        unknown_count=self.session.unknown_count,
                                        reason=outcome.rejected_reason,
                                    )
                                )
                    except Exception as exc:
                        self._emit(
                            CameraEvent(
                                event_type="error",
                                timestamp=now,
                                mode=self.mode,
                                message=f"Yuzni aniqlashda xatolik: {exc}",
                                frame_index=frame_index,
                                reason="recognition_error",
                            )
                        )
                        if isinstance(exc, LegacyDatabaseError):
                            with self._lock:
                                if not self._stopped:
                                    self._stop_reason = "legacy_database"
                            break

                if self.emit_frames:
                    self._emit(
                        CameraEvent(
                            event_type="frame",
                            timestamp=now,
                            mode=self.mode,
                            frame_index=frame_index,
                            unknown_count=(
                                self.session.unknown_count if self.session is not None else 0
                            ),
                            frame=frame.copy(),
                        )
                    )

                if self.camera_settings.show_video_window:
                    title = (
                        self.camera_settings.attendance_window_title
                        if self.mode == "attendance"
                        else self.camera_settings.surveillance_window_title
                    )
                    cv2.imshow(title, frame)
                    key = cv2.waitKey(max(1, int(self.camera_settings.frame_poll_ms))) & 0xFF
                    if key == 27:
                        with self._lock:
                            if not self._stopped:
                                self._stop_reason = "esc_pressed"
                        break
                else:
                    if self._stop_event.wait(poll_sec):
                        break

        finally:
            self._release_capture()
            if self.camera_settings.show_video_window:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

            if self.mode == "attendance" and self.session is not None:
                records = self.session.finalize_absences(self.now_provider())

            with self._lock:
                self._running = False
                should_emit = not self._completed_emitted
                self._completed_emitted = True
                reason = self._stop_reason

            if should_emit:
                self._emit(
                    CameraEvent(
                        event_type="completed",
                        timestamp=self.now_provider(),
                        mode=self.mode,
                        message="Kamera sessiyasi yakunlandi.",
                        frame_index=frame_index,
                        unknown_count=(
                            self.session.unknown_count if self.session is not None else 0
                        ),
                        reason=reason,
                        records=records,
                    )
                )

        return records

    def stop(self, reason: str = "stopped", *, wait_timeout: float = 2.0) -> None:
        """Idempotently signal the camera loop to stop and join background thread safely."""
        with self._lock:
            if not self._stopped:
                self._stopped = True
                self._stop_reason = reason
            self._stop_event.set()
            thread = self._thread

        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout=wait_timeout)
