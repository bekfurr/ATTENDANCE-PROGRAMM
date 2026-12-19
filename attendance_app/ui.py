"""Thread-safe Tkinter UI for the Student Face-Recognition Attendance System."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import logging
import os
from pathlib import Path
import queue
import smtplib
import ssl
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable

import cv2
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from attendance_app.attendance import (
    AttendanceSession,
    CameraEvent,
    CameraSessionController,
    ScheduleDecision,
    ScheduleEvaluator,
    detect_available_cameras,
    format_countdown,
    parse_camera_source,
)
from attendance_app.config import (
    AppSettings,
    BackendMode,
    CameraSettings,
    PathsSettings,
    RecognitionSettings,
    ReportingUiSettings,
    ScheduleSettings,
    SmtpSettings,
    load_app_settings,
    load_smtp_settings,
    reset_app_settings,
    save_app_settings,
    save_smtp_settings,
    validate_app_settings,
    validate_smtp_settings,
)
from attendance_app.mailer import (
    EmailDeliveryResult,
    send_attendance_email_async,
    validate_recipient_email,
)
from attendance_app.recognition import FaceEngine
from attendance_app.reporting import (
    ReportArtifacts,
    calculate_binomial_distribution,
    compute_pairwise_similarity,
    create_distribution_figure,
    export_attendance_report,
)
from attendance_app.storage import (
    WEEKDAYS,
    ContactsStore,
    FaceDatabaseStore,
    LegacyDatabaseError,
    ScheduleStore,
)

logger = logging.getLogger(__name__)

_DAY_LABELS_UZ: dict[str, str] = {
    "Monday": "Monday (Dushanba)",
    "Tuesday": "Tuesday (Seshanba)",
    "Wednesday": "Wednesday (Chorshanba)",
    "Thursday": "Thursday (Payshanba)",
    "Friday": "Friday (Juma)",
    "Saturday": "Saturday (Shanba)",
    "Sunday": "Sunday (Yakshanba)",
}


def _resolve_effective_recognition_settings(rec: RecognitionSettings) -> RecognitionSettings:
    """Resolve relative default 'models' against repo root when CWD is isolated."""
    models_path = Path(rec.models_dir)
    if rec.models_dir == "models" and not models_path.is_dir():
        repo_models = Path(__file__).resolve().parent.parent / "models"
        if repo_models.is_dir():
            return replace(rec, models_dir=str(repo_models))
    return rec


def _parse_bgr_text(raw: str, field_name: str) -> tuple[int, int, int]:
    cleaned = raw.strip().lstrip("([").rstrip(")]")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"{field_name} 3 ta BGR qiymatdan iborat bo'lishi kerak (masalan: 0, 255, 0).")
    values: list[int] = []
    for p in parts:
        try:
            val = int(p)
        except ValueError as exc:
            raise ValueError(f"{field_name} faqat butun sonlardan iborat bo'lishi kerak.") from exc
        values.append(val)
    return (values[0], values[1], values[2])


def _parse_timer_presets(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("timer_presets bo'sh bo'lmasligi kerak (masalan: 5, 10, 15, 30).")
    presets: list[int] = []
    for p in parts:
        try:
            presets.append(int(p))
        except ValueError as exc:
            raise ValueError(f"timer_presets faqat butun sonlardan iborat bo'lishi kerak: {p!r}") from exc
    return presets


def _parse_int_field(raw: str, field_name: str) -> int:
    text = raw.strip()
    if not text:
        raise ValueError(f"{field_name} bo'sh bo'lmasligi kerak.")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} butun son bo'lishi kerak (kiritildi: {raw!r}).") from exc


def _parse_float_field(raw: str, field_name: str) -> float:
    text = raw.strip()
    if not text:
        raise ValueError(f"{field_name} bo'sh bo'lmasligi kerak.")
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"{field_name} haqiqiy son bo'lishi kerak (kiritildi: {raw!r}).") from exc


def ensure_tcl_tk_env() -> None:
    """Populate TCL_LIBRARY/TK_LIBRARY on Windows if unset and standard/Anaconda dirs exist."""
    if sys.platform != "win32":
        return

    prefixes: list[Path] = []
    for raw_prefix in (sys.prefix, sys.base_prefix):
        if raw_prefix:
            p = Path(raw_prefix)
            if p not in prefixes:
                prefixes.append(p)

    if not os.environ.get("TCL_LIBRARY"):
        for prefix in prefixes:
            for candidate in (
                prefix / "Library" / "lib" / "tcl8.6",
                prefix / "tcl" / "tcl8.6",
            ):
                if (candidate / "init.tcl").is_file():
                    os.environ["TCL_LIBRARY"] = candidate.as_posix()
                    break
            if os.environ.get("TCL_LIBRARY"):
                break

    if not os.environ.get("TK_LIBRARY"):
        for prefix in prefixes:
            for candidate in (
                prefix / "Library" / "lib" / "tk8.6",
                prefix / "tcl" / "tk8.6",
            ):
                if (candidate / "tk.tcl").is_file():
                    os.environ["TK_LIBRARY"] = candidate.as_posix()
                    break
            if os.environ.get("TK_LIBRARY"):
                break


class AttendanceApp:
    """Thread-safe Tkinter application shell for student face-recognition attendance."""

    def __init__(
        self,
        root: tk.Tk | tk.Toplevel,
        *,
        backend_mode: BackendMode | None = None,
        settings_path: str | Path | None = None,
        smtp_settings_path: str | Path | None = None,
        app_settings_path: str | Path | None = None,
        video_capture_factory: Callable[..., Any] | None = None,
        ssl_context: ssl.SSLContext | None = None,
        now_provider: Callable[[], datetime] = datetime.now,
    ) -> None:
        ensure_tcl_tk_env()
        self.root = root
        resolved_settings = settings_path if settings_path is not None else app_settings_path
        self.settings_path: Path = (
            Path(resolved_settings) if resolved_settings is not None else Path("app_settings.json")
        )
        self.app_settings_path: Path = self.settings_path
        self.smtp_settings_path: Path = (
            Path(smtp_settings_path) if smtp_settings_path is not None else Path("smtp_settings.json")
        )

        self.settings: AppSettings = load_app_settings(self.settings_path)
        self.app_settings: AppSettings = self.settings
        self.smtp_settings: SmtpSettings = load_smtp_settings(self.smtp_settings_path)

        if backend_mode is not None:
            if backend_mode not in ("cpu", "cuda"):
                raise ValueError(f"Unsupported backend_mode: {backend_mode!r}")
            self.settings.recognition.backend_mode = backend_mode
        req_mode: BackendMode = self.settings.recognition.backend_mode
        self.backend_mode: BackendMode = req_mode
        self.requested_backend: BackendMode = req_mode

        self.video_capture_factory = video_capture_factory
        self.ssl_context = ssl_context
        self.now_provider = now_provider

        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._after_ids: set[str] = set()
        self._session_lock = threading.RLock()
        self._destroyed = False

        self._camera_controller: CameraSessionController | None = None
        self._camera_bridge_stop: threading.Event | None = None
        self._camera_bridge_thread: threading.Thread | None = None
        self._camera_session_seq: int = 0
        self._active_camera_session_id: int | None = None
        self._schedule_stop_event: threading.Event | None = None
        self._schedule_thread: threading.Thread | None = None
        self._schedule_session_seq: int = 0
        self._active_schedule_session_id: int | None = None
        self._last_schedule_decision: ScheduleDecision | None = None
        self._attendance_session: AttendanceSession | None = None
        self._countdown_after_id: str | None = None
        self._last_countdown_update_mono: float = 0.0
        self._cached_camera_options: list[str] = []
        self._nav_buttons: list[tk.Button] = []
        self._nav_footer_label: tk.Label | None = None

        self.attendance: dict[str, dict[str, Any]] = {}
        self.last_report_artifacts: ReportArtifacts | None = None
        self.filename: str | None = None

        self.face_engine: FaceEngine | None = None
        self._engine_error: str | None = None
        self._init_face_engine()

        # Runtime widget handles (rebound per active screen)
        self.current_frame: tk.Frame | None = None
        self.backend_banner_var = tk.StringVar(master=self.root, value="")
        self.time_label: tk.Label | None = None
        self.status_text: tk.Text | None = None
        self.session_status_var = tk.StringVar(master=self.root, value="Tayyor")

        # Attendance setup variables (initialized so controls remain addressable)
        self.mode_choice = tk.StringVar(master=self.root, value="manual")
        self.db_select_var = tk.StringVar(master=self.root, value=self.settings.paths.database_path)
        self.schedule_var = tk.StringVar(master=self.root, value=self.settings.schedule.schedule_file)
        self.camera_choice = tk.StringVar(master=self.root, value="")
        self.ip_url_var = tk.StringVar(master=self.root, value="")
        self.late_deadline_choice = tk.StringVar(master=self.root, value="time")
        self.deadline_choice = tk.StringVar(master=self.root, value="time")
        presets = [str(p) for p in self.settings.schedule.timer_presets] or ["5"]
        self.late_deadline_var = tk.StringVar(master=self.root, value=presets[0])
        self.deadline_var = tk.StringVar(master=self.root, value=presets[0])
        now_dt = self.now_provider()
        late_default = now_dt + timedelta(minutes=15)
        end_default = now_dt + timedelta(minutes=60)
        self.late_hour_var = tk.StringVar(master=self.root, value=str(late_default.hour))
        self.late_minute_var = tk.StringVar(master=self.root, value=str(late_default.minute))
        self.hour_var = tk.StringVar(master=self.root, value=str(end_default.hour))
        self.minute_var = tk.StringVar(master=self.root, value=str(end_default.minute))

        self.manual_container: tk.Frame | None = None
        self.schedule_frame: tk.Frame | None = None
        self.late_time_frame: tk.Frame | None = None
        self.late_timer_frame: tk.Frame | None = None
        self.time_frame: tk.Frame | None = None
        self.timer_frame: tk.Frame | None = None
        self.late_hour_entry: tk.Entry | None = None
        self.late_minute_entry: tk.Entry | None = None
        self.hour_entry: tk.Entry | None = None
        self.minute_entry: tk.Entry | None = None
        self.ip_entry: tk.Entry | None = None
        self.camera_menu: tk.OptionMenu | None = None
        self.late_timer_menu: tk.OptionMenu | None = None
        self.deadline_timer_menu: tk.OptionMenu | None = None

        # Scheduled-wait labels
        self.day_label: tk.Label | None = None
        self.start_time_label: tk.Label | None = None
        self.current_time_label: tk.Label | None = None
        self.remaining_time_label: tk.Label | None = None

        # Contacts state
        self._contact_keys: list[str] = []
        self.contacts_listbox: tk.Listbox | None = None
        self.contact_name_entry: tk.Entry | None = None
        self.contact_email_entry: tk.Entry | None = None

        # Email state
        self.email_file_var = tk.StringVar(master=self.root, value="")
        self.email_contact_var = tk.StringVar(master=self.root, value="")
        self.email_progress_label: tk.Label | None = None
        self.email_send_btn: tk.Button | None = None

        # SMTP form state
        self._smtp_vars: dict[str, tk.Variable] = {}
        self._smtp_password_entry: tk.Entry | None = None
        self._smtp_password_visible = False
        self._smtp_toggle_btn: tk.Button | None = None
        self._smtp_test_btn: tk.Button | None = None
        self._smtp_test_status_var = tk.StringVar(master=self.root, value="")

        # Stock settings form state
        self._settings_vars: dict[str, dict[str, tk.Variable]] = {}

        # Schedule editor state
        self._schedule_entries: dict[str, dict[str, tk.Entry]] = {}

        # Enrollment state
        self._enroll_entries: dict[str, tk.Entry] = {}
        self._enroll_db_var = tk.StringVar(master=self.root, value=self.settings.paths.database_path)
        self._enroll_files_var = tk.StringVar(master=self.root, value="")
        self._enroll_paths: list[str] = []

        # Similarity state
        self._sim_db_var = tk.StringVar(master=self.root, value=self.settings.paths.database_path)
        self._sim_text: tk.Text | None = None

        self._configure_root_window()
        self._build_shell()
        self._update_backend_banner()
        self.show_attendance_setup()
        self._schedule_after(50, self._poll_ui_queue)

    def _init_face_engine(self) -> None:
        eff_rec = _resolve_effective_recognition_settings(self.settings.recognition)
        try:
            self.face_engine = FaceEngine(eff_rec, requested_backend=self.requested_backend)
            self._engine_error = None
        except Exception as exc:
            self.face_engine = None
            self._engine_error = str(exc)
            logger.warning("FaceEngine initialization failed: %s", exc)

    def _configure_root_window(self) -> None:
        title = (
            "Davomat Tizimi (CUDA Optimallashtirilgan)"
            if self.requested_backend == "cuda"
            else "Davomat Tizimi"
        )
        try:
            if hasattr(self.root, "title"):
                self.root.title(title)
            if hasattr(self.root, "geometry"):
                self.root.geometry(self.settings.reporting_ui.window_geometry)
            if hasattr(self.root, "minsize"):
                self.root.minsize(900, 620)
            self.root.configure(bg=self.settings.reporting_ui.theme_bg)
            if hasattr(self.root, "protocol"):
                self.root.protocol("WM_DELETE_WINDOW", self.quit_application)
        except tk.TclError:
            pass

    def _build_shell(self) -> None:
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        self.header_frame = tk.Frame(self.root, bg="#1e293b", padx=12, pady=8)
        self.header_frame.pack(fill=tk.X, side=tk.TOP)

        title_text = (
            "Davomat Tizimi (CUDA)"
            if self.requested_backend == "cuda"
            else "Davomat Tizimi"
        )
        self.header_title_label = tk.Label(
            self.header_frame,
            text=title_text,
            font=(font_family, 15, "bold"),
            fg="white",
            bg="#1e293b",
        )
        self.header_title_label.pack(side=tk.LEFT)

        self.backend_banner_label = tk.Label(
            self.header_frame,
            textvariable=self.backend_banner_var,
            font=(font_family, 10, "bold"),
            fg="#e2e8f0",
            bg="#334155",
            padx=10,
            pady=4,
        )
        self.backend_banner_label.pack(side=tk.RIGHT)

        self.body_frame = tk.Frame(self.root, bg=bg)
        self.body_frame.pack(fill=tk.BOTH, expand=True)

        self.nav_frame = tk.Frame(self.body_frame, bg="#e2e8f0", width=210, padx=8, pady=10)
        self.nav_frame.pack(side=tk.LEFT, fill=tk.Y)
        self.nav_frame.pack_propagate(False)

        nav_items: list[tuple[str, Callable[[], None], str]] = [
            ("Davomat", self.show_attendance_setup, "#2563eb"),
            ("Ro'yxatdan o'tkazish (Baza)", self.show_create_database, "#0f766e"),
            ("Dars Jadvali", self.show_create_schedule, "#0369a1"),
            ("Hisobot va Tahlil", self.show_summary, "#4338ca"),
            ("O'xshashlik Tahlili", self.show_similarity_analysis, "#7c3aed"),
            ("Kontaktlar", self.show_contacts_section, "#0d9488"),
            ("Email Jo'natish", self.show_email_section, "#b45309"),
            ("Tizim Sozlamalari", self.show_system_settings_section, "#334155"),
            ("SMTP Sozlamalari", self.show_smtp_settings_section, "#475569"),
            ("Chiqish", self.quit_application, "#dc2626"),
        ]
        self._nav_buttons = []
        for label, cmd, color in nav_items:
            btn = tk.Button(
                self.nav_frame,
                text=label,
                command=cmd,
                font=(font_family, 10, "bold"),
                bg=color,
                fg="white",
                activebackground=color,
                activeforeground="white",
                relief=tk.FLAT,
                pady=6,
                anchor="w",
                padx=10,
            )
            btn.pack(fill=tk.X, pady=3)
            self._nav_buttons.append(btn)

        self._nav_footer_label = tk.Label(
            self.nav_frame,
            text="BEKFURR INC 2025",
            font=(font_family, 8),
            fg="#475569",
            bg="#e2e8f0",
        )
        self._nav_footer_label.pack(side=tk.BOTTOM, pady=4)

        self.content_frame = tk.Frame(self.body_frame, bg=bg, padx=14, pady=12)
        self.content_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def _update_backend_banner(self) -> None:
        if self._engine_error:
            self.backend_banner_var.set(f"Rejim: {self.requested_backend.upper()} (Model xatosi)")
            return
        if self.face_engine is None:
            self.backend_banner_var.set(f"Rejim: {self.requested_backend.upper()}")
            return
        if self.face_engine.requested_backend == "cuda":
            if self.face_engine.active_backend == "cuda":
                self.backend_banner_var.set("Rejim: CUDA (Faol)")
            else:
                reason = self.face_engine.fallback_reason or "CUDA mavjud emas"
                self.backend_banner_var.set(f"Rejim: CUDA -> CPU (Fallback) | {reason}")
        else:
            self.backend_banner_var.set("Rejim: CPU (YuNet + SFace)")

    def _clear_content(self) -> tk.Frame:
        for child in list(self.content_frame.winfo_children()):
            child.destroy()
        self.time_label = None
        self.status_text = None
        self.manual_container = None
        self.schedule_frame = None
        self.late_time_frame = None
        self.late_timer_frame = None
        self.time_frame = None
        self.timer_frame = None
        self.late_hour_entry = None
        self.late_minute_entry = None
        self.hour_entry = None
        self.minute_entry = None
        self.ip_entry = None
        self.camera_menu = None
        self.late_timer_menu = None
        self.deadline_timer_menu = None
        self.day_label = None
        self.start_time_label = None
        self.current_time_label = None
        self.remaining_time_label = None
        self.contacts_listbox = None
        self.contact_name_entry = None
        self.contact_email_entry = None
        self.email_progress_label = None
        self.email_send_btn = None
        self._smtp_password_entry = None
        self._smtp_toggle_btn = None
        self._smtp_test_btn = None
        self._schedule_entries = {}
        self._enroll_entries = {}
        self._sim_text = None

        frame = tk.Frame(self.content_frame, bg=self.settings.reporting_ui.theme_bg)
        frame.pack(fill=tk.BOTH, expand=True)
        self.current_frame = frame
        return frame

    def _create_scrollable_container(self, parent: tk.Misc) -> tuple[tk.Canvas, tk.Frame]:
        bg = self.settings.reporting_ui.theme_bg
        wrapper = tk.Frame(parent, bg=bg)
        wrapper.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(wrapper, bg=bg, highlightthickness=0)
        v_scroll = ttk.Scrollbar(wrapper, orient=tk.VERTICAL, command=canvas.yview)
        inner = tk.Frame(canvas, bg=bg, padx=6, pady=6)

        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_configure(_event: Any = None) -> None:
            try:
                canvas.configure(scrollregion=canvas.bbox("all"))
            except tk.TclError:
                pass

        def _on_canvas_configure(event: Any) -> None:
            try:
                canvas.itemconfigure(window_id, width=event.width)
            except tk.TclError:
                pass

        inner.bind("<Configure>", _on_inner_configure)
        canvas.bind("<Configure>", _on_canvas_configure)
        canvas.configure(yscrollcommand=v_scroll.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        return canvas, inner

    # ------------------------------------------------------------------
    # Thread-Safe `after` and Queue Polling
    # ------------------------------------------------------------------

    def _schedule_after(self, delay_ms: int, callback: Callable[[], None]) -> str | None:
        if self._destroyed:
            return None
        holder: list[str] = []

        def _wrapped() -> None:
            if holder:
                self._after_ids.discard(holder[0])
            if self._destroyed:
                return
            callback()

        try:
            aid = self.root.after(max(1, int(delay_ms)), _wrapped)
        except tk.TclError:
            return None
        holder.append(aid)
        self._after_ids.add(aid)
        return aid

    def _cancel_all_after(self) -> None:
        self._countdown_after_id = None
        for aid in list(self._after_ids):
            try:
                self.root.after_cancel(aid)
            except tk.TclError:
                pass
            self._after_ids.discard(aid)

    def _cancel_countdown_tick(self) -> None:
        with self._session_lock:
            aid = self._countdown_after_id
            self._countdown_after_id = None
        if aid is None:
            return
        if threading.current_thread() is threading.main_thread():
            try:
                self.root.after_cancel(aid)
            except tk.TclError:
                pass
            self._after_ids.discard(aid)
        elif not self._destroyed:
            self.ui_queue.put(("cancel_after", aid))

    def _schedule_countdown_tick(self) -> None:
        self._cancel_countdown_tick()
        if self._destroyed:
            return
        refresh_ms = max(50, int(self.settings.schedule.countdown_refresh_ms))
        self._countdown_after_id = self._schedule_after(refresh_ms, self._tick_countdown)

    def _tick_countdown(self) -> None:
        self._countdown_after_id = None
        if self._destroyed:
            return
        with self._session_lock:
            cam_active = self._camera_controller is not None
            sched_active = self._schedule_thread is not None
            session = self._attendance_session
            sched_dec = self._last_schedule_decision

        if cam_active and session is not None:
            if self.time_label is not None and self.time_label.winfo_exists():
                rem = session.remaining_seconds(self.now_provider())
                rem_str = format_countdown(rem)
                self.time_label.configure(text=f"Davomat tugashiga qolgan vaqt: {rem_str}")
                self._last_countdown_update_mono = time.monotonic()
            self._schedule_countdown_tick()
        elif sched_active and sched_dec is not None:
            now = self.now_provider()
            if self.current_time_label is not None and self.current_time_label.winfo_exists():
                self.current_time_label.configure(text=f"Joriy vaqt: {now.strftime('%H:%M:%S')}")
            if (
                self.remaining_time_label is not None
                and self.remaining_time_label.winfo_exists()
                and sched_dec.next_window is not None
            ):
                target = sched_dec.next_window.start
                if target.tzinfo is not None and now.tzinfo is not None:
                    wait_sec = (
                        target.astimezone(timezone.utc) - now.astimezone(timezone.utc)
                    ).total_seconds()
                else:
                    wait_sec = (target - now).total_seconds()
                self.remaining_time_label.configure(
                    text=f"Qolgan vaqt: {format_countdown(max(0.0, wait_sec))}"
                )
            self._schedule_countdown_tick()

    def _poll_ui_queue(self) -> None:
        if self._destroyed:
            return
        try:
            processed = 0
            while processed < 64:
                try:
                    item = self.ui_queue.get_nowait()
                except queue.Empty:
                    break
                processed += 1
                try:
                    kind, payload = item
                    self._handle_queue_item(kind, payload)
                except Exception as exc:
                    logger.exception("Error handling UI queue item (%r): %s", item, exc)
        finally:
            if not self._destroyed:
                self._schedule_after(50, self._poll_ui_queue)

    def _handle_queue_item(self, kind: str, payload: Any) -> None:
        if kind == "camera_event":
            if isinstance(payload, CameraEvent):
                self._handle_camera_event(payload)
            else:
                session_id, ev = payload
                if not isinstance(ev, CameraEvent):
                    raise TypeError(f"Expected CameraEvent, got {type(ev).__name__}")
                self._handle_camera_event(ev, session_id=session_id)
        elif kind == "schedule_decision":
            if isinstance(payload, ScheduleDecision):
                self._handle_schedule_decision(payload)
            else:
                sched_id, decision = payload
                self._handle_schedule_decision(decision, schedule_id=sched_id)
        elif kind == "schedule_ready":
            if isinstance(payload, tuple) and len(payload) == 4:
                sched_id, decision, camera_source, database = payload
                self._handle_schedule_ready(
                    decision, camera_source, database, schedule_id=sched_id
                )
            else:
                decision, camera_source, database = payload
                self._handle_schedule_ready(decision, camera_source, database)
        elif kind == "email_result":
            result, target_screen = payload
            self._handle_email_result(result, target_screen)
        elif kind == "auto_email_result":
            self._handle_auto_email_result(payload)
        elif kind == "smtp_test_result":
            ok, msg = payload
            self._handle_smtp_test_result(ok, msg)
        elif kind == "session_status":
            if not self._destroyed:
                self.session_status_var.set(str(payload))
        elif kind == "cancel_after":
            if not self._destroyed and payload:
                try:
                    self.root.after_cancel(str(payload))
                except tk.TclError:
                    pass
                self._after_ids.discard(str(payload))

    def _handle_camera_event(
        self, ev: CameraEvent, *, session_id: int | None = None
    ) -> None:
        if session_id is not None:
            with self._session_lock:
                if session_id != self._active_camera_session_id:
                    return

        if ev.event_type == "started":
            self.session_status_var.set("Kamera sessiyasi faol")
            self._append_status_log(f"[{ev.timestamp.strftime('%H:%M:%S')}] {ev.message}")
            if ev.mode == "attendance":
                self._last_countdown_update_mono = 0.0
                self._schedule_countdown_tick()
        elif ev.event_type == "timer":
            refresh_ms = max(50, int(self.settings.schedule.countdown_refresh_ms))
            now_mono = time.monotonic()
            if (
                self._last_countdown_update_mono == 0.0
                or (now_mono - self._last_countdown_update_mono) * 1000.0 >= refresh_ms
            ):
                if self.time_label is not None and self.time_label.winfo_exists():
                    rem_str = format_countdown(ev.remaining_seconds or 0.0)
                    self.time_label.configure(
                        text=f"Davomat tugashiga qolgan vaqt: {rem_str}"
                    )
                self._last_countdown_update_mono = now_mono
        elif ev.event_type == "detection":
            line = (
                f"[{ev.timestamp.strftime('%H:%M:%S')}] {ev.display_name} — {ev.status} | "
                f"O'xshashlik: {ev.probability:.1%} | O'xshamaslik: {1.0 - ev.probability:.1%} | "
                f"Masofa: {ev.mean_distance:.4f} (std: {ev.std_dev:.4f})"
            )
            self._append_status_log(line)
        elif ev.event_type == "error":
            self.session_status_var.set("Xatolik yuz berdi")
            self._append_status_log(f"[XATO] {ev.message}")
            if ev.reason == "legacy_database":
                messagebox.showwarning("Ogohlantirish", ev.message)
            else:
                messagebox.showerror("Xato", ev.message)
        elif ev.event_type == "completed":
            self._cancel_countdown_tick()
            with self._session_lock:
                if session_id is None or session_id == self._active_camera_session_id:
                    self._camera_controller = None
                    if self._camera_bridge_stop is not None:
                        self._camera_bridge_stop.set()
                        self._camera_bridge_stop = None
                    self._camera_bridge_thread = None
            if ev.mode == "attendance":
                if ev.reason in ("legacy_database", "camera_open_error", "camera_not_opened"):
                    self.attendance = {}
                    return
                self.attendance = dict(ev.records or {})
                if not self._destroyed:
                    self.session_status_var.set("Davomat yakunlandi")
                if not self._destroyed and self.attendance:
                    artifacts: ReportArtifacts | None = None
                    try:
                        artifacts = export_attendance_report(
                            self.attendance,
                            self.settings.paths.reports_dir,
                            prefix=self.settings.paths.excel_prefix,
                            settings=self.settings.reporting_ui,
                            charts_dir=self.settings.paths.charts_dir,
                            chart_prefix=self.settings.paths.chart_prefix,
                            save_chart_png=not self.settings.paths.cleanup_temp_charts,
                        )
                        self.last_report_artifacts = artifacts
                        self.filename = str(artifacts.excel_path)
                        self.email_file_var.set(str(artifacts.excel_path))
                        self._append_status_log(f"Hisobot saqlandi: {artifacts.excel_path}")
                    except Exception as exc:
                        messagebox.showerror("Hisobot Xatosi", f"Hisobotni saqlashda xato: {exc}")
                    if artifacts is not None and self.smtp_settings.auto_send_after_attendance:
                        self._trigger_auto_send_emails(artifacts.excel_path)
                    if ev.reason in ("deadline_reached", "esc_pressed"):
                        self.show_summary()
            else:
                if not self._destroyed:
                    self.session_status_var.set("Kuzatuv yakunlandi")

    def _handle_schedule_decision(
        self, decision: ScheduleDecision, *, schedule_id: int | None = None
    ) -> None:
        if schedule_id is not None:
            with self._session_lock:
                if schedule_id != self._active_schedule_session_id:
                    return
        self._last_schedule_decision = decision
        if self.day_label is not None and self.day_label.winfo_exists():
            self.day_label.configure(text=f"Joriy kun: {_DAY_LABELS_UZ.get(decision.current_day, decision.current_day)}")
        if self.current_time_label is not None and self.current_time_label.winfo_exists():
            self.current_time_label.configure(text=f"Joriy vaqt: {decision.evaluated_at.strftime('%H:%M:%S')}")
        if self.start_time_label is not None and self.start_time_label.winfo_exists():
            if decision.next_window is not None:
                self.start_time_label.configure(
                    text=f"Jadval bo'yicha boshlanish vaqti: {decision.next_window.day} {decision.next_window.start.strftime('%H:%M')}"
                )
            elif decision.active_window is not None:
                self.start_time_label.configure(
                    text=f"Jadval bo'yicha boshlanish vaqti: {decision.active_window.start.strftime('%H:%M')}"
                )
        if self.remaining_time_label is not None and self.remaining_time_label.winfo_exists():
            wait_str = format_countdown(decision.wait_seconds or 0.0)
            self.remaining_time_label.configure(text=f"Qolgan vaqt: {wait_str}")

    def _handle_schedule_ready(
        self,
        decision: ScheduleDecision | None,
        camera_source: int | str,
        database: dict[str, Any],
        *,
        schedule_id: int | None = None,
    ) -> None:
        with self._session_lock:
            if schedule_id is not None and schedule_id != self._active_schedule_session_id:
                return
            self._schedule_thread = None
            self._schedule_stop_event = None
            self._active_schedule_session_id = None
            self._last_schedule_decision = None
        self._cancel_countdown_tick()
        if self._destroyed or decision is None:
            return
        if decision.status == "active" and decision.active_window is not None:
            self.show_attendance_setup(probe_cameras=False, preserve_selection=True)
            self._launch_attendance_camera(
                camera_source=camera_source,
                database=database,
                late_deadline=decision.active_window.late,
                deadline=decision.active_window.end,
                start_time=decision.active_window.start,
            )
        elif decision.status == "inactive":
            self.session_status_var.set("Jadval faol emas")
            messagebox.showinfo(
                "Jadval",
                "Jadval bo'yicha barcha kunlar dam olish kuni sifatida belgilangan.",
            )

    def _handle_email_result(self, result: EmailDeliveryResult, target_screen: str | None) -> None:
        if self.email_progress_label is not None and self.email_progress_label.winfo_exists():
            self.email_progress_label.destroy()
            self.email_progress_label = None
        if self.email_send_btn is not None and self.email_send_btn.winfo_exists():
            self.email_send_btn.configure(state=tk.NORMAL)

        if result.success:
            messagebox.showinfo(
                "Muvaffaqiyat",
                f"Hisobot {result.recipient} manziliga muvaffaqiyatli yuborildi!",
            )
            if target_screen == "summary":
                self.show_summary()
        else:
            messagebox.showerror("Xato", f"Email yuborishda xato: {result.error}")

    def _handle_auto_email_result(self, result: EmailDeliveryResult) -> None:
        if result.success:
            self._append_status_log(
                f"Avtomatik email yuborildi: {result.recipient}"
            )
        else:
            logger.warning(
                "Auto-send email to %s failed: %s", result.recipient, result.error
            )
            self._append_status_log(
                f"[XATO] Avtomatik email yuborilmadi ({result.recipient}): {result.error}"
            )

    def _trigger_auto_send_emails(self, attachment_path: Path) -> None:
        smtp_errors = validate_smtp_settings(self.smtp_settings)
        if smtp_errors:
            err_msg = "; ".join(smtp_errors)
            logger.warning("Auto-send skipped due to invalid SMTP settings: %s", err_msg)
            self._append_status_log(
                f"[OGOHLANTIRISH] Avtomatik email yuborilmadi (SMTP sozlamalari noto'g'ri): {err_msg}"
            )
            return

        try:
            contacts = ContactsStore(self.settings.paths.contacts_path).load()
        except Exception as exc:
            logger.warning("Auto-send contacts load failed: %s", exc)
            self._append_status_log(
                f"[OGOHLANTIRISH] Avtomatik email uchun kontaktlar o'qilmadi: {exc}"
            )
            return

        if not contacts:
            logger.info("Auto-send skipped: no saved contacts.")
            self._append_status_log("Avtomatik email: saqlangan kontaktlar topilmadi.")
            return

        sent_count = 0
        for name, info in contacts.items():
            raw_email = info.get("email", "") if isinstance(info, dict) else ""
            try:
                recipient = validate_recipient_email(raw_email)
            except ValueError as exc:
                logger.warning("Auto-send skipped invalid contact %r: %s", name, exc)
                self._append_status_log(
                    f"[OGOHLANTIRISH] Noto'g'ri kontakt emaili ({name}): {exc}"
                )
                continue
            sent_count += 1
            send_attendance_email_async(
                self.smtp_settings,
                recipient,
                attachment_path=attachment_path,
                ssl_context=self.ssl_context,
                on_complete=lambda res: self.ui_queue.put(("auto_email_result", res)),
            )

        if sent_count:
            self._append_status_log(
                f"Avtomatik email yuborilmoqda ({sent_count} ta kontakt)..."
            )

    def _handle_smtp_test_result(self, ok: bool, message: str) -> None:
        if self._smtp_test_btn is not None and self._smtp_test_btn.winfo_exists():
            self._smtp_test_btn.configure(state=tk.NORMAL)
        self._smtp_test_status_var.set(message)
        if ok:
            messagebox.showinfo("SMTP Ulanish", message)
        else:
            messagebox.showerror("SMTP Ulanish Xatosi", message)

    def _append_status_log(self, line: str) -> None:
        if self.status_text is not None and self.status_text.winfo_exists():
            self.status_text.insert(tk.END, line + "\n")
            self.status_text.see(tk.END)

    # ------------------------------------------------------------------
    # Lifecycle & Stop Controls
    # ------------------------------------------------------------------

    def stop_attendance(self) -> None:
        """Idempotently stop any active camera session or scheduled-wait thread."""
        self._cancel_countdown_tick()
        with self._session_lock:
            stop_ev = self._schedule_stop_event
            self._schedule_stop_event = None
            sched_thread = self._schedule_thread
            self._schedule_thread = None
            self._active_schedule_session_id = None
            self._last_schedule_decision = None

            cam_ctrl = self._camera_controller
            self._camera_controller = None
            bridge_stop = self._camera_bridge_stop
            self._camera_bridge_stop = None
            bridge_thread = self._camera_bridge_thread
            self._camera_bridge_thread = None

        if stop_ev is not None:
            stop_ev.set()
        if cam_ctrl is not None:
            try:
                cam_ctrl.stop(reason="stopped", wait_timeout=2.0)
            except Exception as exc:
                logger.warning("Error stopping camera controller: %s", exc)
        if bridge_stop is not None:
            bridge_stop.set()
        if (
            bridge_thread is not None
            and bridge_thread is not threading.current_thread()
            and bridge_thread.is_alive()
        ):
            bridge_thread.join(timeout=1.0)
        if (
            sched_thread is not None
            and sched_thread is not threading.current_thread()
            and sched_thread.is_alive()
        ):
            sched_thread.join(timeout=1.5)

        if not self._destroyed:
            if threading.current_thread() is threading.main_thread():
                self.session_status_var.set("To'xtatildi")
            else:
                self.ui_queue.put(("session_status", "To'xtatildi"))

    def quit_application(self) -> None:
        """Cleanly cancel timers, stop worker threads, close OpenCV windows, and destroy Tk."""
        if self._destroyed:
            return
        self._destroyed = True
        self.stop_attendance()
        self._cancel_all_after()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            if self.root.winfo_exists():
                self.root.destroy()
        except tk.TclError:
            pass

    on_close = quit_application

    # ------------------------------------------------------------------
    # Screen 1: Attendance Setup & Live Session (`Davomat`)
    # ------------------------------------------------------------------

    def _apply_camera_choice_from_settings(self, cam_options: list[str]) -> list[str]:
        options = list(cam_options)
        default_src = self.settings.camera.default_camera_source.strip()
        try:
            parsed_default = parse_camera_source(default_src)
        except ValueError:
            parsed_default = default_src

        if isinstance(parsed_default, int):
            matching = [opt for opt in options if opt.endswith(f"Indeks: {parsed_default})")]
            if matching:
                self.camera_choice.set(matching[0])
            else:
                target_opt = f"Kamera {parsed_default} (Indeks: {parsed_default})"
                ip_idx = options.index("IP Camera") if "IP Camera" in options else len(options)
                options.insert(ip_idx, target_opt)
                self.camera_choice.set(target_opt)
        else:
            self.camera_choice.set("IP Camera")
            self.ip_url_var.set(default_src)
        return options

    def show_attendance_setup(
        self, *, probe_cameras: bool = True, preserve_selection: bool = False
    ) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="Davomat Sozlamalari va Boshqaruv",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        _, inner = self._create_scrollable_container(frame)

        # Mode selection
        mode_box = tk.LabelFrame(inner, text="Davomat Rejimi", bg=bg, padx=10, pady=8)
        mode_box.pack(fill=tk.X, pady=4)
        tk.Radiobutton(
            mode_box,
            text="Qo'lda (Manual)",
            variable=self.mode_choice,
            value="manual",
            command=self.toggle_mode_input,
            bg=bg,
        ).pack(side=tk.LEFT, padx=8)
        tk.Radiobutton(
            mode_box,
            text="Jadval bo'yicha",
            variable=self.mode_choice,
            value="schedule",
            command=self.toggle_mode_input,
            bg=bg,
        ).pack(side=tk.LEFT, padx=8)

        # Files & Camera grid
        files_box = tk.LabelFrame(inner, text="Baza va Kamera", bg=bg, padx=10, pady=8)
        files_box.pack(fill=tk.X, pady=4)
        files_box.grid_columnconfigure(1, weight=1)

        if not self.db_select_var.get().strip():
            self.db_select_var.set(self.settings.paths.database_path)
        tk.Label(files_box, text="Baza tanlash:", bg=bg).grid(row=0, column=0, sticky="w", pady=3)
        tk.Entry(files_box, textvariable=self.db_select_var, width=42).grid(
            row=0, column=1, sticky="ew", padx=6, pady=3
        )
        tk.Button(
            files_box,
            text="Fayl tanlash",
            command=self._browse_attendance_db,
        ).grid(row=0, column=2, padx=4, pady=3)

        tk.Label(files_box, text="Kamera:", bg=bg).grid(row=1, column=0, sticky="w", pady=3)
        cam_row = tk.Frame(files_box, bg=bg)
        cam_row.grid(row=1, column=1, columnspan=2, sticky="ew", pady=3)
        if probe_cameras or not self._cached_camera_options:
            cam_options = self._get_camera_options()
            self._cached_camera_options = list(cam_options)
        else:
            cam_options = list(self._cached_camera_options)

        current_cam_choice = self.camera_choice.get().strip()
        if preserve_selection and current_cam_choice:
            if current_cam_choice != "IP Camera" and current_cam_choice not in cam_options:
                ip_idx = (
                    cam_options.index("IP Camera")
                    if "IP Camera" in cam_options
                    else len(cam_options)
                )
                cam_options.insert(ip_idx, current_cam_choice)
        else:
            cam_options = self._apply_camera_choice_from_settings(cam_options)

        self.camera_menu = tk.OptionMenu(cam_row, self.camera_choice, *cam_options)
        self.camera_menu.pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(
            cam_row,
            text="Kameralarni aniqlash",
            command=self._refresh_cameras,
        ).pack(side=tk.LEFT, padx=4)

        tk.Label(files_box, text="IP URL:", bg=bg).grid(row=2, column=0, sticky="w", pady=3)
        self.ip_entry = tk.Entry(files_box, textvariable=self.ip_url_var, width=42)
        self.ip_entry.grid(row=2, column=1, columnspan=2, sticky="ew", padx=6, pady=3)

        # Schedule-mode frame
        self.schedule_frame = tk.LabelFrame(inner, text="Jadval fayli", bg=bg, padx=10, pady=8)
        self.schedule_frame.grid_columnconfigure(1, weight=1)
        if not self.schedule_var.get().strip():
            self.schedule_var.set(self.settings.schedule.schedule_file)
        tk.Label(self.schedule_frame, text="Jadval fayli:", bg=bg).grid(row=0, column=0, sticky="w", pady=3)
        tk.Entry(self.schedule_frame, textvariable=self.schedule_var, width=42).grid(
            row=0, column=1, sticky="ew", padx=6, pady=3
        )
        tk.Button(
            self.schedule_frame,
            text="Jadval tanlash",
            command=self._browse_attendance_schedule,
        ).grid(row=0, column=2, padx=4, pady=3)

        # Manual-mode frame
        self.manual_container = tk.LabelFrame(inner, text="Qo'lda Vaqt Sozlamalari", bg=bg, padx=10, pady=8)

        presets = [str(p) for p in self.settings.schedule.timer_presets] or ["5", "10", "15", "30"]
        if self.late_deadline_var.get() not in presets:
            self.late_deadline_var.set(presets[0])
        if self.deadline_var.get() not in presets:
            self.deadline_var.set(presets[0])

        now_dt = self.now_provider()
        late_default = now_dt + timedelta(minutes=15)
        end_default = now_dt + timedelta(minutes=60)
        self.late_hour_var.set(str(late_default.hour))
        self.late_minute_var.set(str(late_default.minute))
        self.hour_var.set(str(end_default.hour))
        self.minute_var.set(str(end_default.minute))

        # Late deadline sub-section
        late_hdr = tk.Frame(self.manual_container, bg=bg)
        late_hdr.pack(fill=tk.X, pady=2)
        tk.Label(late_hdr, text="Kech qolish chegarasi:", bg=bg, font=(font_family, 10, "bold")).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        tk.Radiobutton(
            late_hdr,
            text="Soat bo'yicha",
            variable=self.late_deadline_choice,
            value="time",
            command=self.toggle_late_deadline_input,
            bg=bg,
        ).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(
            late_hdr,
            text="Taymer bo'yicha",
            variable=self.late_deadline_choice,
            value="timer",
            command=self.toggle_late_deadline_input,
            bg=bg,
        ).pack(side=tk.LEFT, padx=4)

        self.late_time_frame = tk.Frame(self.manual_container, bg=bg)
        tk.Label(self.late_time_frame, text="Kech qolish Soat (0-23):", bg=bg).grid(row=0, column=0, padx=4, pady=2)
        self.late_hour_entry = tk.Entry(self.late_time_frame, textvariable=self.late_hour_var, width=6)
        self.late_hour_entry.grid(row=0, column=1, padx=4, pady=2)
        tk.Label(self.late_time_frame, text="Kech qolish Daqiqa (0-59):", bg=bg).grid(row=0, column=2, padx=4, pady=2)
        self.late_minute_entry = tk.Entry(self.late_time_frame, textvariable=self.late_minute_var, width=6)
        self.late_minute_entry.grid(row=0, column=3, padx=4, pady=2)

        self.late_timer_frame = tk.Frame(self.manual_container, bg=bg)
        tk.Label(self.late_timer_frame, text="Kech qolish taymer (daqiqa):", bg=bg).grid(
            row=0, column=0, padx=4, pady=2
        )
        self.late_timer_menu = tk.OptionMenu(self.late_timer_frame, self.late_deadline_var, *presets)
        self.late_timer_menu.grid(row=0, column=1, padx=4, pady=2)

        # Final deadline sub-section
        end_hdr = tk.Frame(self.manual_container, bg=bg)
        end_hdr.pack(fill=tk.X, pady=(8, 2))
        tk.Label(end_hdr, text="Davomat tugash vaqti:", bg=bg, font=(font_family, 10, "bold")).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        tk.Radiobutton(
            end_hdr,
            text="Soat bo'yicha",
            variable=self.deadline_choice,
            value="time",
            command=self.toggle_deadline_input,
            bg=bg,
        ).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(
            end_hdr,
            text="Taymer bo'yicha",
            variable=self.deadline_choice,
            value="timer",
            command=self.toggle_deadline_input,
            bg=bg,
        ).pack(side=tk.LEFT, padx=4)

        self.time_frame = tk.Frame(self.manual_container, bg=bg)
        tk.Label(self.time_frame, text="Tugash Soat (0-23):", bg=bg).grid(row=0, column=0, padx=4, pady=2)
        self.hour_entry = tk.Entry(self.time_frame, textvariable=self.hour_var, width=6)
        self.hour_entry.grid(row=0, column=1, padx=4, pady=2)
        tk.Label(self.time_frame, text="Tugash Daqiqa (0-59):", bg=bg).grid(row=0, column=2, padx=4, pady=2)
        self.minute_entry = tk.Entry(self.time_frame, textvariable=self.minute_var, width=6)
        self.minute_entry.grid(row=0, column=3, padx=4, pady=2)

        self.timer_frame = tk.Frame(self.manual_container, bg=bg)
        tk.Label(self.timer_frame, text="Taymer (daqiqa):", bg=bg).grid(row=0, column=0, padx=4, pady=2)
        self.deadline_timer_menu = tk.OptionMenu(self.timer_frame, self.deadline_var, *presets)
        self.deadline_timer_menu.grid(row=0, column=1, padx=4, pady=2)

        self.toggle_mode_input()

        # Action bar
        action_row = tk.Frame(inner, bg=bg, pady=8)
        action_row.pack(fill=tk.X)
        tk.Button(
            action_row,
            text="Davomatni Boshlash",
            command=self.start_attendance,
            bg="#16a34a",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            action_row,
            text="To'xtatish",
            command=self.stop_attendance,
            bg="#dc2626",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            action_row,
            text="Video Kuzatuv",
            command=self.start_surveillance,
            bg="#0284c7",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=4)

        # Live status, countdown, and detection log
        live_box = tk.LabelFrame(inner, text="Sessiya Holati va Jurnal", bg=bg, padx=10, pady=8)
        live_box.pack(fill=tk.BOTH, expand=True, pady=4)

        tk.Label(
            live_box,
            textvariable=self.session_status_var,
            font=(font_family, 10, "bold"),
            bg=bg,
            fg="#1e40af",
        ).pack(anchor="w")

        self.time_label = tk.Label(
            live_box,
            text="Davomat tugashiga qolgan vaqt: 00:00:00",
            font=(font_family, 12, "bold"),
            bg=bg,
        )
        self.time_label.pack(anchor="w", pady=(2, 6))

        self.status_text = tk.Text(live_box, height=10, width=78, wrap=tk.WORD)
        self.status_text.pack(fill=tk.BOTH, expand=True)

    def _get_camera_options(self) -> list[str]:
        try:
            cams = detect_available_cameras(
                max_index=self.settings.camera.max_camera_probe_index,
                backend=self.settings.camera.camera_backend,
                video_capture_factory=self.video_capture_factory,
            )
        except Exception:
            cams = []
        options = [label for _, label in cams]
        if not options:
            options.append("Kamera 0 (Indeks: 0)")
        options.append("IP Camera")
        return options

    def _refresh_cameras(self) -> None:
        options = self._get_camera_options()
        if self.camera_menu is not None and self.camera_menu.winfo_exists():
            menu = self.camera_menu["menu"]
            menu.delete(0, "end")
            for opt in options:
                menu.add_command(label=opt, command=tk._setit(self.camera_choice, opt))
            if self.camera_choice.get() not in options:
                self.camera_choice.set(options[0])

    def _browse_attendance_db(self) -> None:
        path = filedialog.askopenfilename(
            title="Yuz bazasini tanlang",
            filetypes=[("NumPy files", "*.npy"), ("All files", "*.*")],
        )
        if path:
            self.db_select_var.set(path)

    def _browse_attendance_schedule(self) -> None:
        path = filedialog.askopenfilename(
            title="Jadval faylini tanlang",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self.schedule_var.set(path)

    def toggle_late_deadline_input(self) -> None:
        if self.late_time_frame is None or self.late_timer_frame is None:
            return
        self.late_time_frame.pack_forget()
        self.late_timer_frame.pack_forget()
        if self.mode_choice.get() != "manual":
            return
        if self.late_deadline_choice.get() == "time":
            self.late_time_frame.pack(fill=tk.X, pady=2)
        else:
            self.late_timer_frame.pack(fill=tk.X, pady=2)

    def toggle_deadline_input(self) -> None:
        if self.time_frame is None or self.timer_frame is None:
            return
        self.time_frame.pack_forget()
        self.timer_frame.pack_forget()
        if self.mode_choice.get() != "manual":
            return
        if self.deadline_choice.get() == "time":
            self.time_frame.pack(fill=tk.X, pady=2)
        else:
            self.timer_frame.pack(fill=tk.X, pady=2)

    def toggle_mode_input(self) -> None:
        """Keep manual vs schedule and time vs timer controls strictly mutually exclusive."""
        if self.manual_container is None or self.schedule_frame is None:
            return
        if self.mode_choice.get() == "manual":
            self.schedule_frame.pack_forget()
            self.manual_container.pack(fill=tk.X, pady=4)
            self.toggle_late_deadline_input()
            self.toggle_deadline_input()
        else:
            if self.late_time_frame is not None:
                self.late_time_frame.pack_forget()
            if self.late_timer_frame is not None:
                self.late_timer_frame.pack_forget()
            if self.time_frame is not None:
                self.time_frame.pack_forget()
            if self.timer_frame is not None:
                self.timer_frame.pack_forget()
            self.manual_container.pack_forget()
            self.schedule_frame.pack(fill=tk.X, pady=4)

    def _resolve_selected_camera_source(self) -> int | str:
        cam_val = self.camera_choice.get().strip()
        if cam_val == "IP Camera":
            url = self.ip_url_var.get().strip()
            if not url:
                raise ValueError("IP kamera URL kiritilmadi!")
            return parse_camera_source(url)
        if not cam_val:
            return parse_camera_source(self.settings.camera.default_camera_source)
        return parse_camera_source(cam_val)

    def _resolve_manual_deadlines(self) -> tuple[datetime, datetime]:
        now = self.now_provider()
        if self.deadline_choice.get() == "time":
            if self.hour_entry is not None and self.hour_entry.winfo_exists():
                raw_eh = self.hour_entry.get()
            else:
                raw_eh = self.hour_var.get()
            if self.minute_entry is not None and self.minute_entry.winfo_exists():
                raw_em = self.minute_entry.get()
            else:
                raw_em = self.minute_var.get()
            eh = _parse_int_field(raw_eh, "Tugash soati")
            em = _parse_int_field(raw_em, "Tugash daqiqasi")
            if not (0 <= eh <= 23 and 0 <= em <= 59):
                raise ValueError("Soat 0-23, daqiqa 0-59 oralig'ida bo'lishi kerak!")
            end_dt = now.replace(hour=eh, minute=em, second=0, microsecond=0)
            end_rolled = end_dt <= now
            if end_rolled:
                end_dt = end_dt + timedelta(days=1)
        else:
            mins = _parse_int_field(self.deadline_var.get(), "Tugash taymeri")
            if mins < 1:
                raise ValueError("Taymer daqiqasi kamida 1 bo'lishi kerak!")
            end_dt = now + timedelta(minutes=mins)
            end_rolled = False

        if self.late_deadline_choice.get() == "time":
            if self.late_hour_entry is not None and self.late_hour_entry.winfo_exists():
                raw_lh = self.late_hour_entry.get()
            else:
                raw_lh = self.late_hour_var.get()
            if self.late_minute_entry is not None and self.late_minute_entry.winfo_exists():
                raw_lm = self.late_minute_entry.get()
            else:
                raw_lm = self.late_minute_var.get()
            lh = _parse_int_field(raw_lh, "Kech qolish soati")
            lm = _parse_int_field(raw_lm, "Kech qolish daqiqasi")
            if not (0 <= lh <= 23 and 0 <= lm <= 59):
                raise ValueError("Soat 0-23, daqiqa 0-59 oralig'ida bo'lishi kerak!")
            late_dt = now.replace(hour=lh, minute=lm, second=0, microsecond=0)
            if late_dt <= now:
                if (
                    end_rolled
                    or (
                        self.deadline_choice.get() == "timer"
                        and end_dt.date() > now.date()
                    )
                ) and (
                    (late_dt + timedelta(days=1)) < end_dt
                    or (now - late_dt) > timedelta(hours=12)
                ):
                    late_dt = late_dt + timedelta(days=1)
        else:
            mins = _parse_int_field(self.late_deadline_var.get(), "Kech qolish taymeri")
            if mins < 1:
                raise ValueError("Taymer daqiqasi kamida 1 bo'lishi kerak!")
            late_dt = now + timedelta(minutes=mins)

        if late_dt >= end_dt:
            raise ValueError("Kech qolish chegarasi umumiy tugash vaqtidan oldin bo'lishi kerak!")
        return late_dt, end_dt

    def start_attendance(self) -> None:
        """Validate inputs, reset session state, and start background attendance or schedule wait."""
        self.stop_attendance()
        with self._session_lock:
            self._active_camera_session_id = None
        self.attendance = {}
        self._attendance_session = None

        if self.face_engine is None:
            messagebox.showerror(
                "Model Xatosi",
                f"Yuzni tanish modeli ishga tushmadi: {self._engine_error or 'Noma`lum xato'}",
            )
            return

        db_path = self.db_select_var.get().strip() or self.settings.paths.database_path
        if not db_path:
            messagebox.showerror("Xato", "Baza tanlanmadi!")
            return

        try:
            database = FaceDatabaseStore.load(db_path, allow_legacy=False)
        except LegacyDatabaseError as exc:
            messagebox.showwarning("Ogohlantirish", str(exc))
            return
        except FileNotFoundError:
            messagebox.showerror("Xato", f"Baza fayli topilmadi: {db_path}")
            return
        except Exception as exc:
            messagebox.showerror("Xato", f"Baza faylini yuklashda xato: {exc}")
            return

        try:
            camera_source = self._resolve_selected_camera_source()
        except ValueError as exc:
            messagebox.showerror("Xato", str(exc))
            return

        if self.mode_choice.get() == "manual":
            try:
                late_dt, end_dt = self._resolve_manual_deadlines()
            except ValueError as exc:
                messagebox.showerror("Xato", str(exc))
                return
            self._launch_attendance_camera(
                camera_source=camera_source,
                database=database,
                late_deadline=late_dt,
                deadline=end_dt,
                start_time=self.now_provider(),
            )
        else:
            sched_path = self.schedule_var.get().strip() or self.settings.schedule.schedule_file
            try:
                schedule_data = ScheduleStore(sched_path).load()
            except Exception as exc:
                messagebox.showerror("Xato", f"Jadval fayli tanlanmadi yoki noto'g'ri: {exc}")
                return
            self._start_schedule_wait(schedule_data, camera_source, database)

    def _launch_attendance_camera(
        self,
        *,
        camera_source: int | str,
        database: dict[str, Any],
        late_deadline: datetime,
        deadline: datetime,
        start_time: datetime | None = None,
    ) -> None:
        if self.face_engine is None:
            return
        session = AttendanceSession(
            database=database,
            late_deadline=late_deadline,
            deadline=deadline,
            start_time=start_time,
            mark_absent_on_finish=self.settings.schedule.mark_absent_on_finish,
        )
        self._attendance_session = session

        bridge_queue: queue.Queue[CameraEvent] = queue.Queue()
        bridge_stop = threading.Event()

        controller = CameraSessionController(
            camera_settings=self.settings.camera,
            face_engine=self.face_engine,
            session=session,
            database=database,
            camera_source=camera_source,
            mode="attendance",
            video_capture_factory=self.video_capture_factory,
            event_queue=bridge_queue,
            now_provider=self.now_provider,
            emit_frames=False,
        )
        with self._session_lock:
            self._camera_session_seq += 1
            session_id = self._camera_session_seq
            self._active_camera_session_id = session_id
            self._camera_controller = controller
            self._camera_bridge_stop = bridge_stop

        def _forward_events() -> None:
            while not bridge_stop.is_set() or not bridge_queue.empty():
                try:
                    ev = bridge_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.ui_queue.put(("camera_event", (session_id, ev)))
                if ev.event_type == "completed":
                    break

        bridge_thread = threading.Thread(
            target=_forward_events,
            name="ui-camera-event-bridge",
            daemon=True,
        )
        with self._session_lock:
            self._camera_bridge_thread = bridge_thread
        bridge_thread.start()
        self.session_status_var.set("Davomat boshlanmoqda...")
        controller.start()

    def _start_schedule_wait(
        self,
        schedule_data: dict[str, dict[str, str]],
        camera_source: int | str,
        database: dict[str, Any],
    ) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="Jadval bo'yicha kutish rejimi",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 10))

        self.day_label = tk.Label(frame, text="Joriy kun: -", font=(font_family, 11), bg=bg)
        self.day_label.pack(anchor="w", pady=3)
        self.start_time_label = tk.Label(
            frame, text="Jadval bo'yicha boshlanish vaqti: -", font=(font_family, 11), bg=bg
        )
        self.start_time_label.pack(anchor="w", pady=3)
        self.current_time_label = tk.Label(frame, text="Joriy vaqt: -", font=(font_family, 11), bg=bg)
        self.current_time_label.pack(anchor="w", pady=3)
        self.remaining_time_label = tk.Label(
            frame, text="Qolgan vaqt: 00:00:00", font=(font_family, 12, "bold"), bg=bg
        )
        self.remaining_time_label.pack(anchor="w", pady=6)

        tk.Button(
            frame,
            text="To'xtatish",
            command=self._cancel_schedule_wait,
            bg="#dc2626",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(anchor="w", pady=10)

        stop_ev = threading.Event()
        poll_sec = float(self.settings.schedule.schedule_poll_interval_sec)

        with self._session_lock:
            self._schedule_session_seq += 1
            sched_id = self._schedule_session_seq
            self._active_schedule_session_id = sched_id
            self._schedule_stop_event = stop_ev

        def _worker() -> None:
            decision = ScheduleEvaluator.wait_for_active_window(
                schedule_data,
                stop_ev,
                poll_interval_sec=poll_sec,
                now_provider=self.now_provider,
                on_decision=lambda dec: self.ui_queue.put(
                    ("schedule_decision", (sched_id, dec))
                ),
            )
            if not stop_ev.is_set():
                self.ui_queue.put(
                    ("schedule_ready", (sched_id, decision, camera_source, database))
                )

        thread = threading.Thread(target=_worker, name="schedule-wait-worker", daemon=True)
        with self._session_lock:
            self._schedule_thread = thread
        self._schedule_countdown_tick()
        thread.start()

    def _cancel_schedule_wait(self) -> None:
        self.stop_attendance()
        self.show_attendance_setup()

    def start_surveillance(self) -> None:
        self.stop_attendance()
        with self._session_lock:
            self._active_camera_session_id = None
        try:
            camera_source = self._resolve_selected_camera_source()
        except ValueError as exc:
            messagebox.showerror("Xato", str(exc))
            return

        bridge_queue: queue.Queue[CameraEvent] = queue.Queue()
        bridge_stop = threading.Event()
        controller = CameraSessionController(
            camera_settings=self.settings.camera,
            face_engine=self.face_engine,
            camera_source=camera_source,
            mode="surveillance",
            video_capture_factory=self.video_capture_factory,
            event_queue=bridge_queue,
            now_provider=self.now_provider,
            emit_frames=False,
        )
        with self._session_lock:
            self._camera_session_seq += 1
            session_id = self._camera_session_seq
            self._active_camera_session_id = session_id
            self._camera_controller = controller
            self._camera_bridge_stop = bridge_stop

        def _forward() -> None:
            while not bridge_stop.is_set() or not bridge_queue.empty():
                try:
                    ev = bridge_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                self.ui_queue.put(("camera_event", (session_id, ev)))
                if ev.event_type == "completed":
                    break

        bridge_thread = threading.Thread(
            target=_forward, name="ui-surveillance-bridge", daemon=True
        )
        with self._session_lock:
            self._camera_bridge_thread = bridge_thread
        bridge_thread.start()
        self.session_status_var.set("Video Kuzatuv Rejimi faol")
        controller.start()

    # ------------------------------------------------------------------
    # Screen 2: Enrollment (`Ro'yxatdan o'tkazish / Baza Yaratish`)
    # ------------------------------------------------------------------

    def show_create_database(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family
        min_imgs = int(self.settings.recognition.min_enrollment_images)

        tk.Label(
            frame,
            text="Yangi O'quvchi Qo'shish (Baza Yaratish)",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 10))

        form = tk.Frame(frame, bg=bg)
        form.pack(fill=tk.X)
        form.grid_columnconfigure(1, weight=1)

        self._enroll_entries = {}
        fields = [
            ("ism", "Ism:"),
            ("familiya", "Familiya:"),
            ("father_name", "Otasining ismi:"),
            ("fakultet", "Fakultet:"),
            ("yo'nalish", "Yo'nalish:"),
            ("guruh", "Guruh:"),
        ]
        row_idx = 0
        for key, label in fields:
            tk.Label(form, text=label, bg=bg).grid(row=row_idx, column=0, sticky="w", pady=3, padx=(0, 8))
            ent = tk.Entry(form, width=40)
            ent.grid(row=row_idx, column=1, sticky="ew", pady=3)
            self._enroll_entries[key] = ent
            row_idx += 1

        self._enroll_db_var.set(self.settings.paths.database_path)
        tk.Label(form, text="Baza fayli:", bg=bg).grid(row=row_idx, column=0, sticky="w", pady=3, padx=(0, 8))
        tk.Entry(form, textvariable=self._enroll_db_var, width=40).grid(row=row_idx, column=1, sticky="ew", pady=3)
        row_idx += 1

        self._enroll_paths = []
        self._enroll_files_var.set("")
        tk.Label(form, text=f"Suratlar (kamida {min_imgs} ta):", bg=bg).grid(
            row=row_idx, column=0, sticky="w", pady=3, padx=(0, 8)
        )
        tk.Entry(form, textvariable=self._enroll_files_var, width=40).grid(
            row=row_idx, column=1, sticky="ew", pady=3
        )
        tk.Button(form, text="Tanlash", command=self._select_enrollment_images).grid(
            row=row_idx, column=2, padx=6, pady=3
        )

        btn_row = tk.Frame(frame, bg=bg, pady=12)
        btn_row.pack(fill=tk.X)
        tk.Button(
            btn_row,
            text="Saqlash (Ro'yxatdan o'tkazish)",
            command=self._save_enrollment,
            bg="#16a34a",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="Orqaga",
            command=self.show_attendance_setup,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT)

    def _select_enrollment_images(self) -> None:
        paths = filedialog.askopenfilenames(
            title="O'quvchi suratlarini tanlang",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if paths:
            self._enroll_paths = list(paths)
            self._enroll_files_var.set(";".join(self._enroll_paths))

    def _resolve_target_db_path(self, raw_db_input: str) -> Path:
        default_db = Path(self.settings.paths.database_path)
        text = raw_db_input.strip()
        if not text:
            return default_db
        candidate = Path(text)
        if candidate.name == default_db.name or len(candidate.parts) > 1 or text.endswith(".npy"):
            if len(candidate.parts) == 1 and default_db.parent != Path("."):
                return default_db.parent / candidate.name
            return candidate
        return default_db.parent / f"{text}.npy"

    def _save_enrollment(self) -> None:
        min_imgs = int(self.settings.recognition.min_enrollment_images)
        name = self._enroll_entries["ism"].get().strip()
        surname = self._enroll_entries["familiya"].get().strip()
        father_name = self._enroll_entries["father_name"].get().strip()
        faculty = self._enroll_entries["fakultet"].get().strip()
        direction = self._enroll_entries["yo'nalish"].get().strip()
        group = self._enroll_entries["guruh"].get().strip()

        raw_files = self._enroll_files_var.get().strip()
        file_paths = [p.strip() for p in raw_files.split(";") if p.strip()] if raw_files else list(self._enroll_paths)

        if not name or len(file_paths) < min_imgs:
            messagebox.showerror(
                "Xato",
                f"Ism maydonini to'ldiring va kamida {min_imgs} ta surat tanlang!",
            )
            return

        if self.face_engine is None:
            messagebox.showerror("Xato", f"FaceEngine mavjud emas: {self._engine_error or ''}")
            return

        target_db = self._resolve_target_db_path(self._enroll_db_var.get())
        existing_db: dict[str, Any] = {}
        if target_db.exists():
            try:
                existing_db = FaceDatabaseStore.load(target_db, allow_legacy=False)
            except LegacyDatabaseError as exc:
                overwrite = messagebox.askyesno(
                    "Eski Baza",
                    f"{exc}\n\nEski bazani yangi SFace formatida qayta yaratasizmi?",
                )
                if not overwrite:
                    return
                existing_db = {}
            except Exception as exc:
                messagebox.showerror("Xato", f"Bazani o'qishda xato: {exc}")
                return

        embeddings, skipped = self.face_engine.enroll_images(file_paths)
        if len(embeddings) < min_imgs:
            skipped_msg = f"\nO'tkazib yuborilgan fayllar: {', '.join(Path(s).name for s in skipped)}" if skipped else ""
            messagebox.showerror(
                "Xato",
                f"Kamida {min_imgs} ta suratda yuz aniqlanishi kerak! (Aniqlandi: {len(embeddings)}){skipped_msg}",
            )
            return

        student_key = FaceDatabaseStore.make_student_key(existing_db, name, surname, group)
        existing_db[student_key] = {
            "name": name,
            "surname": surname,
            "father_name": father_name,
            "faculty": faculty,
            "direction": direction,
            "group": group,
            "encodings": embeddings,
            "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE,
        }
        try:
            FaceDatabaseStore.save(target_db, existing_db)
        except Exception as exc:
            messagebox.showerror("Xato", f"Bazani saqlashda xato: {exc}")
            return

        extra = f"\nO'tkazib yuborilgan fayllar: {len(skipped)}" if skipped else ""
        messagebox.showinfo("Muvaffaqiyat", f"{student_key} {target_db.name} bazasiga qo'shildi!{extra}")
        self.show_attendance_setup()

    # ------------------------------------------------------------------
    # Screen 3: Scrollable 7-Day Schedule Editor (`Dars Jadvali`)
    # ------------------------------------------------------------------

    def show_create_schedule(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="Haftalik Dars Jadvali (Jadval Yaratish)",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 6))
        tk.Label(
            frame,
            text="Format: HH:MM (dam olish kuni uchun 00:00 / 00:00 / 00:00)",
            font=(font_family, 9),
            fg="#475569",
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        _, inner = self._create_scrollable_container(frame)

        existing: dict[str, dict[str, str]] = {}
        sched_path = Path(self.settings.schedule.schedule_file)
        if sched_path.exists():
            try:
                existing = ScheduleStore(sched_path).load()
            except Exception:
                existing = {}

        tk.Label(inner, text="Kun", font=(font_family, 10, "bold"), bg=bg).grid(
            row=0, column=0, sticky="w", padx=6, pady=4
        )
        tk.Label(inner, text="Boshlanish (HH:MM)", font=(font_family, 10, "bold"), bg=bg).grid(
            row=0, column=1, sticky="w", padx=6, pady=4
        )
        tk.Label(inner, text="Kech qolish (HH:MM)", font=(font_family, 10, "bold"), bg=bg).grid(
            row=0, column=2, sticky="w", padx=6, pady=4
        )
        tk.Label(inner, text="Tugash (HH:MM)", font=(font_family, 10, "bold"), bg=bg).grid(
            row=0, column=3, sticky="w", padx=6, pady=4
        )

        self._schedule_entries = {}
        for row_idx, day in enumerate(WEEKDAYS, start=1):
            day_data = existing.get(day, {})
            default_vals = (
                ("00:00", "00:00", "00:00")
                if day == "Sunday" and not day_data
                else (
                    day_data.get("start", "09:00"),
                    day_data.get("late", "09:15"),
                    day_data.get("end", "10:00"),
                )
            )
            tk.Label(inner, text=f"{_DAY_LABELS_UZ[day]}:", bg=bg).grid(
                row=row_idx, column=0, sticky="w", padx=6, pady=5
            )
            start_ent = tk.Entry(inner, width=10)
            start_ent.insert(0, default_vals[0])
            start_ent.grid(row=row_idx, column=1, padx=6, pady=5)

            late_ent = tk.Entry(inner, width=10)
            late_ent.insert(0, default_vals[1])
            late_ent.grid(row=row_idx, column=2, padx=6, pady=5)

            end_ent = tk.Entry(inner, width=10)
            end_ent.insert(0, default_vals[2])
            end_ent.grid(row=row_idx, column=3, padx=6, pady=5)

            self._schedule_entries[day] = {"start": start_ent, "late": late_ent, "end": end_ent}

        btn_row = tk.Frame(frame, bg=bg, pady=10)
        btn_row.pack(fill=tk.X)
        tk.Button(
            btn_row,
            text="Jadvalni Saqlash",
            command=lambda: self._save_schedule(prompt_path=False),
            bg="#16a34a",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="Boshqa faylga eksport",
            command=lambda: self._save_schedule(prompt_path=True),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="Orqaga",
            command=self.show_attendance_setup,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT)

    def _save_schedule(self, *, prompt_path: bool = False) -> None:
        schedule_data: dict[str, dict[str, str]] = {}
        for day in WEEKDAYS:
            ents = self._schedule_entries[day]
            s_val = ents["start"].get().strip()
            l_val = ents["late"].get().strip()
            e_val = ents["end"].get().strip()
            if not s_val and not l_val and not e_val:
                continue
            schedule_data[day] = {"start": s_val, "late": l_val, "end": e_val}

        errors = ScheduleStore.validate_schedule(schedule_data)
        if errors:
            messagebox.showerror("Jadval Xatosi", "\n".join(errors))
            return

        target_path = Path(self.settings.schedule.schedule_file)
        if prompt_path:
            chosen = filedialog.asksaveasfilename(
                title="Jadval faylini saqlash",
                defaultextension=".json",
                initialfile=target_path.name,
                initialdir=str(target_path.parent) if str(target_path.parent) != "." else None,
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            )
            if not chosen:
                return
            target_path = Path(chosen)

        try:
            ScheduleStore(target_path).save(schedule_data)
            self.schedule_var.set(str(target_path))
            messagebox.showinfo("Muvaffaqiyat", "Jadval saqlandi!")
        except Exception as exc:
            messagebox.showerror("Xato", f"Jadvalni saqlashda xato: {exc}")

    # ------------------------------------------------------------------
    # Screen 4: Summary, Binomial & Embedded Plots (`Hisobot va Tahlil`)
    # ------------------------------------------------------------------

    def show_summary(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="Davomat Yakuni va Hisobot",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        summary_text = tk.Text(frame, height=18, width=82, wrap=tk.WORD)
        summary_text.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        if not self.attendance:
            summary_text.insert(
                tk.END,
                "Hali davomat sessiyasi yakunlanmagan.\n"
                "Davomatni boshlab yakunlaganingizdan so'ng bu yerda batafsil xulosa, "
                "Binomial ehtimollik tahlili va Excel hisoboti ko'rsatiladi.\n",
            )
        else:
            ontime = [
                (k, r) for k, r in self.attendance.items() if r.get("status") == "Kelgan"
            ]
            late = [
                (k, r) for k, r in self.attendance.items() if r.get("status") == "Kech qolgan"
            ]
            absent = [
                (k, r) for k, r in self.attendance.items() if r.get("status") == "Kelmagan"
            ]

            summary_text.insert(tk.END, "Kelganlar:\n")
            for k, r in ontime:
                summary_text.insert(
                    tk.END,
                    f"  - {r.get('name', k)} ({r.get('arrival_time') or '-'})\n",
                )
            summary_text.insert(tk.END, "\nKech qolganlar:\n")
            for k, r in late:
                summary_text.insert(
                    tk.END,
                    f"  - {r.get('name', k)} ({r.get('late_time') or '-'})\n",
                )
            summary_text.insert(tk.END, "\nKelmaganlar:\n")
            for k, r in absent:
                summary_text.insert(tk.END, f"  - {r.get('name', k)}\n")

            if self.settings.reporting_ui.enable_binomial_analysis:
                k_vals, probs, p_att, n_tot = calculate_binomial_distribution(
                    self.attendance,
                    fallback_p=self.settings.reporting_ui.binomial_fallback_p,
                )
                summary_text.insert(
                    tk.END,
                    f"\n=== Ehtimollik Tahlili (n={n_tot}, p={p_att:.4f}) ===\n",
                )
                for kv, pv in zip(k_vals, probs):
                    summary_text.insert(tk.END, f"  K={kv}: P(K)={pv:.6f}\n")

        btn_row = tk.Frame(frame, bg=bg)
        btn_row.pack(fill=tk.X)
        tk.Button(
            btn_row,
            text="Excel Hisobot Yaratish",
            command=self._export_current_report,
            bg="#16a34a",
            fg="white",
            padx=10,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 6))
        tk.Button(
            btn_row,
            text="Taqsimot Chizmasini Ko'rish",
            command=self.show_distribution_plot,
            bg="#2563eb",
            fg="white",
            padx=10,
            pady=6,
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            btn_row,
            text="Ehtimollik Tahlilini Ko'rish",
            command=self.show_probability_analysis,
            bg="#4338ca",
            fg="white",
            padx=10,
            pady=6,
        ).pack(side=tk.LEFT, padx=6)
        tk.Button(
            btn_row,
            text="Bosh menyuga",
            command=self.show_attendance_setup,
            padx=10,
            pady=6,
        ).pack(side=tk.LEFT, padx=6)

    def _export_current_report(self) -> None:
        if not self.attendance:
            messagebox.showinfo("Ma'lumot", "Hisobot yaratish uchun davomat yozuvlari yo'q.")
            return
        try:
            artifacts = export_attendance_report(
                self.attendance,
                self.settings.paths.reports_dir,
                prefix=self.settings.paths.excel_prefix,
                settings=self.settings.reporting_ui,
                charts_dir=self.settings.paths.charts_dir,
                chart_prefix=self.settings.paths.chart_prefix,
                save_chart_png=not self.settings.paths.cleanup_temp_charts,
            )
            self.last_report_artifacts = artifacts
            self.filename = str(artifacts.excel_path)
            self.email_file_var.set(str(artifacts.excel_path))
            messagebox.showinfo("Muvaffaqiyat", f"Hisobot yaratildi: {artifacts.excel_path}")
        except Exception as exc:
            messagebox.showerror("Xato", f"Hisobot yaratishda xato: {exc}")

    def show_distribution_plot(self) -> None:
        if not self.settings.reporting_ui.enable_binomial_analysis:
            messagebox.showinfo("Ma'lumot", "Binomial tahlil tizim sozlamalarida o'chirilgan.")
            return
        k_vals, probs, _, _ = calculate_binomial_distribution(
            self.attendance,
            fallback_p=self.settings.reporting_ui.binomial_fallback_p,
        )
        fig = create_distribution_figure(k_vals, probs, settings=self.settings.reporting_ui)
        top = tk.Toplevel(self.root)
        top.title("Taqsimot Chizmasi (Binomial)")
        top.geometry("760x520")
        canvas = FigureCanvasTkAgg(fig, master=top)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tk.Button(top, text="Yopish", command=top.destroy, pady=4).pack(pady=4)

    def show_probability_analysis(self) -> None:
        if not self.settings.reporting_ui.enable_binomial_analysis:
            messagebox.showinfo("Ma'lumot", "Binomial tahlil tizim sozlamalarida o'chirilgan.")
            return
        k_vals, probs, p_att, n_tot = calculate_binomial_distribution(
            self.attendance,
            fallback_p=self.settings.reporting_ui.binomial_fallback_p,
        )
        top = tk.Toplevel(self.root)
        top.title("Ehtimollik Tahlili")
        top.geometry("640x480")
        txt = tk.Text(top, wrap=tk.WORD)
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        txt.insert(tk.END, f"Jami o'quvchilar (N): {n_tot}\n")
        txt.insert(tk.END, f"Kelish ehtimolligi (p): {p_att:.4f}\n")
        txt.insert(tk.END, f"Kelmaslik ehtimolligi (1-p): {1.0 - p_att:.4f}\n\n")
        for kv, pv in zip(k_vals, probs):
            txt.insert(tk.END, f"K={kv:3d}  ->  P(K)={pv:.6f}\n")
        tk.Button(top, text="Yopish", command=top.destroy, pady=4).pack(pady=4)

    # ------------------------------------------------------------------
    # Screen 5: Similarity Analysis (`O'xshashlik Tahlili`)
    # ------------------------------------------------------------------

    def show_similarity_analysis(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="O'quvchilar O'xshashlik Tahlili",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        if not self.settings.reporting_ui.enable_similarity_analysis:
            tk.Label(
                frame,
                text="O'xshashlik tahlili Tizim Sozlamalarida o'chirilgan.",
                bg=bg,
                fg="#b91c1c",
            ).pack(anchor="w", pady=8)
            return

        row = tk.Frame(frame, bg=bg)
        row.pack(fill=tk.X, pady=4)
        row.grid_columnconfigure(1, weight=1)
        self._sim_db_var.set(self.settings.paths.database_path)
        tk.Label(row, text="Baza tanlash:", bg=bg).grid(row=0, column=0, sticky="w", padx=(0, 6))
        tk.Entry(row, textvariable=self._sim_db_var, width=42).grid(row=0, column=1, sticky="ew", padx=4)
        tk.Button(row, text="Fayl tanlash", command=self._browse_similarity_db).grid(row=0, column=2, padx=4)

        btn_row = tk.Frame(frame, bg=bg, pady=6)
        btn_row.pack(fill=tk.X)
        tk.Button(
            btn_row,
            text="Tahlilni Boshlash",
            command=self.perform_similarity_analysis,
            bg="#7c3aed",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="Orqaga", command=self.show_attendance_setup, padx=10, pady=6).pack(
            side=tk.LEFT
        )

        self._sim_text = tk.Text(frame, height=18, width=80, wrap=tk.WORD)
        self._sim_text.pack(fill=tk.BOTH, expand=True, pady=6)

        # Auto-display when DB already exists cleanly
        if Path(self._sim_db_var.get().strip()).is_file():
            self.perform_similarity_analysis(quiet_missing=True)

    def _browse_similarity_db(self) -> None:
        path = filedialog.askopenfilename(
            title="Yuz bazasini tanlang",
            filetypes=[("NumPy files", "*.npy"), ("All files", "*.*")],
        )
        if path:
            self._sim_db_var.set(path)

    def perform_similarity_analysis(self, *, quiet_missing: bool = False) -> None:
        db_path = self._sim_db_var.get().strip() or self.settings.paths.database_path
        try:
            database = FaceDatabaseStore.load(db_path, allow_legacy=False)
        except LegacyDatabaseError as exc:
            messagebox.showwarning("Ogohlantirish", str(exc))
            return
        except FileNotFoundError:
            if not quiet_missing:
                messagebox.showerror("Xato", f"Baza fayli topilmadi: {db_path}")
            return
        except Exception as exc:
            messagebox.showerror("Xato", f"Bazani yuklashda xato: {exc}")
            return

        pairs = compute_pairwise_similarity(
            database,
            metric=self.settings.recognition.recognition_metric,
            cosine_threshold=self.settings.recognition.cosine_threshold,
            l2_threshold=self.settings.recognition.l2_threshold,
        )
        if self._sim_text is None or not self._sim_text.winfo_exists():
            return
        self._sim_text.delete("1.0", tk.END)
        if not pairs:
            self._sim_text.insert(tk.END, "Taqqoslash uchun kamida 2 ta SFace o'quvchi kerak.\n")
            return
        for pair in pairs:
            self._sim_text.insert(
                tk.END,
                f"{pair.display_name_a} <-> {pair.display_name_b} | "
                f"Metrika: {pair.metric} | Kosinus: {pair.mean_raw_score:.4f} | "
                f"Masofa: {pair.mean_distance:.4f} | "
                f"O'xshashlik: {pair.similarity_prob:.2%} | "
                f"O'xshamaslik: {pair.dissimilarity_prob:.2%}\n",
            )

    # ------------------------------------------------------------------
    # Screen 6: Contacts CRUD (`Kontaktlar`, colon-safe UTF-8)
    # ------------------------------------------------------------------

    def show_contacts_section(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="Kontaktlar Bo'limi",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        form = tk.LabelFrame(frame, text="Yangi Kontakt Qo'shish / Tahrirlash", bg=bg, padx=10, pady=8)
        form.pack(fill=tk.X, pady=4)
        form.grid_columnconfigure(1, weight=1)

        tk.Label(form, text="Ism:", bg=bg).grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        self.contact_name_entry = tk.Entry(form, width=42)
        self.contact_name_entry.grid(row=0, column=1, sticky="ew", pady=4)

        tk.Label(form, text="Email:", bg=bg).grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        self.contact_email_entry = tk.Entry(form, width=42)
        self.contact_email_entry.grid(row=1, column=1, sticky="ew", pady=4)

        btn_row = tk.Frame(form, bg=bg)
        btn_row.grid(row=2, column=0, columnspan=2, sticky="w", pady=6)
        tk.Button(
            btn_row,
            text="Qo'shish / Yangilash",
            command=self._save_contact,
            bg="#0d9488",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="Kontaktni O'chirish",
            command=self._delete_contact,
            bg="#dc2626",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=5,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="Orqaga", command=self.show_attendance_setup, padx=10, pady=5).pack(
            side=tk.LEFT
        )

        list_box = tk.LabelFrame(frame, text="Saqlangan Kontaktlar", bg=bg, padx=10, pady=8)
        list_box.pack(fill=tk.BOTH, expand=True, pady=6)

        self.contacts_listbox = tk.Listbox(list_box, height=12, width=68)
        self.contacts_listbox.pack(fill=tk.BOTH, expand=True)
        self.contacts_listbox.bind("<<ListboxSelect>>", self._on_contact_select)
        self._reload_contacts_listbox()

    def _reload_contacts_listbox(self) -> None:
        if self.contacts_listbox is None or not self.contacts_listbox.winfo_exists():
            return
        self.contacts_listbox.delete(0, tk.END)
        self._contact_keys = []
        try:
            contacts = ContactsStore(self.settings.paths.contacts_path).load()
        except Exception as exc:
            messagebox.showerror("Xato", f"Kontaktlarni o'qishda xato: {exc}")
            return
        for name, info in contacts.items():
            self._contact_keys.append(name)
            self.contacts_listbox.insert(tk.END, f"{name}: {info['email']}")

    def _on_contact_select(self, _event: Any = None) -> None:
        if self.contacts_listbox is None or not self.contacts_listbox.curselection():
            return
        idx = int(self.contacts_listbox.curselection()[0])
        if idx < 0 or idx >= len(self._contact_keys):
            return
        key = self._contact_keys[idx]
        try:
            contacts = ContactsStore(self.settings.paths.contacts_path).load()
        except Exception:
            return
        info = contacts.get(key)
        if info is None:
            return
        if self.contact_name_entry is not None:
            self.contact_name_entry.delete(0, tk.END)
            self.contact_name_entry.insert(0, key)
        if self.contact_email_entry is not None:
            self.contact_email_entry.delete(0, tk.END)
            self.contact_email_entry.insert(0, info["email"])

    def _save_contact(self) -> None:
        if self.contact_name_entry is None or self.contact_email_entry is None:
            return
        name = self.contact_name_entry.get().strip()
        email = self.contact_email_entry.get().strip()
        if not name or not email:
            messagebox.showwarning("Ogohlantirish", "Ism va Email maydonlarini to'ldiring!")
            return
        try:
            ContactsStore(self.settings.paths.contacts_path).add_or_update(name, email)
        except ValueError as exc:
            messagebox.showerror("Xato", f"Noto'g'ri kontakt ma'lumoti: {exc}")
            return
        self._reload_contacts_listbox()
        self.contact_name_entry.delete(0, tk.END)
        self.contact_email_entry.delete(0, tk.END)
        messagebox.showinfo("Muvaffaqiyat", f"{name} kontakt sifatida saqlandi!")

    def _delete_contact(self) -> None:
        if self.contacts_listbox is None or not self.contacts_listbox.curselection():
            messagebox.showwarning("Ogohlantirish", "O'chirish uchun kontaktni tanlang!")
            return
        idx = int(self.contacts_listbox.curselection()[0])
        if idx < 0 or idx >= len(self._contact_keys):
            return
        key = self._contact_keys[idx]
        try:
            ContactsStore(self.settings.paths.contacts_path).delete(key)
        except Exception as exc:
            messagebox.showerror("Xato", f"Kontaktni o'chirishda xato: {exc}")
            return
        if self.contact_name_entry is not None:
            self.contact_name_entry.delete(0, tk.END)
        if self.contact_email_entry is not None:
            self.contact_email_entry.delete(0, tk.END)
        self._reload_contacts_listbox()
        messagebox.showinfo("Muvaffaqiyat", f"{key} kontakt o'chirildi!")

    # ------------------------------------------------------------------
    # Screen 7: Email Delivery (`Email Jo'natish`)
    # ------------------------------------------------------------------

    def show_email_section(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="Email Jo'natish Bo'limi",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        form = tk.Frame(frame, bg=bg)
        form.pack(fill=tk.X)
        form.grid_columnconfigure(1, weight=1)

        if self.last_report_artifacts is not None and not self.email_file_var.get().strip():
            self.email_file_var.set(str(self.last_report_artifacts.excel_path))

        tk.Label(form, text="Hisobot fayli:", bg=bg).grid(row=0, column=0, sticky="w", padx=(0, 8), pady=4)
        tk.Entry(form, textvariable=self.email_file_var, width=44).grid(row=0, column=1, sticky="ew", pady=4)
        tk.Button(form, text="Tanlash", command=self._browse_email_attachment).grid(row=0, column=2, padx=6, pady=4)

        try:
            contacts = ContactsStore(self.settings.paths.contacts_path).load()
        except Exception:
            contacts = {}
        contact_labels = [f"{name} ({info['email']})" for name, info in contacts.items()]
        if not contact_labels:
            contact_labels = ["Kontakt mavjud emas"]
        self.email_contact_var.set(contact_labels[0])

        tk.Label(form, text="Qabul qiluvchi:", bg=bg).grid(row=1, column=0, sticky="w", padx=(0, 8), pady=4)
        ttk.Combobox(
            form,
            textvariable=self.email_contact_var,
            values=contact_labels,
            width=42,
        ).grid(row=1, column=1, sticky="ew", pady=4)

        btn_row = tk.Frame(frame, bg=bg, pady=10)
        btn_row.pack(fill=tk.X)
        self.email_send_btn = tk.Button(
            btn_row,
            text="Hisobotni Yuborish",
            command=lambda: self._start_email_send(target_screen=None),
            bg="#b45309",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        )
        self.email_send_btn.pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="Orqaga", command=self.show_attendance_setup, padx=10, pady=6).pack(
            side=tk.LEFT
        )

    def _browse_email_attachment(self) -> None:
        path = filedialog.askopenfilename(
            title="Hisobot faylini tanlang",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")],
        )
        if path:
            self.email_file_var.set(path)

    def _resolve_recipient_email(self, raw_choice: str) -> str:
        text = raw_choice.strip()
        if not text or text == "Kontakt mavjud emas":
            raise ValueError("Kontaktni tanlang!")
        try:
            contacts = ContactsStore(self.settings.paths.contacts_path).load()
        except Exception:
            contacts = {}
        for name, info in contacts.items():
            if text == name or text == f"{name} ({info['email']})":
                return validate_recipient_email(info["email"])
        if text.endswith(")") and "(" in text:
            maybe_email = text[text.rfind("(") + 1 : -1].strip()
            return validate_recipient_email(maybe_email)
        return validate_recipient_email(text)

    def _start_email_send(self, *, target_screen: str | None) -> None:
        attachment = self.email_file_var.get().strip()
        if not attachment or not Path(attachment).is_file():
            messagebox.showerror("Xato", "Hisobot faylini tanlang!")
            return

        smtp_errors = validate_smtp_settings(self.smtp_settings)
        if smtp_errors:
            messagebox.showerror(
                "Xato",
                "SMTP sozlamalari kiritilmagan yoki noto'g'ri:\n" + "\n".join(smtp_errors),
            )
            return

        try:
            recipient = self._resolve_recipient_email(self.email_contact_var.get())
        except ValueError as exc:
            messagebox.showerror("Xato", str(exc))
            return

        if self.current_frame is not None and self.current_frame.winfo_exists():
            if self.email_progress_label is not None and self.email_progress_label.winfo_exists():
                self.email_progress_label.destroy()
            self.email_progress_label = tk.Label(
                self.current_frame,
                text="Email yuborilmoqda...",
                bg=self.settings.reporting_ui.theme_bg,
                fg="#1d4ed8",
            )
            self.email_progress_label.pack(anchor="w", pady=4)
        if self.email_send_btn is not None and self.email_send_btn.winfo_exists():
            self.email_send_btn.configure(state=tk.DISABLED)

        send_attendance_email_async(
            self.smtp_settings,
            recipient,
            attachment_path=attachment,
            ssl_context=self.ssl_context,
            on_complete=lambda res: self.ui_queue.put(("email_result", (res, target_screen))),
        )

    # ------------------------------------------------------------------
    # Screen 8: In-App SMTP Settings (`SMTP Sozlamalari`, R3)
    # ------------------------------------------------------------------

    def show_smtp_settings_section(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="SMTP Sozlamalari",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        _, inner = self._create_scrollable_container(frame)
        inner.grid_columnconfigure(1, weight=1)

        cfg = self.smtp_settings
        self._smtp_vars = {
            "email": tk.StringVar(master=self.root, value=cfg.email),
            "smtp_server": tk.StringVar(master=self.root, value=cfg.smtp_server),
            "smtp_port": tk.StringVar(master=self.root, value=str(cfg.smtp_port)),
            "password": tk.StringVar(master=self.root, value=cfg.password),
            "security_mode": tk.StringVar(master=self.root, value=cfg.security_mode),
            "timeout_seconds": tk.StringVar(master=self.root, value=str(cfg.timeout_seconds)),
            "sender_name": tk.StringVar(master=self.root, value=cfg.sender_name),
            "subject_template": tk.StringVar(master=self.root, value=cfg.subject_template),
            "body_template": tk.StringVar(master=self.root, value=cfg.body_template),
            "auto_send_after_attendance": tk.BooleanVar(
                master=self.root, value=bool(cfg.auto_send_after_attendance)
            ),
        }
        self._smtp_password_visible = False

        row = 0
        tk.Label(inner, text="Yuboruvchi Email:", bg=bg).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        tk.Entry(inner, textvariable=self._smtp_vars["email"], width=42).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        tk.Label(inner, text="SMTP Server (Host):", bg=bg).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        tk.Entry(inner, textvariable=self._smtp_vars["smtp_server"], width=42).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        tk.Label(inner, text="SMTP Port:", bg=bg).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        tk.Entry(inner, textvariable=self._smtp_vars["smtp_port"], width=42).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        tk.Label(inner, text="Parol:", bg=bg).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        self._smtp_password_entry = tk.Entry(
            inner, textvariable=self._smtp_vars["password"], width=42, show="*"
        )
        self._smtp_password_entry.grid(row=row, column=1, sticky="ew", pady=4)
        self._smtp_toggle_btn = tk.Button(
            inner,
            text="Ko'rsatish",
            command=self._toggle_smtp_password_mask,
            width=12,
        )
        self._smtp_toggle_btn.grid(row=row, column=2, padx=6, pady=4)
        row += 1

        tk.Label(inner, text="Xavfsizlik rejimi (TLS/SSL):", bg=bg).grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4
        )
        ttk.Combobox(
            inner,
            textvariable=self._smtp_vars["security_mode"],
            values=("starttls", "ssl", "none"),
            state="readonly",
            width=39,
        ).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        tk.Label(inner, text="Kutish vaqti / Timeout (soniya):", bg=bg).grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4
        )
        tk.Entry(inner, textvariable=self._smtp_vars["timeout_seconds"], width=42).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        tk.Label(inner, text="Yuboruvchi nomi:", bg=bg).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        tk.Entry(inner, textvariable=self._smtp_vars["sender_name"], width=42).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        tk.Label(inner, text="Mavzu shabloni:", bg=bg).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        tk.Entry(inner, textvariable=self._smtp_vars["subject_template"], width=42).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        tk.Label(inner, text="Xabar matni shabloni:", bg=bg).grid(
            row=row, column=0, sticky="w", padx=(0, 8), pady=4
        )
        tk.Entry(inner, textvariable=self._smtp_vars["body_template"], width=42).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        ttk.Checkbutton(
            inner,
            text="Davomatdan so'ng avtomatik email yuborish",
            variable=self._smtp_vars["auto_send_after_attendance"],
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=6)
        row += 1

        self._smtp_test_status_var.set("")
        tk.Label(inner, textvariable=self._smtp_test_status_var, bg=bg, fg="#1d4ed8").grid(
            row=row, column=0, columnspan=3, sticky="w", pady=4
        )

        btn_row = tk.Frame(frame, bg=bg, pady=10)
        btn_row.pack(fill=tk.X)
        tk.Button(
            btn_row,
            text="Sozlamalarni Saqlash",
            command=self._save_smtp_form,
            bg="#16a34a",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self._smtp_test_btn = tk.Button(
            btn_row,
            text="Ulanishni Tekshirish (Test Connection)",
            command=self._test_smtp_connection,
            bg="#0284c7",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        )
        self._smtp_test_btn.pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="Qayta yuklash",
            command=self._reload_smtp_form,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="Orqaga", command=self.show_attendance_setup, padx=12, pady=6).pack(
            side=tk.LEFT
        )

    def _toggle_smtp_password_mask(self) -> None:
        if self._smtp_password_entry is None or not self._smtp_password_entry.winfo_exists():
            return
        self._smtp_password_visible = not self._smtp_password_visible
        self._smtp_password_entry.configure(show="" if self._smtp_password_visible else "*")
        if self._smtp_toggle_btn is not None and self._smtp_toggle_btn.winfo_exists():
            self._smtp_toggle_btn.configure(
                text="Yashirish" if self._smtp_password_visible else "Ko'rsatish"
            )

    def _parse_smtp_form(self) -> SmtpSettings:
        port = _parse_int_field(str(self._smtp_vars["smtp_port"].get()), "SMTP port")
        timeout = _parse_float_field(str(self._smtp_vars["timeout_seconds"].get()), "Timeout")
        sec_mode = str(self._smtp_vars["security_mode"].get()).strip()
        cfg = SmtpSettings(
            email=str(self._smtp_vars["email"].get()).strip(),
            smtp_server=str(self._smtp_vars["smtp_server"].get()).strip(),
            smtp_port=port,
            password=str(self._smtp_vars["password"].get()),
            security_mode=sec_mode,  # type: ignore[arg-type]
            timeout_seconds=timeout,
            sender_name=str(self._smtp_vars["sender_name"].get()).strip(),
            subject_template=str(self._smtp_vars["subject_template"].get()),
            body_template=str(self._smtp_vars["body_template"].get()),
            auto_send_after_attendance=bool(self._smtp_vars["auto_send_after_attendance"].get()),
        )
        errors = validate_smtp_settings(cfg)
        if errors:
            raise ValueError("\n".join(errors))
        return cfg

    def _save_smtp_form(self) -> None:
        try:
            cfg = self._parse_smtp_form()
            save_smtp_settings(self.smtp_settings_path, cfg, validate=True)
            self.smtp_settings = cfg
            messagebox.showinfo("Muvaffaqiyat", "SMTP sozlamalari saqlandi!")
        except Exception as exc:
            messagebox.showerror("Validatsiya Xatosi", str(exc))

    def _reload_smtp_form(self) -> None:
        cfg = load_smtp_settings(self.smtp_settings_path)
        self.smtp_settings = cfg
        self._smtp_vars["email"].set(cfg.email)
        self._smtp_vars["smtp_server"].set(cfg.smtp_server)
        self._smtp_vars["smtp_port"].set(str(cfg.smtp_port))
        self._smtp_vars["password"].set(cfg.password)
        self._smtp_vars["security_mode"].set(cfg.security_mode)
        self._smtp_vars["timeout_seconds"].set(str(cfg.timeout_seconds))
        self._smtp_vars["sender_name"].set(cfg.sender_name)
        self._smtp_vars["subject_template"].set(cfg.subject_template)
        self._smtp_vars["body_template"].set(cfg.body_template)
        self._smtp_vars["auto_send_after_attendance"].set(bool(cfg.auto_send_after_attendance))

    def _test_smtp_connection(self) -> None:
        try:
            cfg = self._parse_smtp_form()
        except Exception as exc:
            messagebox.showerror("Validatsiya Xatosi", str(exc))
            return

        if self._smtp_test_btn is not None and self._smtp_test_btn.winfo_exists():
            self._smtp_test_btn.configure(state=tk.DISABLED)
        self._smtp_test_status_var.set("SMTP serverga ulanish tekshirilmoqda...")

        ssl_ctx = self.ssl_context

        def _worker() -> None:
            host = cfg.smtp_server.strip()
            port = int(cfg.smtp_port)
            timeout = float(cfg.timeout_seconds)
            sender = cfg.email.strip()
            try:
                if cfg.security_mode == "ssl":
                    ctx = ssl_ctx if ssl_ctx is not None else ssl.create_default_context()
                    with smtplib.SMTP_SSL(host, port, timeout=timeout, context=ctx) as server:
                        server.ehlo()
                        server.login(sender, cfg.password)
                elif cfg.security_mode == "starttls":
                    ctx = ssl_ctx if ssl_ctx is not None else ssl.create_default_context()
                    with smtplib.SMTP(host, port, timeout=timeout) as server:
                        server.ehlo()
                        server.starttls(context=ctx)
                        server.ehlo()
                        server.login(sender, cfg.password)
                else:
                    with smtplib.SMTP(host, port, timeout=timeout) as server:
                        server.ehlo()
                        if cfg.password:
                            server.login(sender, cfg.password)
                self.ui_queue.put(("smtp_test_result", (True, "SMTP ulanishi muvaffaqiyatli!")))
            except Exception as exc:
                self.ui_queue.put(("smtp_test_result", (False, f"Ulanish xatosi: {exc}")))

        threading.Thread(target=_worker, name="smtp-test-worker", daemon=True).start()

    # ------------------------------------------------------------------
    # Screen 9: In-App Stock Parameters (`Tizim Sozlamalari`, R4)
    # ------------------------------------------------------------------

    def show_system_settings_section(self) -> None:
        frame = self._clear_content()
        bg = self.settings.reporting_ui.theme_bg
        font_family = self.settings.reporting_ui.font_family

        tk.Label(
            frame,
            text="Tizim Sozlamalari (Stock Parameters)",
            font=(font_family, 14, "bold"),
            bg=bg,
        ).pack(anchor="w", pady=(0, 8))

        notebook = ttk.Notebook(frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        self._settings_vars = {
            "recognition": {},
            "camera": {},
            "schedule": {},
            "paths": {},
            "reporting_ui": {},
        }

        def _add_tab(tab_title: str, section_key: str, specs: list[tuple[str, str, str, tuple[str, ...] | None]]) -> None:
            tab_outer = tk.Frame(notebook, bg=bg)
            notebook.add(tab_outer, text=tab_title)
            _, inner = self._create_scrollable_container(tab_outer)
            inner.grid_columnconfigure(1, weight=1)
            sec_obj = getattr(self.settings, section_key)

            for r_idx, (field_name, label_text, kind, choices) in enumerate(specs):
                val = getattr(sec_obj, field_name)
                if kind == "bool":
                    bvar = tk.BooleanVar(master=self.root, value=bool(val))
                    self._settings_vars[section_key][field_name] = bvar
                    ttk.Checkbutton(inner, text=label_text, variable=bvar).grid(
                        row=r_idx, column=0, columnspan=2, sticky="w", pady=4, padx=4
                    )
                else:
                    if kind == "bgr":
                        str_val = ", ".join(str(c) for c in val)
                    elif kind == "int_list":
                        str_val = ", ".join(str(v) for v in val)
                    else:
                        str_val = str(val)
                    svar = tk.StringVar(master=self.root, value=str_val)
                    self._settings_vars[section_key][field_name] = svar
                    tk.Label(inner, text=label_text, bg=bg).grid(
                        row=r_idx, column=0, sticky="w", padx=(4, 10), pady=4
                    )
                    if kind == "choice" and choices is not None:
                        ttk.Combobox(
                            inner,
                            textvariable=svar,
                            values=choices,
                            state="readonly",
                            width=34,
                        ).grid(row=r_idx, column=1, sticky="ew", pady=4, padx=4)
                    else:
                        tk.Entry(inner, textvariable=svar, width=36).grid(
                            row=r_idx, column=1, sticky="ew", pady=4, padx=4
                        )

        _add_tab(
            "Tanib olish (Recognition)",
            "recognition",
            [
                ("backend_mode", "Backend rejimi (backend_mode):", "choice", ("cpu", "cuda")),
                ("models_dir", "Modellar papkasi (models_dir):", "str", None),
                ("yunet_model_file", "YuNet model fayli (yunet_model_file):", "str", None),
                ("sface_model_file", "SFace model fayli (sface_model_file):", "str", None),
                ("detector_score_threshold", "Aniqlash chegarasi (detector_score_threshold):", "float", None),
                ("detector_nms_threshold", "NMS chegarasi (detector_nms_threshold):", "float", None),
                ("detector_top_k", "Top-K yuzlar (detector_top_k):", "int", None),
                ("recognition_metric", "Tanib olish metrikasi (recognition_metric):", "choice", ("cosine", "l2")),
                ("cosine_threshold", "Kosinus chegarasi (cosine_threshold):", "float", None),
                ("l2_threshold", "L2 masofa chegarasi (l2_threshold):", "float", None),
                ("probability_threshold", "Minimal ehtimollik (probability_threshold):", "float", None),
                ("min_enrollment_images", "Minimal rasm soni (min_enrollment_images):", "int", None),
                ("face_input_width", "Kirish kengligi (face_input_width):", "int", None),
                ("face_input_height", "Kirish balandligi (face_input_height):", "int", None),
            ],
        )

        _add_tab(
            "Kamera (Camera)",
            "camera",
            [
                ("default_camera_source", "Standart kamera manbai (default_camera_source):", "str", None),
                ("max_camera_probe_index", "Maksimal kamera indeksi (max_camera_probe_index):", "int", None),
                ("camera_backend", "Kamera drayveri (camera_backend):", "choice", ("auto", "dshow", "msmf")),
                ("frame_width", "Kadr kengligi (frame_width):", "int", None),
                ("frame_height", "Kadr balandligi (frame_height):", "int", None),
                ("process_every_n_frames", "Har N kadrda tanish (process_every_n_frames):", "int", None),
                ("frame_poll_ms", "Kadr yangilanish vaqti ms (frame_poll_ms):", "int", None),
                ("show_video_window", "Video oynasini ko'rsatish (show_video_window)", "bool", None),
                ("attendance_window_title", "Davomat oynasi sarlavhasi (attendance_window_title):", "str", None),
                ("surveillance_window_title", "Kuzatuv oynasi sarlavhasi (surveillance_window_title):", "str", None),
                ("show_overlay", "Yuz ramkasini ko'rsatish (show_overlay)", "bool", None),
                ("overlay_font_scale", "Shrift o'lchami (overlay_font_scale):", "float", None),
                ("overlay_thickness", "Chiziq qalinligi (overlay_thickness):", "int", None),
                ("color_ontime_bgr", "Kelgan rangi BGR (color_ontime_bgr):", "bgr", None),
                ("color_late_bgr", "Kech qolgan rangi BGR (color_late_bgr):", "bgr", None),
                ("color_unknown_bgr", "Nomalum rangi BGR (color_unknown_bgr):", "bgr", None),
            ],
        )

        _add_tab(
            "Jadval (Schedule)",
            "schedule",
            [
                ("schedule_file", "Jadval fayli (schedule_file):", "str", None),
                ("timer_presets", "Taymer variantlari (timer_presets):", "int_list", None),
                ("schedule_poll_interval_sec", "Jadval tekshirish intervali (schedule_poll_interval_sec):", "float", None),
                ("countdown_refresh_ms", "Taymer yangilanishi ms (countdown_refresh_ms):", "int", None),
                ("mark_absent_on_finish", "Yakunlanganda kelmagan deb belgilash (mark_absent_on_finish)", "bool", None),
            ],
        )

        _add_tab(
            "Fayl Yo'llari (Paths)",
            "paths",
            [
                ("database_path", "Yuz bazasi fayli (database_path):", "str", None),
                ("contacts_path", "Kontaktlar fayli (contacts_path):", "str", None),
                ("reports_dir", "Hisobotlar papkasi (reports_dir):", "str", None),
                ("charts_dir", "Grafiklar papkasi (charts_dir):", "str", None),
                ("excel_prefix", "Excel prefiks (excel_prefix):", "str", None),
                ("chart_prefix", "Grafik prefiks (chart_prefix):", "str", None),
                ("cleanup_temp_charts", "Vaqtinchalik grafiklarni tozalash (cleanup_temp_charts)", "bool", None),
            ],
        )

        _add_tab(
            "Hisobot va UI (Reporting/UI)",
            "reporting_ui",
            [
                ("window_geometry", "Oyna o'lchami (window_geometry):", "str", None),
                ("theme_bg", "Fon rangi (theme_bg):", "str", None),
                ("font_family", "Shrift oilasi (font_family):", "str", None),
                ("enable_binomial_analysis", "Binomial tahlilni yoqish (enable_binomial_analysis)", "bool", None),
                ("binomial_fallback_p", "Binomial ehtimollik fallback_p (binomial_fallback_p):", "float", None),
                ("chart_figsize_w", "Grafik kengligi (chart_figsize_w):", "float", None),
                ("chart_figsize_h", "Grafik balandligi (chart_figsize_h):", "float", None),
                ("enable_similarity_analysis", "O'xshashlik tahlilini yoqish (enable_similarity_analysis)", "bool", None),
            ],
        )

        btn_row = tk.Frame(frame, bg=bg, pady=10)
        btn_row.pack(fill=tk.X)
        tk.Button(
            btn_row,
            text="Saqlash",
            command=self._save_system_settings_form,
            bg="#16a34a",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="Standart holatga tiklash",
            command=self._reset_system_settings_form,
            bg="#d97706",
            fg="white",
            font=(font_family, 10, "bold"),
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(
            btn_row,
            text="Qayta yuklash",
            command=self._reload_system_settings_form,
            padx=12,
            pady=6,
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="Orqaga", command=self.show_attendance_setup, padx=12, pady=6).pack(
            side=tk.LEFT
        )

    def _parse_system_settings_form(self) -> AppSettings:
        r_vars = self._settings_vars["recognition"]
        c_vars = self._settings_vars["camera"]
        s_vars = self._settings_vars["schedule"]
        p_vars = self._settings_vars["paths"]
        u_vars = self._settings_vars["reporting_ui"]

        rec = RecognitionSettings(
            backend_mode=str(r_vars["backend_mode"].get()).strip(),  # type: ignore[arg-type]
            models_dir=str(r_vars["models_dir"].get()).strip(),
            yunet_model_file=str(r_vars["yunet_model_file"].get()).strip(),
            sface_model_file=str(r_vars["sface_model_file"].get()).strip(),
            detector_score_threshold=_parse_float_field(
                str(r_vars["detector_score_threshold"].get()), "detector_score_threshold"
            ),
            detector_nms_threshold=_parse_float_field(
                str(r_vars["detector_nms_threshold"].get()), "detector_nms_threshold"
            ),
            detector_top_k=_parse_int_field(str(r_vars["detector_top_k"].get()), "detector_top_k"),
            recognition_metric=str(r_vars["recognition_metric"].get()).strip(),  # type: ignore[arg-type]
            cosine_threshold=_parse_float_field(str(r_vars["cosine_threshold"].get()), "cosine_threshold"),
            l2_threshold=_parse_float_field(str(r_vars["l2_threshold"].get()), "l2_threshold"),
            probability_threshold=_parse_float_field(
                str(r_vars["probability_threshold"].get()), "probability_threshold"
            ),
            min_enrollment_images=_parse_int_field(
                str(r_vars["min_enrollment_images"].get()), "min_enrollment_images"
            ),
            face_input_width=_parse_int_field(str(r_vars["face_input_width"].get()), "face_input_width"),
            face_input_height=_parse_int_field(str(r_vars["face_input_height"].get()), "face_input_height"),
        )

        cam = CameraSettings(
            default_camera_source=str(c_vars["default_camera_source"].get()).strip(),
            max_camera_probe_index=_parse_int_field(
                str(c_vars["max_camera_probe_index"].get()), "max_camera_probe_index"
            ),
            camera_backend=str(c_vars["camera_backend"].get()).strip(),  # type: ignore[arg-type]
            frame_width=_parse_int_field(str(c_vars["frame_width"].get()), "frame_width"),
            frame_height=_parse_int_field(str(c_vars["frame_height"].get()), "frame_height"),
            process_every_n_frames=_parse_int_field(
                str(c_vars["process_every_n_frames"].get()), "process_every_n_frames"
            ),
            frame_poll_ms=_parse_int_field(str(c_vars["frame_poll_ms"].get()), "frame_poll_ms"),
            show_video_window=bool(c_vars["show_video_window"].get()),
            attendance_window_title=str(c_vars["attendance_window_title"].get()).strip(),
            surveillance_window_title=str(c_vars["surveillance_window_title"].get()).strip(),
            show_overlay=bool(c_vars["show_overlay"].get()),
            overlay_font_scale=_parse_float_field(str(c_vars["overlay_font_scale"].get()), "overlay_font_scale"),
            overlay_thickness=_parse_int_field(str(c_vars["overlay_thickness"].get()), "overlay_thickness"),
            color_ontime_bgr=_parse_bgr_text(str(c_vars["color_ontime_bgr"].get()), "color_ontime_bgr"),
            color_late_bgr=_parse_bgr_text(str(c_vars["color_late_bgr"].get()), "color_late_bgr"),
            color_unknown_bgr=_parse_bgr_text(str(c_vars["color_unknown_bgr"].get()), "color_unknown_bgr"),
        )

        sched = ScheduleSettings(
            schedule_file=str(s_vars["schedule_file"].get()).strip(),
            timer_presets=_parse_timer_presets(str(s_vars["timer_presets"].get())),
            schedule_poll_interval_sec=_parse_float_field(
                str(s_vars["schedule_poll_interval_sec"].get()), "schedule_poll_interval_sec"
            ),
            countdown_refresh_ms=_parse_int_field(
                str(s_vars["countdown_refresh_ms"].get()), "countdown_refresh_ms"
            ),
            mark_absent_on_finish=bool(s_vars["mark_absent_on_finish"].get()),
        )

        paths = PathsSettings(
            database_path=str(p_vars["database_path"].get()).strip(),
            contacts_path=str(p_vars["contacts_path"].get()).strip(),
            reports_dir=str(p_vars["reports_dir"].get()).strip(),
            charts_dir=str(p_vars["charts_dir"].get()).strip(),
            excel_prefix=str(p_vars["excel_prefix"].get()).strip(),
            chart_prefix=str(p_vars["chart_prefix"].get()).strip(),
            cleanup_temp_charts=bool(p_vars["cleanup_temp_charts"].get()),
        )

        rep_ui = ReportingUiSettings(
            window_geometry=str(u_vars["window_geometry"].get()).strip(),
            theme_bg=str(u_vars["theme_bg"].get()).strip(),
            font_family=str(u_vars["font_family"].get()).strip(),
            enable_binomial_analysis=bool(u_vars["enable_binomial_analysis"].get()),
            binomial_fallback_p=_parse_float_field(
                str(u_vars["binomial_fallback_p"].get()), "binomial_fallback_p"
            ),
            chart_figsize_w=_parse_float_field(str(u_vars["chart_figsize_w"].get()), "chart_figsize_w"),
            chart_figsize_h=_parse_float_field(str(u_vars["chart_figsize_h"].get()), "chart_figsize_h"),
            enable_similarity_analysis=bool(u_vars["enable_similarity_analysis"].get()),
        )

        cfg = AppSettings(
            recognition=rec,
            camera=cam,
            schedule=sched,
            paths=paths,
            reporting_ui=rep_ui,
        )
        errors = validate_app_settings(cfg)
        if errors:
            raise ValueError("\n".join(errors))
        return cfg

    def _populate_system_settings_form(self, cfg: AppSettings) -> None:
        for section_key, sec_vars in self._settings_vars.items():
            sec_obj = getattr(cfg, section_key)
            for field_name, var in sec_vars.items():
                val = getattr(sec_obj, field_name)
                if isinstance(var, tk.BooleanVar):
                    var.set(bool(val))
                elif field_name.startswith("color_") and field_name.endswith("_bgr"):
                    var.set(", ".join(str(c) for c in val))
                elif field_name == "timer_presets":
                    var.set(", ".join(str(v) for v in val))
                else:
                    var.set(str(val))

    def _retheme_widget_tree(
        self,
        root_widget: tk.Misc,
        *,
        old_bg: str,
        new_bg: str,
    ) -> None:
        old_bg_low = old_bg.strip().lower()
        stack: list[tk.Misc] = [root_widget]
        while stack:
            widget = stack.pop()
            try:
                stack.extend(widget.winfo_children())
            except tk.TclError:
                continue
            if isinstance(
                widget,
                (tk.Frame, tk.LabelFrame, tk.Label, tk.Radiobutton, tk.Canvas),
            ):
                try:
                    cur_bg = str(widget.cget("bg")).strip().lower()
                    if cur_bg == old_bg_low:
                        widget.configure(bg=new_bg)
                except tk.TclError:
                    pass

    def apply_app_settings(self, new_cfg: AppSettings) -> None:
        """Apply *new_cfg* immediately to runtime FaceEngine, paths, and UI appearance."""
        old_bg = self.settings.reporting_ui.theme_bg
        old_default_cam = self.settings.camera.default_camera_source
        self.settings = new_cfg
        self.app_settings = new_cfg
        self.backend_mode = new_cfg.recognition.backend_mode
        self.requested_backend = new_cfg.recognition.backend_mode

        self.db_select_var.set(new_cfg.paths.database_path)
        self.schedule_var.set(new_cfg.schedule.schedule_file)
        self._enroll_db_var.set(new_cfg.paths.database_path)
        self._sim_db_var.set(new_cfg.paths.database_path)

        presets = [str(p) for p in new_cfg.schedule.timer_presets] or ["5"]
        if self.late_deadline_var.get() not in presets:
            self.late_deadline_var.set(presets[0])
        if self.deadline_var.get() not in presets:
            self.deadline_var.set(presets[0])

        if new_cfg.camera.default_camera_source != old_default_cam:
            base_opts = self._cached_camera_options or ["Kamera 0 (Indeks: 0)", "IP Camera"]
            self._cached_camera_options = self._apply_camera_choice_from_settings(base_opts)

        self._init_face_engine()
        self._update_backend_banner()

        new_bg = new_cfg.reporting_ui.theme_bg
        new_font = new_cfg.reporting_ui.font_family
        try:
            if hasattr(self.root, "geometry"):
                self.root.geometry(new_cfg.reporting_ui.window_geometry)
            self.root.configure(bg=new_bg)
            if hasattr(self, "header_frame") and self.header_frame.winfo_exists():
                self.header_frame.configure(bg="#1e293b")
            if hasattr(self, "header_title_label") and self.header_title_label.winfo_exists():
                self.header_title_label.configure(
                    font=(new_font, 15, "bold"), bg="#1e293b"
                )
            if hasattr(self, "backend_banner_label") and self.backend_banner_label.winfo_exists():
                self.backend_banner_label.configure(
                    font=(new_font, 10, "bold"), bg="#334155"
                )
            if hasattr(self, "body_frame") and self.body_frame.winfo_exists():
                self.body_frame.configure(bg=new_bg)
            if hasattr(self, "nav_frame") and self.nav_frame.winfo_exists():
                self.nav_frame.configure(bg="#e2e8f0")
            for btn in self._nav_buttons:
                if btn.winfo_exists():
                    btn.configure(font=(new_font, 10, "bold"))
            if self._nav_footer_label is not None and self._nav_footer_label.winfo_exists():
                self._nav_footer_label.configure(font=(new_font, 8), bg="#e2e8f0")
            if hasattr(self, "content_frame") and self.content_frame.winfo_exists():
                self.content_frame.configure(bg=new_bg)
                self._retheme_widget_tree(
                    self.content_frame,
                    old_bg=old_bg,
                    new_bg=new_bg,
                )
        except tk.TclError:
            pass

        if self._countdown_after_id is not None:
            self._schedule_countdown_tick()

    def _save_system_settings_form(self) -> None:
        try:
            cfg = self._parse_system_settings_form()
            save_app_settings(self.settings_path, cfg, validate=True)
            self.apply_app_settings(cfg)
            messagebox.showinfo("Muvaffaqiyat", "Tizim sozlamalari saqlandi va qo'llandi!")
        except Exception as exc:
            messagebox.showerror("Validatsiya Xatosi", str(exc))

    def _reload_system_settings_form(self) -> None:
        cfg = load_app_settings(self.settings_path)
        self._populate_system_settings_form(cfg)
        self.apply_app_settings(cfg)

    def _reset_system_settings_form(self) -> None:
        confirmed = messagebox.askyesno(
            "Tasdiqlash",
            "Barcha tizim sozlamalarini standart holatga tiklaysizmi?",
        )
        if not confirmed:
            return
        defaults = reset_app_settings(self.settings_path)
        self._populate_system_settings_form(defaults)
        self.apply_app_settings(defaults)
        messagebox.showinfo("Muvaffaqiyat", "Tizim sozlamalari standart holatga tiklandi!")
