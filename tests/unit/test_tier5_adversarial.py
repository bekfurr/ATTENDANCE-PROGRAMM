"""Tier 5 white-box adversarial, concurrency, corruption, and contract-hardening tests."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

from dataclasses import replace
from datetime import datetime, timedelta
import gc
import json
from pathlib import Path
import queue
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")

import numpy as np
import openpyxl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import face  # noqa: E402
import face_CUDA  # noqa: E402
from attendance_app.attendance import (  # noqa: E402
    AttendanceSession,
    CameraSessionController,
    ScheduleEvaluator,
    parse_camera_source,
)
from attendance_app.config import (  # noqa: E402
    AppSettings,
    SmtpSettings,
    load_app_settings,
    save_app_settings,
    validate_app_settings,
    validate_smtp_settings,
)
from attendance_app.mailer import send_attendance_email  # noqa: E402
from attendance_app.recognition import FaceEngine  # noqa: E402
from attendance_app.reporting import export_attendance_report  # noqa: E402
from attendance_app.storage import (  # noqa: E402
    SFACE_MODEL_TYPE,
    FaceDatabaseStore,
    ScheduleStore,
)
from attendance_app.ui import ensure_tcl_tk_env  # noqa: E402
from tests.unit.test_m1_config_storage_recognition import (  # noqa: E402
    _load_face_fixture_images,
    _write_png_unicode,
)
from tests.unit.test_m2_attendance_reporting_mailer import _LocalSmtpServer  # noqa: E402


class _UiHarness:
    """Minimal headless Tk driver for Tier 5 white-box UI tests."""

    def __init__(self) -> None:
        ensure_tcl_tk_env()
        gc.collect()
        self.root = tk.Tk()
        self.root.withdraw()
        self.callback_errors: list[BaseException] = []
        self.root.report_callback_exception = lambda _t, exc, _tb: self.callback_errors.append(exc)
        self.dialogs: list[tuple[str, str, str]] = []
        self.askyesno_result = True
        self._orig_mb = {
            name: getattr(messagebox, name)
            for name in ("showinfo", "showwarning", "showerror", "askyesno")
        }
        self._orig_fd = {
            name: getattr(filedialog, name)
            for name in ("askopenfilenames", "askopenfilename", "asksaveasfilename")
        }
        messagebox.showinfo = lambda t="", m="", **kw: self.dialogs.append(("showinfo", str(t), str(m))) or "ok"
        messagebox.showwarning = lambda t="", m="", **kw: self.dialogs.append(("showwarning", str(t), str(m))) or "ok"
        messagebox.showerror = lambda t="", m="", **kw: self.dialogs.append(("showerror", str(t), str(m))) or "ok"
        messagebox.askyesno = lambda t="", m="", **kw: self.dialogs.append(("askyesno", str(t), str(m))) or self.askyesno_result
        filedialog.askopenfilenames = lambda **kw: ()
        filedialog.askopenfilename = lambda **kw: ""
        filedialog.asksaveasfilename = lambda **kw: ""

    def pump(self, ms: int = 30) -> None:
        end = time.monotonic() + ms / 1000.0
        while True:
            self.root.update_idletasks()
            self.root.update()
            if time.monotonic() >= end:
                break
            time.sleep(0.005)

    def pump_until(self, pred: Any, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.pump(20)
            if pred():
                return True
        self.pump(20)
        return bool(pred())

    def close(self) -> None:
        try:
            if self.root.winfo_exists():
                for aid in self.root.tk.call("after", "info"):
                    try:
                        self.root.after_cancel(aid)
                    except tk.TclError:
                        pass
                self.root.destroy()
        except tk.TclError:
            pass
        finally:
            for k, fn in self._orig_mb.items():
                setattr(messagebox, k, fn)
            for k, fn in self._orig_fd.items():
                setattr(filedialog, k, fn)
            gc.collect()


def _make_enrolled_db(tmp_path: Path) -> tuple[Path, list[np.ndarray]]:
    faces = _load_face_fixture_images()
    eng = FaceEngine(
        replace(AppSettings().recognition, models_dir=str(REPO_ROOT / "models")),
        requested_backend="cpu",
    )
    embs, _ = eng.enroll_images(
        [str(_write_png_unicode(tmp_path / f"enroll_{i}.png", faces[i])) for i in range(4)]
    )
    db_path = tmp_path / "face_database.npy"
    FaceDatabaseStore.save(
        db_path,
        {
            "Ali": {
                "name": "Ali",
                "surname": "Valiyev",
                "encodings": embs,
                "model_type": SFACE_MODEL_TYPE,
            }
        },
    )
    return db_path, faces


def _base_app_cfg(tmp_path: Path, db_path: Path) -> Path:
    cfg_path = tmp_path / "app_settings.json"
    cfg = AppSettings()
    cfg.recognition.models_dir = str(REPO_ROOT / "models")
    cfg.camera.show_video_window = False
    cfg.camera.frame_poll_ms = 10
    cfg.schedule.schedule_file = str(tmp_path / "s.json")
    cfg.schedule.schedule_poll_interval_sec = 0.05
    cfg.paths.database_path = str(db_path)
    cfg.paths.contacts_path = str(tmp_path / "contacts.json")
    cfg.paths.reports_dir = str(tmp_path / "reports")
    cfg.paths.charts_dir = str(tmp_path / "charts")
    save_app_settings(cfg_path, cfg)
    return cfg_path


def test_tier5_stale_session_completed_event_does_not_clobber_new_session(tmp_path: Path) -> None:
    db_path, faces = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)

    class _CapOne:
        def __init__(self) -> None:
            self.i = 0
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def set(self, p: int, v: Any) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.i == 0:
                self.i += 1
                return True, faces[4].copy()
            return False, None

        def release(self) -> None:
            self.opened = False

    class _CapTwo:
        def __init__(self) -> None:
            self.opened = True
            self.released = False

        def isOpened(self) -> bool:
            return self.opened

        def set(self, p: int, v: Any) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep(0.02)
            return True, faces[4].copy()

        def release(self) -> None:
            self.released = True
            self.opened = False

    cap2 = _CapTwo()
    state = {"active": False, "n": 0}

    def _factory(_src: Any, _api: Any = None) -> Any:
        if not state["active"]:
            return _CapOne()
        state["n"] += 1
        return _CapOne() if state["n"] == 1 else cap2

    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
            video_capture_factory=_factory,
        )
        state["active"] = True
        app.mode_choice.set("manual")
        app.late_deadline_choice.set("timer")
        app.deadline_choice.set("timer")
        app.late_deadline_var.set("5")
        app.deadline_var.set("10")

        app.start_attendance()
        time.sleep(0.25)
        app.start_attendance()
        assert app._camera_controller is not None
        harness.pump(200)
        assert app._camera_controller is not None
        assert cap2.released is False
        app.quit_application()
        assert cap2.released is True
        assert not harness.callback_errors
    finally:
        harness.close()


def test_tier5_stop_attendance_preserves_records_and_exports_on_slow_capture(tmp_path: Path) -> None:
    db_path, faces = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)

    class _SlowReadCap:
        def __init__(self) -> None:
            self.opened = True
            self.n = 0

        def isOpened(self) -> bool:
            return self.opened

        def set(self, p: int, v: Any) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            self.n += 1
            if self.n > 1:
                time.sleep(0.15)
            return True, faces[4].copy()

        def release(self) -> None:
            self.opened = False

    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
            video_capture_factory=lambda *a, **kw: _SlowReadCap(),
        )
        app.mode_choice.set("manual")
        app.late_deadline_choice.set("timer")
        app.deadline_choice.set("timer")
        app.late_deadline_var.set("5")
        app.deadline_var.set("10")

        app.start_attendance()
        assert harness.pump_until(
            lambda: app.status_text is not None and "Ali" in app.status_text.get("1.0", tk.END),
            timeout=2.0,
        )
        app.stop_attendance()
        assert harness.pump_until(lambda: app.last_report_artifacts is not None, timeout=2.0)
        assert "Ali" in app.attendance
        assert app.attendance["Ali"]["status"] == "Kelgan"
        assert app.last_report_artifacts is not None and app.last_report_artifacts.excel_path.is_file()
        assert not harness.callback_errors
    finally:
        harness.close()


def test_tier5_schedule_mode_transitions_to_live_attendance_ui(tmp_path: Path) -> None:
    db_path, faces = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)
    now = datetime(2026, 12, 1, 9, 5, 0)
    sched = {
        d: {"start": "00:00", "late": "00:00", "end": "00:00"}
        for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    }
    sched["Tuesday"] = {"start": "09:00", "late": "09:15", "end": "10:00"}
    ScheduleStore(tmp_path / "s.json").save(sched)

    class _FiniteCap:
        def __init__(self) -> None:
            self.i = 0
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def set(self, p: int, v: Any) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep(0.02)
            self.i += 1
            if self.i > 3:
                return False, None
            return True, faces[4].copy()

        def release(self) -> None:
            self.opened = False

    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
            video_capture_factory=lambda *a, **kw: _FiniteCap(),
            now_provider=lambda: now,
        )
        app.mode_choice.set("schedule")
        app.toggle_mode_input()
        app.start_attendance()
        assert harness.pump_until(lambda: app._camera_controller is not None, timeout=2.0)
        assert app.time_label is not None and app.time_label.winfo_exists()
        assert app.status_text is not None and app.status_text.winfo_exists()
        assert harness.pump_until(lambda: app.last_report_artifacts is not None, timeout=3.0)
        assert "Ali" in app.attendance
        assert not harness.callback_errors
    finally:
        harness.close()


def test_tier5_ui_queue_poll_survives_malformed_item(tmp_path: Path) -> None:
    db_path, _ = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)
    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
        )
        harness.pump(40)
        app.ui_queue.put(("camera_event", "malformed_payload"))
        harness.pump(120)
        app.ui_queue.put(("session_status", "STILL_POLLING"))
        assert harness.pump_until(lambda: app.session_status_var.get() == "STILL_POLLING", timeout=1.0)
    finally:
        harness.close()


def test_tier5_corrupt_typed_app_settings_recovers_cleanly_without_crash(tmp_path: Path) -> None:
    db_path, _ = _make_enrolled_db(tmp_path)
    bad_cfg = tmp_path / "bad_app.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "schedule": {"timer_presets": 123},
                "reporting_ui": {"theme_bg": "not_a_color", "window_geometry": "bad"},
                "paths": {"database_path": str(db_path)},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_app_settings(bad_cfg)
    assert validate_app_settings(loaded) == []
    assert loaded.paths.database_path == str(db_path)

    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=bad_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
        )
        harness.pump(40)
        assert app.settings.schedule.timer_presets == AppSettings().schedule.timer_presets
        assert app.settings.paths.database_path == str(db_path)
        assert not harness.callback_errors
    finally:
        harness.close()


def test_tier5_mailer_rejects_crlf_sender_name_and_handles_text_attachment(tmp_path: Path) -> None:
    bad_cfg = SmtpSettings(
        email="bot@school.uz",
        smtp_server="127.0.0.1",
        smtp_port=2525,
        password="",
        security_mode="none",
        sender_name="Admin\nBcc: evil@evil.com",
    )
    assert validate_smtp_settings(bad_cfg)
    with pytest.raises(ValueError):
        send_attendance_email(bad_cfg, "admin@school.uz")

    notes = tmp_path / "notes.txt"
    notes.write_text("attendance summary", encoding="utf-8")
    srv = _LocalSmtpServer(mode="none")
    try:
        ok_cfg = SmtpSettings(
            email="bot@school.uz",
            smtp_server="127.0.0.1",
            smtp_port=srv.port,
            password="",
            security_mode="none",
            timeout_seconds=3.0,
            subject_template="Fallback Subject {recipient}",
        )
        send_attendance_email(
            ok_cfg,
            "admin@school.uz",
            attachment_path=notes,
            subject="   ",
        )
        assert len(srv.messages) == 1
        parsed = srv.messages[0]["parsed"]
        assert parsed["Subject"] == "Fallback Subject admin@school.uz"
        names = [p.get_filename() for p in parsed.walk() if p.get_filename()]
        assert "notes.txt" in names
    finally:
        srv.close()


def test_tier5_camera_source_validation_and_non_ascii_digits() -> None:
    cfg = AppSettings()
    cfg.camera.default_camera_source = "-1"
    assert validate_app_settings(cfg)
    with pytest.raises(ValueError):
        parse_camera_source("²")
    with pytest.raises(ValueError):
        parse_camera_source("٠")


def test_tier5_manual_deadlines_past_late_with_future_end(tmp_path: Path) -> None:
    db_path, _ = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)
    fixed_now = datetime(2026, 12, 1, 9, 5, 0)
    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
            now_provider=lambda: fixed_now,
        )
        app.late_hour_var.set("9")
        app.late_minute_var.set("0")
        app.hour_var.set("9")
        app.minute_var.set("30")
        late_dt, end_dt = app._resolve_manual_deadlines()
        assert late_dt < end_dt
        assert late_dt == datetime(2026, 12, 1, 9, 0, 0)
        assert end_dt == datetime(2026, 12, 1, 9, 30, 0)
    finally:
        harness.close()


def test_tier5_schedule_evaluator_dst_utc_elapsed_seconds() -> None:
    sched_all = {
        d: {"start": "09:00", "late": "09:15", "end": "10:00"}
        for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    }
    ny = ZoneInfo("America/New_York")
    dt_pre = datetime(2026, 11, 1, 0, 30, tzinfo=ny)
    dec = ScheduleEvaluator.evaluate(sched_all, dt_pre)
    assert dec.wait_seconds == pytest.approx(34200.0)


def test_tier5_countdown_refresh_ms_controls_timer_cadence(tmp_path: Path) -> None:
    db_path, faces = _make_enrolled_db(tmp_path)

    class _LoopingCap:
        def __init__(self) -> None:
            self.opened = True

        def isOpened(self) -> bool:
            return self.opened

        def set(self, p: int, v: Any) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep(0.02)
            return True, faces[4].copy()

        def release(self) -> None:
            self.opened = False

    def _measure_distinct_countdown_texts(refresh_ms: int, sub_name: str) -> list[str]:
        sub = tmp_path / sub_name
        sub.mkdir(parents=True, exist_ok=True)
        app_cfg = _base_app_cfg(sub, db_path)
        cfg = load_app_settings(app_cfg)
        cfg.schedule.countdown_refresh_ms = refresh_ms
        save_app_settings(app_cfg, cfg)

        base_dt = datetime(2026, 12, 1, 9, 0, 0)
        t0 = time.monotonic()

        def _advancing_now() -> datetime:
            # Advance 10 simulated seconds per 1 second of wall time so 80ms ~= 0.8s..1s change
            return base_dt + timedelta(seconds=int((time.monotonic() - t0) * 15))

        harness = _UiHarness()
        seen: list[str] = []
        try:
            app = face.create_app(
                root=harness.root,
                settings_path=app_cfg,
                smtp_settings_path=sub / "smtp.json",
                video_capture_factory=lambda *a, **kw: _LoopingCap(),
                now_provider=_advancing_now,
            )
            assert app.settings.schedule.countdown_refresh_ms == refresh_ms
            app.mode_choice.set("manual")
            app.late_deadline_choice.set("timer")
            app.deadline_choice.set("timer")
            app.late_deadline_var.set("5")
            app.deadline_var.set("10")
            app.start_attendance()

            assert harness.pump_until(
                lambda: app.time_label is not None
                and app.time_label.cget("text") != "Davomat tugashiga qolgan vaqt: 00:00:00",
                timeout=2.0,
            )
            window_end = time.monotonic() + 0.45
            while time.monotonic() < window_end:
                harness.pump(20)
                if app.time_label is not None and app.time_label.winfo_exists():
                    txt = str(app.time_label.cget("text"))
                    if not seen or seen[-1] != txt:
                        seen.append(txt)
            app.quit_application()
            assert not harness.callback_errors
        finally:
            harness.close()
        return seen

    fast_updates = _measure_distinct_countdown_texts(80, "fast")
    slow_updates = _measure_distinct_countdown_texts(2500, "slow")
    assert len(fast_updates) >= 3, f"Expected frequent countdown refreshes at 80ms, got {fast_updates}"
    assert len(slow_updates) == 1, f"Expected throttled countdown at 2500ms, got {slow_updates}"


def test_tier5_apply_app_settings_rethemes_frames_and_preserves_unprobed_camera_source(
    tmp_path: Path,
) -> None:
    db_path, _ = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)
    cfg = load_app_settings(app_cfg)
    cfg.camera.default_camera_source = "1"
    cfg.camera.max_camera_probe_index = 1
    save_app_settings(app_cfg, cfg)

    class _OnlyCam0:
        def __init__(self, src: Any) -> None:
            self.opened = src == 0

        def isOpened(self) -> bool:
            return self.opened

        def release(self) -> None:
            self.opened = False

    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
            video_capture_factory=lambda src, *_a: _OnlyCam0(src),
        )
        harness.pump(40)

        assert app.camera_choice.get() == "Kamera 1 (Indeks: 1)"
        assert app._resolve_selected_camera_source() == 1

        new_cfg = load_app_settings(app_cfg)
        new_cfg.reporting_ui.theme_bg = "#123456"
        new_cfg.reporting_ui.font_family = "Arial"
        app.apply_app_settings(new_cfg)
        harness.pump(20)

        assert str(harness.root.cget("bg")).lower() == "#123456"
        assert str(app.body_frame.cget("bg")).lower() == "#123456"
        assert str(app.content_frame.cget("bg")).lower() == "#123456"
        assert app.current_frame is not None
        assert str(app.current_frame.cget("bg")).lower() == "#123456"
        assert "Arial" in str(app.header_title_label.cget("font"))
        assert not harness.callback_errors
    finally:
        harness.close()


def test_tier5_defensive_branches_storage_recognition_reporting_ui(tmp_path: Path) -> None:
    faces = _load_face_fixture_images()
    eng = FaceEngine(
        replace(AppSettings().recognition, models_dir=str(REPO_ROOT / "models")),
        requested_backend="cpu",
    )
    emb_ort = eng.extract_embedding(faces[0])
    eng._ort_session = None
    emb_cv = eng.extract_embedding(faces[0])
    assert float(np.dot(emb_ort, emb_cv)) > 0.9999
    assert eng.detect_faces(np.zeros((2, 2, 3), dtype=np.uint8)) == []

    npz_path = tmp_path / "archive.npz"
    np.savez(npz_path, a=np.zeros(4))
    with pytest.raises(ValueError):
        FaceDatabaseStore.load(npz_path)

    # CameraSessionController.run_blocking() double-call emits completed only once
    class _EmptyCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    ev_q: queue.Queue[Any] = queue.Queue()
    now_dt = datetime(2026, 12, 1, 9, 0, 0)
    ctrl = CameraSessionController(
        camera_settings=AppSettings().camera,
        face_engine=eng,
        session=AttendanceSession({}, now_dt + timedelta(minutes=5), now_dt + timedelta(minutes=10)),
        database={},
        video_capture_factory=lambda *_a: _EmptyCap(),
        event_queue=ev_q,
        now_provider=lambda: now_dt,
    )
    ctrl.run_blocking()
    ctrl.run_blocking()
    events = []
    while not ev_q.empty():
        events.append(ev_q.get_nowait())
    assert sum(1 for e in events if e.event_type == "completed") == 1

    legacy_db = tmp_path / "legacy.npy"
    np.save(legacy_db, {"Old": {"descriptors": [np.ones((128,), dtype=np.float64)]}}, allow_pickle=True)
    app_cfg = _base_app_cfg(tmp_path, legacy_db)
    img_paths = [str(_write_png_unicode(tmp_path / f"ov_{i}.png", faces[i])) for i in range(4)]

    harness = _UiHarness()
    try:
        app = face_CUDA.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
        )
        app.show_create_database()
        app._enroll_entries["ism"].insert(0, "Ali")
        app._enroll_files_var.set(";".join(img_paths))
        harness.askyesno_result = False
        app._save_enrollment()
        assert FaceDatabaseStore.is_legacy_dlib_db(FaceDatabaseStore.load(legacy_db, allow_legacy=True)) is True

        harness.askyesno_result = True
        app._save_enrollment()
        loaded = FaceDatabaseStore.load(legacy_db)
        assert "Ali" in loaded and FaceDatabaseStore.is_legacy_dlib_db(loaded) is False

        art = export_attendance_report(
            {"Ali": {"name": None, "status": "Kelgan", "recorded": True, "similarity_prob": float("nan")}},
            tmp_path / "rep_nan",
            timestamp="t_nan",
        )
        wb = openpyxl.load_workbook(art.excel_path)
        assert wb["Davomat"][2][0].value is not None

        app.settings.reporting_ui.enable_binomial_analysis = False
        app.settings.reporting_ui.enable_similarity_analysis = False
        app.show_distribution_plot()
        app.show_probability_analysis()
        app.show_similarity_analysis()
        assert not harness.callback_errors
    finally:
        harness.close()


def test_tier5_manual_deadlines_midnight_crossing_past_late_and_invalid_next_morning(
    tmp_path: Path,
) -> None:
    db_path, _ = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)
    fixed_now = datetime(2026, 12, 1, 23, 50, 0)
    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
            now_provider=lambda: fixed_now,
        )
        # Valid midnight-spanning lecture: started 5m ago (23:45), ends after midnight (00:15)
        app.deadline_choice.set("time")
        app.late_deadline_choice.set("time")
        app.late_hour_var.set("23")
        app.late_minute_var.set("45")
        app.hour_var.set("0")
        app.minute_var.set("15")
        late_dt, end_dt = app._resolve_manual_deadlines()
        assert late_dt == datetime(2026, 12, 1, 23, 45, 0)
        assert end_dt == datetime(2026, 12, 2, 0, 15, 0)

        # Valid next-morning late and end: 00:05 < 00:15
        app.late_hour_var.set("0")
        app.late_minute_var.set("5")
        late_dt2, end_dt2 = app._resolve_manual_deadlines()
        assert late_dt2 == datetime(2026, 12, 2, 0, 5, 0)
        assert end_dt2 == datetime(2026, 12, 2, 0, 15, 0)

        # Invalid next-morning late >= end: 00:25 >= 00:15 must still be rejected
        app.late_hour_var.set("0")
        app.late_minute_var.set("25")
        with pytest.raises(ValueError):
            app._resolve_manual_deadlines()
    finally:
        harness.close()


def test_tier5_stop_attendance_cancels_queued_schedule_ready_without_ghost_camera(
    tmp_path: Path,
) -> None:
    db_path, _ = _make_enrolled_db(tmp_path)
    app_cfg = _base_app_cfg(tmp_path, db_path)
    now = datetime(2026, 12, 1, 9, 5, 0)
    sched = {
        d: {"start": "00:00", "late": "00:00", "end": "00:00"}
        for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    }
    sched["Tuesday"] = {"start": "09:00", "late": "09:15", "end": "10:00"}
    ScheduleStore(tmp_path / "s.json").save(sched)

    class _NeverOpenedCap:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    harness = _UiHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=tmp_path / "smtp.json",
            video_capture_factory=lambda *_a, **_kw: _NeverOpenedCap(),
            now_provider=lambda: now,
        )
        app.mode_choice.set("schedule")
        app.toggle_mode_input()
        app.start_attendance()
        time.sleep(0.1)
        app.stop_attendance()
        harness.pump(120)
        assert app._camera_controller is None
        assert not harness.callback_errors
    finally:
        harness.close()
