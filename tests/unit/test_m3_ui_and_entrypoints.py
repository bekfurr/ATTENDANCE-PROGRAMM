"""Unit and integration tests for Milestone 3 UI, settings UIs, and entrypoints."""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import gc
import json
from pathlib import Path
import ssl
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import openpyxl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from attendance_app.config import (  # noqa: E402
    AppSettings,
    SmtpSettings,
    load_app_settings,
    load_smtp_settings,
    save_app_settings,
    save_smtp_settings,
)
from attendance_app.recognition import FaceEngine  # noqa: E402
from attendance_app.storage import ContactsStore, FaceDatabaseStore, ScheduleStore  # noqa: E402
from attendance_app.ui import ensure_tcl_tk_env  # noqa: E402
from tests.unit.test_m1_config_storage_recognition import (  # noqa: E402
    _load_face_fixture_images,
    _write_png_unicode,
)
from tests.unit.test_m2_attendance_reporting_mailer import (  # noqa: E402
    _LocalSmtpServer,
    _generate_ephemeral_cert,
)


class _UiTestHarness:
    """Headless Tkinter driver with callback-error trapping and dialog mocks."""

    def __init__(self) -> None:
        ensure_tcl_tk_env()
        gc.collect()
        try:
            self.root = tk.Tk()
        except tk.TclError:
            gc.collect()
            time.sleep(0.05)
            self.root = tk.Tk()
        self.root.withdraw()
        self.callback_errors: list[tuple[type[BaseException], BaseException, Any]] = []
        self.root.report_callback_exception = self._on_error
        self.dialogs: list[tuple[str, str, str]] = []
        self.askyesno_result = True
        self.openfilenames_result: tuple[str, ...] = ()
        self.saveasfilename_result = ""

        self._orig_mb = {
            "showinfo": messagebox.showinfo,
            "showwarning": messagebox.showwarning,
            "showerror": messagebox.showerror,
            "askyesno": messagebox.askyesno,
        }
        self._orig_fd = {
            "askopenfilenames": filedialog.askopenfilenames,
            "askopenfilename": filedialog.askopenfilename,
            "asksaveasfilename": filedialog.asksaveasfilename,
        }

        messagebox.showinfo = lambda title="", message="", **kw: (
            self.dialogs.append(("showinfo", str(title), str(message))) or "ok"
        )
        messagebox.showwarning = lambda title="", message="", **kw: (
            self.dialogs.append(("showwarning", str(title), str(message))) or "ok"
        )
        messagebox.showerror = lambda title="", message="", **kw: (
            self.dialogs.append(("showerror", str(title), str(message))) or "ok"
        )
        messagebox.askyesno = lambda title="", message="", **kw: (
            self.dialogs.append(("askyesno", str(title), str(message))) or self.askyesno_result
        )
        filedialog.askopenfilenames = lambda **kw: self.openfilenames_result
        filedialog.askopenfilename = lambda **kw: (
            self.openfilenames_result[0] if self.openfilenames_result else ""
        )
        filedialog.asksaveasfilename = lambda **kw: self.saveasfilename_result

    def _on_error(
        self, exc_type: type[BaseException], exc_val: BaseException, exc_tb: Any
    ) -> None:
        self.callback_errors.append((exc_type, exc_val, exc_tb))

    def pump(self, ms: int = 40) -> None:
        end = time.monotonic() + ms / 1000.0
        while True:
            self.root.update_idletasks()
            self.root.update()
            if time.monotonic() >= end:
                break
            time.sleep(0.005)

    def pump_until(self, predicate: Any, timeout: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.pump(25)
            if predicate():
                return True
        self.pump(25)
        return bool(predicate())

    def walk(self, widget: tk.Misc | None = None) -> list[tk.Misc]:
        start = self.root if widget is None else widget
        out: list[tk.Misc] = []
        q: list[tk.Misc] = [start]
        while q:
            cur = q.pop(0)
            out.append(cur)
            try:
                q.extend(cur.winfo_children())
            except tk.TclError:
                pass
        return out

    def click_button(self, text_substring: str) -> tk.Button | ttk.Button:
        needle = text_substring.lower()
        for w in self.walk():
            if isinstance(w, (tk.Button, ttk.Button)):
                try:
                    txt = str(w.cget("text")).lower()
                except tk.TclError:
                    continue
                if needle in txt:
                    w.invoke()
                    self.pump(25)
                    return w
        raise LookupError(f"Button containing {text_substring!r} not found")

    def assert_no_errors(self) -> None:
        assert not self.callback_errors, f"Tk callback errors: {self.callback_errors!r}"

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


class _DummyVideoCapture:
    def __init__(self, frames: list[np.ndarray], opened: bool = True) -> None:
        self._frames = list(frames)
        self._idx = 0
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        del prop, value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        if self._idx >= len(self._frames):
            return False, None
        frm = self._frames[self._idx]
        self._idx += 1
        return True, frm.copy()

    def release(self) -> None:
        self.released = True
        self._opened = False


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    app_cfg_path = ws / "app_settings.json"
    smtp_cfg_path = ws / "smtp_settings.json"
    db_path = ws / "face_database.npy"
    contacts_path = ws / "contacts.json"
    schedule_path = ws / "s.json"

    cfg = AppSettings()
    cfg.recognition.models_dir = str(REPO_ROOT / "models")
    cfg.recognition.min_enrollment_images = 4
    cfg.camera.show_video_window = False
    cfg.camera.frame_poll_ms = 10
    cfg.schedule.schedule_file = str(schedule_path)
    cfg.schedule.schedule_poll_interval_sec = 0.1
    cfg.paths.database_path = str(db_path)
    cfg.paths.contacts_path = str(contacts_path)
    cfg.paths.reports_dir = str(ws / "reports")
    cfg.paths.charts_dir = str(ws / "charts")
    cfg.paths.cleanup_temp_charts = False
    save_app_settings(app_cfg_path, cfg)

    ContactsStore(contacts_path).save({"Dean": {"email": "dean@example.test"}})
    ScheduleStore(schedule_path).save(
        {
            "Monday": {"start": "09:00", "late": "09:15", "end": "10:00"},
            "Tuesday": {"start": "09:00", "late": "09:15", "end": "10:00"},
            "Wednesday": {"start": "09:00", "late": "09:15", "end": "10:00"},
            "Thursday": {"start": "09:00", "late": "09:15", "end": "10:00"},
            "Friday": {"start": "09:00", "late": "09:15", "end": "10:00"},
            "Saturday": {"start": "09:00", "late": "09:15", "end": "10:00"},
            "Sunday": {"start": "00:00", "late": "00:00", "end": "00:00"},
        }
    )
    return app_cfg_path, smtp_cfg_path, db_path, contacts_path, schedule_path


def test_entrypoints_import_without_tk_side_effect() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, face, face_CUDA; "
                "assert face.BACKEND_MODE == 'cpu' and face_CUDA.BACKEND_MODE == 'cuda'; "
                "assert callable(face.create_app) and callable(face.main); "
                "assert callable(face_CUDA.create_app) and callable(face_CUDA.main); "
                "import tkinter; "
                "assert getattr(tkinter, '_default_root', None) is None; "
                "assert 'matplotlib.pyplot' not in sys.modules"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_create_app_backend_status_and_wm_delete_cleanup(tmp_path: Path, mode: str) -> None:
    import face
    import face_CUDA

    app_cfg, smtp_cfg, _, _, _ = _setup_workspace(tmp_path)
    entry = face if mode == "cpu" else face_CUDA

    harness = _UiTestHarness()
    try:
        app = entry.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
        )
        harness.pump(60)
        assert app.backend_mode == mode
        assert app.requested_backend == mode
        assert app.face_engine is not None
        assert app.face_engine.active_backend in ("cpu", "cuda")
        banner = app.backend_banner_var.get()
        assert mode.upper() in banner
        if mode == "cuda" and app.face_engine.active_backend == "cpu":
            assert "Fallback" in banner

        proto = harness.root.protocol("WM_DELETE_WINDOW")
        assert proto
        harness.root.tk.call(proto)
        assert app._after_ids == set()
        assert app._destroyed is True
        harness.assert_no_errors()
    finally:
        harness.close()


def test_ui_navigation_toggle_mode_and_option_menu_preserves_5(tmp_path: Path) -> None:
    import face

    app_cfg, smtp_cfg, _, _, _ = _setup_workspace(tmp_path)
    harness = _UiTestHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
        )
        harness.pump(50)

        # Verify OptionMenu preserves '5' alongside 10, 15, 30
        option_menus = [
            w for w in harness.walk() if isinstance(w, (tk.OptionMenu, ttk.OptionMenu))
        ]
        timer_om = None
        for om in option_menus:
            menu = om["menu"]
            labels = [str(menu.entrycget(i, "label")) for i in range(menu.index("end") + 1)]
            if {"5", "10", "15", "30"}.issubset(set(labels)):
                timer_om = om
                break
        assert timer_om is not None
        menu = timer_om["menu"]
        menu.invoke(1)
        harness.pump(15)
        menu.invoke(0)
        harness.pump(15)
        assert str(timer_om.cget("text")) == "5"

        # Verify toggle_mode_input mutual exclusivity
        app.mode_choice.set("manual")
        app.deadline_choice.set("time")
        app.toggle_mode_input()
        harness.pump(20)
        assert app.time_frame is not None and app.time_frame.winfo_manager() == "pack"
        assert app.timer_frame is not None and app.timer_frame.winfo_manager() == ""

        app.deadline_choice.set("timer")
        app.toggle_mode_input()
        harness.pump(20)
        assert app.timer_frame.winfo_manager() == "pack"
        assert app.time_frame.winfo_manager() == ""

        app.mode_choice.set("schedule")
        app.toggle_mode_input()
        harness.pump(20)
        assert app.schedule_frame is not None and app.schedule_frame.winfo_manager() == "pack"
        assert app.manual_container is not None and app.manual_container.winfo_manager() == ""

        # Navigate across all screens cleanly
        for btn_text in (
            "Ro'yxatdan o'tkazish",
            "Dars Jadvali",
            "Hisobot va Tahlil",
            "O'xshashlik Tahlili",
            "Kontaktlar",
            "Email Jo'natish",
            "SMTP Sozlamalari",
            "Tizim Sozlamalari",
            "Davomat",
        ):
            harness.click_button(btn_text)
        harness.assert_no_errors()
    finally:
        harness.close()


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_attendance_mock_camera_resets_session_and_exports_report(
    tmp_path: Path, mode: str
) -> None:
    import face
    import face_CUDA

    app_cfg, smtp_cfg, db_path, _, _ = _setup_workspace(tmp_path)
    cfg = load_app_settings(app_cfg)
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    faces = _load_face_fixture_images()
    embs_a, _ = engine.enroll_images(
        [str(_write_png_unicode(tmp_path / f"a_{i}.png", faces[i])) for i in range(4)]
    )
    assert len(embs_a) == 4
    FaceDatabaseStore.save(
        db_path,
        {
            "Ali": {
                "name": "Ali",
                "surname": "Valiyev",
                "father_name": "Hasan",
                "faculty": "IT",
                "direction": "SE",
                "group": "101",
                "encodings": embs_a,
                "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE,
            }
        },
    )

    cap_calls: list[Any] = []

    def _cap_factory(source: Any, api: Any = None) -> _DummyVideoCapture:
        cap_calls.append((source, api))
        return _DummyVideoCapture([faces[4], faces[5]], opened=True)

    entry = face if mode == "cpu" else face_CUDA
    harness = _UiTestHarness()
    try:
        app = entry.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
            video_capture_factory=_cap_factory,
        )
        harness.pump(40)
        app.stop_attendance()
        app.stop_attendance()

        app.attendance = {"stale_student": {"status": "Kelgan"}}
        app.start_attendance()
        assert harness.pump_until(lambda: app.last_report_artifacts is not None, timeout=5.0)
        assert "stale_student" not in app.attendance
        assert "Ali" in app.attendance
        assert app.attendance["Ali"]["status"] == "Kelgan"
        assert app.last_report_artifacts is not None
        assert app.last_report_artifacts.excel_path.is_file()

        wb = openpyxl.load_workbook(app.last_report_artifacts.excel_path)
        assert set(["Davomat", "Ehtimollik Tahlili", "ChartData"]).issubset(wb.sheetnames)
        assert len(cap_calls) >= 1
        harness.assert_no_errors()
    finally:
        harness.close()


def test_legacy_dlib_database_warns_without_crashing(tmp_path: Path) -> None:
    import face

    app_cfg, smtp_cfg, db_path, _, _ = _setup_workspace(tmp_path)
    legacy_db = {
        "LegacyStudent": {
            "surname": "Old",
            "encodings": [np.ones((128,), dtype=np.float64)],
        }
    }
    np.save(db_path, legacy_db, allow_pickle=True)

    harness = _UiTestHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
        )
        harness.pump(40)
        app.start_attendance()
        harness.pump(30)
        assert any(kind == "showwarning" for kind, _, _ in harness.dialogs)

        harness.click_button("O'xshashlik Tahlili")
        harness.click_button("Tahlilni Boshlash")
        assert sum(1 for kind, _, _ in harness.dialogs if kind == "showwarning") >= 2
        harness.assert_no_errors()
    finally:
        harness.close()


def test_enrollment_and_scrollable_schedule_and_colon_contacts(tmp_path: Path) -> None:
    import face

    app_cfg, smtp_cfg, db_path, contacts_path, schedule_path = _setup_workspace(tmp_path)
    faces = _load_face_fixture_images()
    img_paths = [str(_write_png_unicode(tmp_path / f"s_{i}.png", faces[i])) for i in range(4)]

    harness = _UiTestHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
        )
        harness.pump(40)

        # 1. Enrollment: reject insufficient images, then enroll 4 images
        harness.click_button("Ro'yxatdan o'tkazish")
        app._enroll_entries["ism"].insert(0, "O'tkirbek")
        app._enroll_files_var.set(";".join(img_paths[:2]))
        harness.click_button("Saqlash")
        assert any(kind == "showerror" for kind, _, _ in harness.dialogs)
        assert not db_path.exists()

        harness.click_button("Ro'yxatdan o'tkazish")
        app._enroll_entries["ism"].insert(0, "O'tkirbek")
        app._enroll_entries["familiya"].insert(0, "G'olibov")
        app._enroll_files_var.set(";".join(img_paths))
        harness.click_button("Saqlash")
        loaded_db = FaceDatabaseStore.load(db_path)
        assert "O'tkirbek" in loaded_db
        assert loaded_db["O'tkirbek"]["model_type"] == FaceDatabaseStore.SFACE_MODEL_TYPE

        # 2. Scrollable schedule: reject bad time, then save valid with Sunday 00:00
        harness.click_button("Dars Jadvali")
        assert any(isinstance(w, tk.Canvas) for w in harness.walk())
        assert any(isinstance(w, ttk.Scrollbar) for w in harness.walk())
        before_sched = ScheduleStore(schedule_path).load()
        app._schedule_entries["Monday"]["start"].delete(0, tk.END)
        app._schedule_entries["Monday"]["start"].insert(0, "25:99")
        harness.click_button("Jadvalni Saqlash")
        assert ScheduleStore(schedule_path).load() == before_sched

        app._schedule_entries["Monday"]["start"].delete(0, tk.END)
        app._schedule_entries["Monday"]["start"].insert(0, "08:30")
        harness.click_button("Jadvalni Saqlash")
        after_sched = ScheduleStore(schedule_path).load()
        assert after_sched["Monday"]["start"] == "08:30"
        assert after_sched["Sunday"] == {"start": "00:00", "late": "00:00", "end": "00:00"}

        # 3. Contacts CRUD with colon & Unicode + invalid email rejection
        harness.click_button("Kontaktlar")
        app.contact_name_entry.insert(0, "Kafedra: AI")  # type: ignore[union-attr]
        app.contact_email_entry.insert(0, "not-an-email")  # type: ignore[union-attr]
        harness.click_button("Qo'shish / Yangilash")
        assert "Kafedra: AI" not in ContactsStore(contacts_path).load()

        app.contact_email_entry.delete(0, tk.END)  # type: ignore[union-attr]
        app.contact_email_entry.insert(0, "ai@uni.uz")  # type: ignore[union-attr]
        harness.click_button("Qo'shish / Yangilash")
        assert ContactsStore(contacts_path).load()["Kafedra: AI"]["email"] == "ai@uni.uz"

        idx = app._contact_keys.index("Kafedra: AI")
        app.contacts_listbox.selection_set(idx)  # type: ignore[union-attr]
        harness.click_button("Kontaktni O'chirish")
        assert "Kafedra: AI" not in ContactsStore(contacts_path).load()
        harness.assert_no_errors()
    finally:
        harness.close()


def test_summary_embedded_oo_plot_and_similarity_no_pyplot(tmp_path: Path) -> None:
    import face_CUDA

    app_cfg, smtp_cfg, db_path, _, _ = _setup_workspace(tmp_path)
    unit = np.zeros((128,), dtype=np.float32)
    unit[0] = 1.0
    unit_b = np.zeros((128,), dtype=np.float32)
    unit_b[1] = 1.0
    FaceDatabaseStore.save(
        db_path,
        {
            "Ali": {"name": "Ali", "encodings": [unit], "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE},
            "Vali": {"name": "Vali", "encodings": [unit_b], "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE},
        },
    )

    harness = _UiTestHarness()
    try:
        app = face_CUDA.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
        )
        app.attendance = {
            "Ali": {"name": "Ali", "status": "Kelgan", "arrival_time": "09:05:00"},
            "Vali": {"name": "Vali", "status": "Kelmagan"},
        }
        harness.click_button("Hisobot va Tahlil")
        harness.click_button("Taqsimot Chizmasini Ko'rish")
        harness.pump(40)
        assert "matplotlib.pyplot" not in sys.modules

        harness.click_button("O'xshashlik Tahlili")
        harness.pump(40)
        assert app._sim_text is not None
        sim_content = app._sim_text.get("1.0", tk.END)
        assert "Ali <-> Vali" in sim_content
        harness.assert_no_errors()
    finally:
        harness.close()


def test_smtp_ui_validation_restart_persistence_and_live_email_delivery(
    tmp_path: Path,
) -> None:
    import face

    app_cfg, smtp_cfg_path, _, _, _ = _setup_workspace(tmp_path)
    report_path = tmp_path / "sample_report.xlsx"
    wb = openpyxl.Workbook()
    wb.save(report_path)

    cert_path, key_path = _generate_ephemeral_cert(tmp_path)
    client_ssl_ctx = ssl.create_default_context(cafile=str(cert_path))

    srv = _LocalSmtpServer(
        mode="starttls",
        cert_path=cert_path,
        key_path=key_path,
        expected_credentials=("ui-sender@example.test", "StrongPass!"),
    )
    try:
        harness = _UiTestHarness()
        try:
            app = face.create_app(
                root=harness.root,
                settings_path=app_cfg,
                smtp_settings_path=smtp_cfg_path,
                ssl_context=client_ssl_ctx,
            )
            harness.pump(40)
            harness.click_button("SMTP Sozlamalari")

            # Password masked by default and toggles cleanly
            assert app._smtp_password_entry is not None
            assert str(app._smtp_password_entry.cget("show")) == "*"
            harness.click_button("Ko'rsatish")
            assert str(app._smtp_password_entry.cget("show")) == ""
            harness.click_button("Yashirish")
            assert str(app._smtp_password_entry.cget("show")) == "*"

            # Invalid port rejected without silent coercion to 587
            app._smtp_vars["email"].set("ui-sender@example.test")
            app._smtp_vars["smtp_server"].set("127.0.0.1")
            app._smtp_vars["smtp_port"].set("not-a-port")
            app._smtp_vars["password"].set("StrongPass!")
            harness.click_button("Sozlamalarni Saqlash")
            assert any(kind == "showerror" for kind, _, _ in harness.dialogs)
            assert not smtp_cfg_path.exists()

            # Valid save + test connection
            app._smtp_vars["smtp_port"].set(str(srv.port))
            app._smtp_vars["security_mode"].set("starttls")
            app._smtp_vars["timeout_seconds"].set("5.0")
            harness.click_button("Sozlamalarni Saqlash")
            saved = load_smtp_settings(smtp_cfg_path)
            assert saved.smtp_port == srv.port
            assert saved.security_mode == "starttls"

            harness.click_button("Ulanishni Tekshirish")
            assert harness.pump_until(
                lambda: "muvaffaqiyatli" in app._smtp_test_status_var.get().lower(),
                timeout=4.0,
            )
            harness.assert_no_errors()
        finally:
            harness.close()

        # Restart into new Tk instance and send report via Email Jo'natish UI
        harness2 = _UiTestHarness()
        try:
            app2 = face.create_app(
                root=harness2.root,
                settings_path=app_cfg,
                smtp_settings_path=smtp_cfg_path,
                ssl_context=client_ssl_ctx,
            )
            harness2.pump(40)
            harness2.click_button("SMTP Sozlamalari")
            assert app2._smtp_vars["smtp_port"].get() == str(srv.port)
            assert app2._smtp_vars["email"].get() == "ui-sender@example.test"

            harness2.click_button("Email Jo'natish")
            app2.email_file_var.set(str(report_path))
            harness2.click_button("Hisobotni Yuborish")
            assert harness2.pump_until(lambda: len(srv.messages) == 1, timeout=4.0)
            msg = srv.messages[0]
            assert msg["rcpt_to"] == ["dean@example.test"]
            assert srv.auth_attempts[-1] == ("ui-sender@example.test", "StrongPass!")
            parsed = msg["parsed"]
            attachments = [
                part.get_filename()
                for part in parsed.walk()
                if part.get_filename()
            ]
            assert "sample_report.xlsx" in attachments
            harness2.assert_no_errors()
        finally:
            harness2.close()
    finally:
        srv.close()


def test_stock_settings_ui_validation_restart_runtime_effect_and_reset(
    tmp_path: Path,
) -> None:
    import face

    app_cfg_path, smtp_cfg_path, _, _, _ = _setup_workspace(tmp_path)
    harness = _UiTestHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg_path,
            smtp_settings_path=smtp_cfg_path,
        )
        harness.pump(40)
        harness.click_button("Tizim Sozlamalari")

        notebooks = [w for w in harness.walk() if isinstance(w, ttk.Notebook)]
        assert len(notebooks) == 1
        assert len(notebooks[0].tabs()) == 5

        # Reject invalid cosine threshold without mutating disk
        app._settings_vars["recognition"]["cosine_threshold"].set("1.5")
        harness.click_button("Saqlash")
        assert any(kind == "showerror" for kind, _, _ in harness.dialogs)
        assert load_app_settings(app_cfg_path).recognition.cosine_threshold == pytest.approx(0.363)

        # Edit stock parameters across sections & verify live runtime update
        app._settings_vars["recognition"]["cosine_threshold"].set("0.98")
        app._settings_vars["recognition"]["min_enrollment_images"].set("2")
        app._settings_vars["camera"]["process_every_n_frames"].set("3")
        app._settings_vars["schedule"]["timer_presets"].set("5, 7, 20")
        app._settings_vars["paths"]["excel_prefix"].set("custom_prefix_")
        harness.click_button("Saqlash")

        persisted = load_app_settings(app_cfg_path)
        assert persisted.recognition.cosine_threshold == pytest.approx(0.98)
        assert persisted.recognition.min_enrollment_images == 2
        assert persisted.camera.process_every_n_frames == 3
        assert persisted.schedule.timer_presets == [5, 7, 20]
        assert persisted.paths.excel_prefix == "custom_prefix_"

        # Verify live FaceEngine rebuilt with new cosine_threshold=0.98
        assert app.face_engine is not None
        assert app.face_engine.settings.cosine_threshold == pytest.approx(0.98)
        faces = _load_face_fixture_images()
        emb0 = app.face_engine.extract_embedding(faces[0])
        emb5 = app.face_engine.extract_embedding(faces[5])
        strict_match = app.face_engine.match_embedding(
            emb5,
            {
                "Student": {
                    "name": "Student",
                    "encodings": [emb0],
                    "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE,
                }
            },
        )
        assert strict_match.is_match is False

        # Verify reload reverts unsaved edits
        app._settings_vars["recognition"]["cosine_threshold"].set("0.55")
        harness.click_button("Qayta yuklash")
        assert app._settings_vars["recognition"]["cosine_threshold"].get() == "0.98"
        harness.assert_no_errors()
    finally:
        harness.close()

    # Restart & verify persistence + Reset to Defaults
    harness2 = _UiTestHarness()
    try:
        app2 = face.create_app(
            root=harness2.root,
            settings_path=app_cfg_path,
            smtp_settings_path=smtp_cfg_path,
        )
        harness2.pump(40)
        assert app2.settings.recognition.cosine_threshold == pytest.approx(0.98)
        assert app2.settings.schedule.timer_presets == [5, 7, 20]

        harness2.click_button("Tizim Sozlamalari")
        harness2.askyesno_result = True
        harness2.click_button("Standart holatga tiklash")
        restored = load_app_settings(app_cfg_path)
        defaults = AppSettings()
        assert restored.recognition.cosine_threshold == pytest.approx(
            defaults.recognition.cosine_threshold
        )
        assert restored.schedule.timer_presets == defaults.schedule.timer_presets
        assert app2.settings.recognition.cosine_threshold == pytest.approx(
            defaults.recognition.cosine_threshold
        )
        harness2.assert_no_errors()
    finally:
        harness2.close()


def test_sanitized_repo_smtp_json_and_readme() -> None:
    smtp_data = json.loads((REPO_ROOT / "smtp_settings.json").read_text(encoding="utf-8"))
    assert smtp_data["password"] == ""
    assert smtp_data["email"] == ""
    assert smtp_data["smtp_port"] == 587
    assert smtp_data["security_mode"] == "starttls"
    assert "bekfurr" not in json.dumps(smtp_data).lower()

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert not readme_text.lstrip().startswith("]")
    assert "face.py" in readme_text
    assert "face_CUDA.py" in readme_text
    assert "SMTP Sozlamalari" in readme_text
    assert "Tizim Sozlamalari" in readme_text


class _SlowLoopingCapture:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self._opened = True

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        del prop, value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        time.sleep(0.02)
        return True, self._frame.copy()

    def release(self) -> None:
        self._opened = False


def test_concurrent_stop_attendance_from_background_threads(tmp_path: Path) -> None:
    import face

    app_cfg, smtp_cfg, db_path, _, _ = _setup_workspace(tmp_path)
    cfg = load_app_settings(app_cfg)
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    faces = _load_face_fixture_images()
    embs_a, _ = engine.enroll_images(
        [str(_write_png_unicode(tmp_path / f"stop_a_{i}.png", faces[i])) for i in range(4)]
    )
    FaceDatabaseStore.save(
        db_path,
        {
            "Ali": {
                "name": "Ali",
                "encodings": embs_a,
                "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE,
            }
        },
    )

    harness = _UiTestHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
            video_capture_factory=lambda src, api=None: _SlowLoopingCapture(faces[4]),
        )
        harness.pump(40)
        app.start_attendance()
        assert harness.pump_until(lambda: app._camera_controller is not None, timeout=2.0)

        thread_errors: list[tuple[type[BaseException], BaseException]] = []
        barrier = threading.Barrier(6)

        def _stop_worker() -> None:
            try:
                barrier.wait(timeout=2.0)
                app.stop_attendance()
            except BaseException as exc:
                thread_errors.append((type(exc), exc))

        threads = [threading.Thread(target=_stop_worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert not thread_errors, f"Background stop_attendance errors: {thread_errors!r}"

        harness.pump(80)
        assert app.session_status_var.get() in ("To'xtatildi", "Davomat yakunlandi")

        # Also verify off-main-thread stop_attendance marshals "To'xtatildi" cleanly via ui_queue
        app.session_status_var.set("Tayyor")
        bg_errors: list[BaseException] = []

        def _idle_stop() -> None:
            try:
                app.stop_attendance()
            except BaseException as exc:
                bg_errors.append(exc)

        t2 = threading.Thread(target=_idle_stop)
        t2.start()
        t2.join(timeout=2.0)
        assert not bg_errors
        assert harness.pump_until(lambda: app.session_status_var.get() == "To'xtatildi", timeout=2.0)
        harness.assert_no_errors()
    finally:
        harness.close()


def test_camera_open_failure_clears_attendance_and_preserves_error_status(tmp_path: Path) -> None:
    import face

    app_cfg, smtp_cfg, db_path, _, _ = _setup_workspace(tmp_path)
    cfg = load_app_settings(app_cfg)
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    faces = _load_face_fixture_images()
    embs_a, _ = engine.enroll_images(
        [str(_write_png_unicode(tmp_path / f"camfail_a_{i}.png", faces[i])) for i in range(4)]
    )
    FaceDatabaseStore.save(
        db_path,
        {
            "Ali": {
                "name": "Ali",
                "encodings": embs_a,
                "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE,
            }
        },
    )

    mode_flag = {"raise": False}

    def _failing_factory(src: Any, api: Any = None) -> _DummyVideoCapture:
        del src, api
        if mode_flag["raise"]:
            raise RuntimeError("Injected camera init failure")
        return _DummyVideoCapture([], opened=False)

    harness = _UiTestHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
            video_capture_factory=_failing_factory,
        )
        harness.pump(40)

        # Case 1: opened=False
        app.attendance = {"stale": {"status": "Kelgan"}}
        app.start_attendance()
        assert harness.pump_until(
            lambda: any(kind == "showerror" for kind, _, _ in harness.dialogs)
            and app._camera_controller is None,
            timeout=3.0,
        )
        harness.pump(60)
        assert app.attendance == {}
        assert app.session_status_var.get() == "Xatolik yuz berdi"
        assert app.last_report_artifacts is None

        # Case 2: video_capture_factory raises
        mode_flag["raise"] = True
        app.start_attendance()
        assert harness.pump_until(
            lambda: sum(1 for kind, _, _ in harness.dialogs if kind == "showerror") >= 2
            and app._camera_controller is None,
            timeout=3.0,
        )
        harness.pump(60)
        assert app.attendance == {}
        assert app.session_status_var.get() == "Xatolik yuz berdi"
        assert app.last_report_artifacts is None
        harness.assert_no_errors()
    finally:
        harness.close()


def test_start_attendance_from_non_setup_screen_manual_time_mode(tmp_path: Path) -> None:
    import face

    app_cfg, smtp_cfg, db_path, _, _ = _setup_workspace(tmp_path)
    cfg = load_app_settings(app_cfg)
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    faces = _load_face_fixture_images()
    embs_a, _ = engine.enroll_images(
        [str(_write_png_unicode(tmp_path / f"nonsetup_a_{i}.png", faces[i])) for i in range(4)]
    )
    FaceDatabaseStore.save(
        db_path,
        {
            "Ali": {
                "name": "Ali",
                "encodings": embs_a,
                "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE,
            }
        },
    )

    harness = _UiTestHarness()
    try:
        app = face.create_app(
            root=harness.root,
            settings_path=app_cfg,
            smtp_settings_path=smtp_cfg,
            video_capture_factory=lambda src, api=None: _DummyVideoCapture([faces[4], faces[5]], opened=True),
        )
        harness.pump(40)
        assert app.mode_choice.get() == "manual"
        assert app.late_deadline_choice.get() == "time"
        assert app.deadline_choice.get() == "time"

        # Switch away from Attendance Setup to Tizim Sozlamalari (destroying setup Entries)
        harness.click_button("Tizim Sozlamalari")
        assert app.late_hour_entry is None
        assert app.hour_entry is None

        app.start_attendance()
        assert harness.pump_until(lambda: app.last_report_artifacts is not None, timeout=5.0)
        assert "Ali" in app.attendance
        assert app.attendance["Ali"]["status"] == "Kelgan"
        harness.assert_no_errors()
    finally:
        harness.close()


def test_auto_send_after_attendance_delivers_excel_to_saved_contacts(tmp_path: Path) -> None:
    import face

    app_cfg, smtp_cfg_path, db_path, contacts_path, _ = _setup_workspace(tmp_path)
    cfg = load_app_settings(app_cfg)
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    faces = _load_face_fixture_images()
    embs_a, _ = engine.enroll_images(
        [str(_write_png_unicode(tmp_path / f"auto_a_{i}.png", faces[i])) for i in range(4)]
    )
    FaceDatabaseStore.save(
        db_path,
        {
            "Ali": {
                "name": "Ali",
                "encodings": embs_a,
                "model_type": FaceDatabaseStore.SFACE_MODEL_TYPE,
            }
        },
    )
    ContactsStore(contacts_path).save(
        {
            "Dean": {"email": "dean@example.test"},
            "Admin": {"email": "admin@example.test"},
        }
    )

    cert_path, key_path = _generate_ephemeral_cert(tmp_path)
    client_ssl_ctx = ssl.create_default_context(cafile=str(cert_path))
    srv = _LocalSmtpServer(
        mode="starttls",
        cert_path=cert_path,
        key_path=key_path,
        expected_credentials=("auto-sender@example.test", "AutoPass!"),
    )
    try:
        save_smtp_settings(
            smtp_cfg_path,
            SmtpSettings(
                email="auto-sender@example.test",
                smtp_server="127.0.0.1",
                smtp_port=srv.port,
                password="AutoPass!",
                security_mode="starttls",
                timeout_seconds=5.0,
                sender_name="Davomat Bot",
                auto_send_after_attendance=True,
            ),
        )

        harness = _UiTestHarness()
        try:
            app = face.create_app(
                root=harness.root,
                settings_path=app_cfg,
                smtp_settings_path=smtp_cfg_path,
                video_capture_factory=lambda src, api=None: _DummyVideoCapture([faces[4], faces[5]], opened=True),
                ssl_context=client_ssl_ctx,
            )
            harness.pump(40)
            app.start_attendance()
            assert harness.pump_until(lambda: len(srv.messages) == 2, timeout=6.0)
            assert app.last_report_artifacts is not None

            recipients = {rcpt for msg in srv.messages for rcpt in msg["rcpt_to"]}
            assert recipients == {"dean@example.test", "admin@example.test"}
            for msg in srv.messages:
                attachments = [
                    part.get_filename()
                    for part in msg["parsed"].walk()
                    if part.get_filename()
                ]
                assert app.last_report_artifacts.excel_path.name in attachments
            harness.assert_no_errors()
        finally:
            harness.close()
    finally:
        srv.close()
