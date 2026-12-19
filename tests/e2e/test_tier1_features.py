"""Tier 1 Category-Partition E2E Tests (94 cases across Features #1-#17, Areas F2-F11).

Strictly opaque-box, requirement-driven tests derived from ORIGINAL_REQUEST.md,
PROJECT.md (Feature Inventory & Interface Contracts), and TEST_INFRA.md.

Module top-level imports ONLY stdlib, cv2, numpy, pytest, and tests.e2e.helpers.
All attendance_app.*, entrypoint, openpyxl, scipy, PIL, matplotlib, and
onnxruntime imports are performed lazily inside test functions/helpers so
`pytest --collect-only` never fails while Implementation Track runs in parallel.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import inspect
import io
import json
import os
import re
import shutil
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

import cv2
import numpy as np
import pytest

from tests.e2e.helpers import (
    DEFAULT_SCHEDULE,
    FACE_IDENTITIES,
    REPO_ROOT,
    FaceFixtureGenerator,
    HeadlessTkDriver,
    IsolatedWorkspace,
    LocalSmtpServer,
    MockVideoCapture,
    MockVideoCaptureFactory,
    load_entrypoint,
)

pytestmark = pytest.mark.tier1


# ---------------------------------------------------------------------------
# Lazy Import & Opaque-Box Contract Adapters
# ---------------------------------------------------------------------------


def _lazy_import(module_path: str, attr: str | None = None) -> Any:
    mod = importlib.import_module(module_path)
    return mod if attr is None else getattr(mod, attr)


def _resolve_onnx_models_dir() -> Path | None:
    candidates: list[Path] = []
    env_dir = os.environ.get("E2E_ONNX_MODELS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / "models")
    for base in candidates:
        yunet = base / "face_detection_yunet_2023mar.onnx"
        sface = base / "face_recognition_sface_2021dec.onnx"
        if yunet.is_file() and sface.is_file():
            return base
    return None


def _require_onnx_models_dir() -> Path:
    models_dir = _resolve_onnx_models_dir()
    if models_dir is None:
        pytest.skip("ONNX models not present in models/ or E2E_ONNX_MODELS_DIR")
    return models_dir


def _build_recognition_settings(**overrides: Any) -> Any:
    RecognitionSettings = _lazy_import("attendance_app.config", "RecognitionSettings")
    sig = inspect.signature(RecognitionSettings)
    defaults: dict[str, Any] = {}
    if "models_dir" not in overrides:
        models_dir = _resolve_onnx_models_dir()
        if models_dir is not None:
            overrides["models_dir"] = str(models_dir)
    for k, v in overrides.items():
        if k in sig.parameters:
            defaults[k] = v
    return RecognitionSettings(**defaults)


def _face_db_load(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    FaceDatabaseStore = _lazy_import("attendance_app.storage", "FaceDatabaseStore")
    load_fn = getattr(FaceDatabaseStore, "load")
    sig = inspect.signature(load_fn)
    params = list(sig.parameters.keys())
    call_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
    if params and params[0] == "self":
        init_params = list(inspect.signature(FaceDatabaseStore.__init__).parameters.keys())
        if len(init_params) > 1:
            return FaceDatabaseStore(path).load(**call_kwargs)
        return FaceDatabaseStore().load(path, **call_kwargs)
    return load_fn(path, **call_kwargs)


def _face_db_save(path: str | Path, data: dict[str, Any]) -> None:
    FaceDatabaseStore = _lazy_import("attendance_app.storage", "FaceDatabaseStore")
    save_fn = getattr(FaceDatabaseStore, "save")
    params = list(inspect.signature(save_fn).parameters.keys())
    if params and params[0] == "self":
        init_params = list(inspect.signature(FaceDatabaseStore.__init__).parameters.keys())
        if len(init_params) > 1:
            FaceDatabaseStore(path).save(data)
            return
        FaceDatabaseStore().save(path, data)
        return
    save_fn(path, data)


def _face_db_is_legacy(data: dict[str, Any]) -> bool:
    FaceDatabaseStore = _lazy_import("attendance_app.storage", "FaceDatabaseStore")
    fn = getattr(FaceDatabaseStore, "is_legacy_dlib_db")
    params = list(inspect.signature(fn).parameters.keys())
    if params and params[0] == "self":
        return bool(FaceDatabaseStore().is_legacy_dlib_db(data))
    return bool(fn(data))


def _validate_schedule(data: dict[str, Any], path: Path | None = None) -> list[str]:
    ScheduleStore = _lazy_import("attendance_app.storage", "ScheduleStore")
    fn = getattr(ScheduleStore, "validate_schedule")
    params = list(inspect.signature(fn).parameters.keys())
    if params and params[0] == "self":
        store = ScheduleStore(path or Path("s.json"))
        return list(store.validate_schedule(data))
    return list(fn(data))


def _make_match_result(
    matched_key: str | None,
    display_name: str = "",
    is_match: bool = True,
    probability: float = 0.95,
    distance: float = 0.15,
    raw_score: float = 0.85,
) -> Any:
    MatchResult = _lazy_import("attendance_app.recognition", "MatchResult")
    sig = inspect.signature(MatchResult)
    candidates = {
        "matched_key": matched_key,
        "display_name": display_name or (matched_key or "Nomalum"),
        "is_match": is_match,
        "probability": probability,
        "distance": distance,
        "raw_score": raw_score,
    }
    kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}
    return MatchResult(**kwargs)


def _create_attendance_session(
    roster_keys: list[str],
    start_hhmm: str = "09:00",
    late_hhmm: str = "09:15",
    end_hhmm: str = "10:00",
    ref_date: dt.date | None = None,
) -> Any:
    AttendanceSession = _lazy_import("attendance_app.attendance", "AttendanceSession")
    sig = inspect.signature(AttendanceSession.__init__)
    params = sig.parameters
    d = ref_date or dt.date(2026, 11, 30)
    sh, sm = map(int, start_hhmm.split(":"))
    lh, lm = map(int, late_hhmm.split(":"))
    eh, em = map(int, end_hhmm.split(":"))
    start_t = dt.time(sh, sm)
    late_t = dt.time(lh, lm)
    end_t = dt.time(eh, em)
    start_dt = dt.datetime.combine(d, start_t)
    late_dt = dt.datetime.combine(d, late_t)
    end_dt = dt.datetime.combine(d, end_t)
    db_dict = {
        k: {
            "name": k,
            "surname": "",
            "father_name": "",
            "faculty": "IT",
            "direction": "SE",
            "group": "201",
            "encodings": [],
            "model_type": "sface_2021dec",
        }
        for k in roster_keys
    }
    day_sched = {"start": start_hhmm, "late": late_hhmm, "end": end_hhmm}

    kwargs: dict[str, Any] = {}
    for pname, param in params.items():
        if pname == "self":
            continue
        low = pname.lower()
        if low in {"database", "face_database", "db", "student_db", "students_db"}:
            kwargs[pname] = db_dict
        elif low in {"roster", "students", "student_keys", "enrolled_students", "names"}:
            kwargs[pname] = list(roster_keys)
        elif low in {"start_time", "start"}:
            ann = str(param.annotation).lower()
            kwargs[pname] = start_dt if "datetime" in ann else (start_hhmm if "str" in ann else start_t)
        elif low in {"late_time", "late", "late_deadline"}:
            ann = str(param.annotation).lower()
            kwargs[pname] = late_dt if "datetime" in ann else (late_hhmm if "str" in ann else late_t)
        elif low in {"end_time", "end", "deadline"}:
            ann = str(param.annotation).lower()
            kwargs[pname] = end_dt if "datetime" in ann else (end_hhmm if "str" in ann else end_t)
        elif low in {"day_schedule", "schedule_window", "window"}:
            kwargs[pname] = day_sched
        elif low in {"schedule", "schedule_data"}:
            kwargs[pname] = {d.strftime("%A"): day_sched}
        elif low == "mark_absent_on_finish":
            kwargs[pname] = True
    return AttendanceSession(**kwargs)


def _mark_session_detection(session: Any, student_key: str | None, match_result: Any, now: dt.datetime) -> Any:
    fn = session.mark_detection
    params = list(inspect.signature(fn).parameters.keys())
    if len(params) >= 3:
        return fn(student_key, match_result, now)
    if len(params) == 2:
        if params[0] in {"match_result", "match", "result"}:
            return fn(match_result, now)
        return fn(student_key, now)
    return fn(match_result)


def _extract_record_status(rec: Any) -> str:
    if isinstance(rec, str):
        return rec
    if isinstance(rec, dict):
        for key in ("status", "state", "attendance_status"):
            if key in rec:
                return str(rec[key])
    for attr in ("status", "state", "attendance_status"):
        if hasattr(rec, attr):
            return str(getattr(rec, attr))
    return str(rec)


def _interpret_schedule_decision(dec: Any) -> dict[str, Any]:
    is_active = False
    for attr in ("is_active", "active", "should_track", "in_window"):
        if hasattr(dec, attr):
            is_active = bool(getattr(dec, attr))
            break
    else:
        state_val = str(getattr(dec, "state", getattr(dec, "status", getattr(dec, "mode", "")))).lower()
        is_active = state_val in {"active", "ontime", "on_time", "late", "tracking", "running"}

    is_late = False
    for attr in ("is_late", "late"):
        if hasattr(dec, attr):
            is_late = bool(getattr(dec, attr))
            break
    else:
        state_val = str(getattr(dec, "state", getattr(dec, "status", getattr(dec, "mode", "")))).lower()
        is_late = state_val == "late"

    wait_seconds: float | None = None
    for attr in ("wait_seconds", "wait_sec", "delay_seconds", "seconds_until_start"):
        if hasattr(dec, attr) and getattr(dec, attr) is not None:
            wait_seconds = float(getattr(dec, attr))
            break

    next_start: Any = None
    for attr in ("next_start", "next_window_start", "target_datetime", "next_start_time", "window_start"):
        if hasattr(dec, attr) and getattr(dec, attr) is not None:
            next_start = getattr(dec, attr)
            break

    state_str = str(getattr(dec, "state", getattr(dec, "status", getattr(dec, "mode", "")))).lower()
    return {
        "is_active": is_active,
        "is_late": is_late,
        "wait_seconds": wait_seconds,
        "next_start": next_start,
        "state": state_str,
        "raw": dec,
    }


def _build_sface_db_from_fixtures(
    engine: Any,
    face_fixtures: FaceFixtureGenerator,
    identities: tuple[str, ...] = ("student_a", "student_b"),
    images_per_student: int = 5,
) -> dict[str, dict[str, Any]]:
    db: dict[str, dict[str, Any]] = {}
    for ident in identities:
        paths = [str(p) for p in face_fixtures.get_identity_paths(ident)[:images_per_student]]
        embeddings, _ = engine.enroll_images(paths)
        assert len(embeddings) >= 1
        db[ident] = {
            "name": ident,
            "surname": "Test",
            "father_name": "Testovich",
            "faculty": "IT",
            "direction": "SE",
            "group": "201",
            "encodings": embeddings,
            "model_type": "sface_2021dec",
        }
    return db


def _run_camera_controller_session(
    settings: Any,
    engine: Any,
    database: dict[str, Any],
    video_capture_factory: MockVideoCaptureFactory,
    source: Any = 0,
    session: Any = None,
    stop_event: threading.Event | None = None,
    max_wait_sec: float = 5.0,
) -> dict[str, Any]:
    CameraSessionController = _lazy_import("attendance_app.attendance", "CameraSessionController")
    if session is None:
        session = _create_attendance_session(
            list(database.keys()),
            "00:00",
            "23:58",
            "23:59",
            ref_date=dt.date.today(),
        )
    ev_stop = stop_event or threading.Event()
    events: list[Any] = []
    frames: list[np.ndarray] = []

    def _on_event(evt: Any) -> None:
        events.append(evt)
        if isinstance(evt, dict):
            for k in ("frame", "annotated_frame", "bgr_frame"):
                if isinstance(evt.get(k), np.ndarray):
                    frames.append(evt[k].copy())
        else:
            for k in ("frame", "annotated_frame", "bgr_frame"):
                val = getattr(evt, k, None)
                if isinstance(val, np.ndarray):
                    frames.append(val.copy())

    def _on_frame(frame: np.ndarray, *args: Any, **kwargs: Any) -> None:
        if isinstance(frame, np.ndarray):
            frames.append(frame.copy())

    sig = inspect.signature(CameraSessionController.__init__)
    kwargs: dict[str, Any] = {}
    for pname in sig.parameters:
        if pname == "self":
            continue
        low = pname.lower()
        if low in {"settings", "app_settings"}:
            kwargs[pname] = settings
        elif low in {"camera_settings", "camera_cfg"}:
            kwargs[pname] = settings.camera
        elif low in {"recognition_settings", "rec_settings"}:
            kwargs[pname] = settings.recognition
        elif low in {"engine", "face_engine"}:
            kwargs[pname] = engine
        elif low in {"session", "attendance_session"}:
            kwargs[pname] = session
        elif low in {"database", "face_database", "db"}:
            kwargs[pname] = database
        elif low in {"video_capture_factory", "capture_factory"}:
            kwargs[pname] = video_capture_factory
        elif low in {"source", "camera_source"}:
            kwargs[pname] = source
        elif low in {"stop_event", "cancel_event"}:
            kwargs[pname] = ev_stop
        elif low in {"event_callback", "on_event", "callback"}:
            kwargs[pname] = _on_event
        elif low in {"frame_callback", "on_frame"}:
            kwargs[pname] = _on_frame

    ctrl = CameraSessionController(**kwargs)

    # Run controller via run() or start()+join() depending on interface
    if hasattr(ctrl, "run") and callable(ctrl.run):
        run_sig = inspect.signature(ctrl.run)
        rkwargs: dict[str, Any] = {}
        for pname in run_sig.parameters:
            low = pname.lower()
            if low in {"source", "camera_source"}:
                rkwargs[pname] = source
            elif low in {"stop_event", "cancel_event"}:
                rkwargs[pname] = ev_stop
            elif low in {"database", "face_database", "db"}:
                rkwargs[pname] = database
            elif low in {"session", "attendance_session"}:
                rkwargs[pname] = session
        t = threading.Thread(target=lambda: ctrl.run(**rkwargs), daemon=True)
        t.start()
        t.join(timeout=max_wait_sec)
        if t.is_alive():
            ev_stop.set()
            t.join(timeout=2.0)
            raise AssertionError("CameraSessionController.run() did not exit before timeout")
    elif hasattr(ctrl, "start") and callable(ctrl.start):
        ctrl.start()
        if hasattr(ctrl, "wait") and callable(ctrl.wait):
            ctrl.wait(timeout=max_wait_sec)
        elif hasattr(ctrl, "join") and callable(ctrl.join):
            ctrl.join(timeout=max_wait_sec)
        else:
            deadline = time.monotonic() + max_wait_sec
            while time.monotonic() < deadline and getattr(ctrl, "is_running", False):
                time.sleep(0.02)
    else:
        raise AssertionError("CameraSessionController exposes neither run() nor start()")

    return {"controller": ctrl, "session": session, "events": events, "frames": frames}


# ---------------------------------------------------------------------------
# Resilient UI Helpers (for Features #13-#16)
# ---------------------------------------------------------------------------


def _widget_text(widget: tk.Misc) -> str:
    for opt in ("text", "label"):
        try:
            val = widget.cget(opt)
            if val:
                return str(val)
        except tk.TclError:
            pass
    return ""


def _find_button_any(
    tk_driver: HeadlessTkDriver,
    keywords: tuple[str, ...],
    root_widget: tk.Misc | None = None,
) -> tk.Button | ttk.Button:
    kws = [k.lower() for k in keywords]
    matches: list[tk.Button | ttk.Button] = []
    for w in tk_driver.walk_widgets(root_widget):
        if isinstance(w, (tk.Button, ttk.Button)):
            txt = _widget_text(w).lower()
            if any(k in txt for k in kws):
                matches.append(w)
    if not matches:
        raise LookupError(f"No button matching any of {keywords!r} found")
    for m in matches:
        try:
            if m.winfo_ismapped():
                return m
        except tk.TclError:
            pass
    return matches[0]


def _click_button_any(
    tk_driver: HeadlessTkDriver,
    keywords: tuple[str, ...],
    root_widget: tk.Misc | None = None,
) -> tk.Button | ttk.Button:
    btn = _find_button_any(tk_driver, keywords, root_widget=root_widget)
    btn.invoke()
    tk_driver.pump(25)
    return btn


def _open_screen_by_keywords(
    tk_driver: HeadlessTkDriver,
    keywords: tuple[str, ...],
) -> bool:
    kws = [k.lower() for k in keywords]
    # 1. Check ttk.Notebook tabs
    for w in tk_driver.walk_widgets():
        if isinstance(w, ttk.Notebook):
            for tab_id in w.tabs():
                tab_text = str(w.tab(tab_id, "text")).lower()
                if any(k in tab_text for k in kws):
                    w.select(tab_id)
                    tk_driver.pump(25)
                    return True
    # 2. Check navigation buttons
    try:
        _click_button_any(tk_driver, keywords)
        tk_driver.pump(30)
        return True
    except LookupError:
        return False


def _is_widget_visible(w: tk.Misc) -> bool:
    try:
        if bool(w.winfo_ismapped()):
            return True
        cur: tk.Misc | None = w
        while cur is not None and not isinstance(cur, (tk.Tk, tk.Toplevel)):
            parent = cur.master
            if isinstance(parent, ttk.Notebook):
                if str(cur) != str(parent.select()):
                    return False
            elif not cur.winfo_manager():
                return False
            cur = parent
        return True
    except tk.TclError:
        return False


def _find_mapped_entries(
    tk_driver: HeadlessTkDriver,
    include_combobox: bool = False,
) -> list[tk.Entry | ttk.Entry]:
    entries = tk_driver.find_entries(include_combobox=include_combobox)
    mapped: list[tk.Entry | ttk.Entry] = []
    for e in entries:
        try:
            if e.winfo_ismapped():
                mapped.append(e)
        except tk.TclError:
            pass
    if mapped:
        return mapped
    visible = [e for e in entries if _is_widget_visible(e)]
    return visible if visible else entries


def _find_labeled_input(
    tk_driver: HeadlessTkDriver,
    label_keywords: tuple[str, ...],
    widget_types: tuple[type[tk.Misc], ...] = (tk.Entry, ttk.Entry, ttk.Combobox),
    root_widget: tk.Misc | None = None,
) -> tk.Misc | None:
    kws = [k.lower() for k in label_keywords]
    all_widgets = tk_driver.walk_widgets(root_widget)
    candidates: list[tk.Misc] = []
    for w in all_widgets:
        if isinstance(w, (tk.Label, ttk.Label)):
            ltxt = _widget_text(w).lower()
            if not any(k in ltxt for k in kws):
                continue
            parent = w.master
            if parent is None:
                continue
            # Check direct siblings inside same parent
            siblings = [c for c in parent.winfo_children() if isinstance(c, widget_types)]
            if len(siblings) == 1:
                candidates.append(siblings[0])
            elif len(siblings) > 1:
                matched_sib: tk.Misc | None = None
                # Match same grid row if grid-managed
                try:
                    l_info = w.grid_info()
                    l_row = l_info.get("row")
                    if l_row is not None:
                        for sib in siblings:
                            if sib.grid_info().get("row") == l_row:
                                matched_sib = sib
                                break
                except tk.TclError:
                    pass
                # Or pick next widget in children order
                if matched_sib is None:
                    children = list(parent.winfo_children())
                    try:
                        idx = children.index(w)
                        for sib in children[idx + 1 :]:
                            if isinstance(sib, widget_types):
                                matched_sib = sib
                                break
                    except ValueError:
                        pass
                candidates.append(matched_sib if matched_sib is not None else siblings[0])
    if not candidates:
        return None
    for c in candidates:
        try:
            if c.winfo_ismapped():
                return c
        except tk.TclError:
            pass
    for c in candidates:
        if _is_widget_visible(c):
            return c
    return candidates[0]


def _set_input_value(tk_driver: HeadlessTkDriver, widget: tk.Misc, value: str) -> None:
    if isinstance(widget, ttk.Combobox):
        tk_driver.select_combobox(widget, value)
    elif isinstance(widget, (tk.Entry, ttk.Entry)):
        tk_driver.set_entry(widget, value)
    elif isinstance(widget, (tk.Spinbox, ttk.Spinbox)):
        widget.delete(0, tk.END)
        widget.insert(0, value)
        tk_driver.pump(10)


def _create_app_for_test(
    info: Any,
    root: tk.Tk,
    ws: IsolatedWorkspace,
    **overrides: Any,
) -> Any:
    assert info.import_error is None, f"Entrypoint import failed: {info.import_error}"
    assert callable(info.create_app)
    return info.create_app(
        root=root,
        settings_path=str(ws.app_settings_path),
        smtp_settings_path=str(ws.smtp_settings_path),
        **overrides,
    )


# ===========================================================================
# Feature #1 — Dependency Manifest (`requirements.txt`) | Area: F2 | 5 cases
# ===========================================================================


def test_f01_requirements_manifest_lists_modern_packages_and_excludes_legacy() -> None:
    """Feature #1 (Area F2): requirements.txt lists modern Python 3.14 stack and excludes dlib/face_recognition."""
    req_path = REPO_ROOT / "requirements.txt"
    assert req_path.is_file()
    raw = req_path.read_text(encoding="utf-8")
    names: list[str] = []
    for line in raw.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        pkg = re.split(r"[<>=!~;\[\s]", stripped, maxsplit=1)[0].strip().lower().replace("_", "-")
        if pkg:
            names.append(pkg)

    assert "dlib" not in names
    assert "face-recognition" not in names
    assert "face-recognition-models" not in names
    assert ("opencv-python" in names) or ("opencv-contrib-python" in names)
    for required in ("numpy", "onnxruntime", "pillow", "pandas", "openpyxl", "matplotlib", "scipy", "pytest"):
        assert required in names, f"Missing {required} in requirements.txt"


def test_f01_core_vision_and_onnx_packages_import_cleanly() -> None:
    """Feature #1 (Area F2): Core vision, onnxruntime, and Pillow packages import and expose YuNet/SFace."""
    onnxruntime = _lazy_import("onnxruntime")
    PIL_Image = _lazy_import("PIL.Image")

    assert hasattr(cv2, "FaceDetectorYN")
    assert hasattr(cv2, "FaceRecognizerSF")
    providers = onnxruntime.get_available_providers()
    assert isinstance(providers, list) and len(providers) >= 1
    assert "CPUExecutionProvider" in providers
    img = PIL_Image.new("RGB", (8, 8))
    assert img.size == (8, 8)


def test_f01_data_reporting_and_plot_packages_import_cleanly() -> None:
    """Feature #1 (Area F2): pandas, openpyxl, matplotlib (Agg), and scipy import and execute cleanly."""
    pandas = _lazy_import("pandas")
    openpyxl = _lazy_import("openpyxl")
    Figure = _lazy_import("matplotlib.figure", "Figure")
    stats = _lazy_import("scipy.stats")

    assert hasattr(pandas, "DataFrame")
    wb = openpyxl.Workbook()
    assert len(wb.sheetnames) >= 1
    assert stats.binom.pmf(2, 4, 0.5) == pytest.approx(0.375)
    fig = Figure(figsize=(4, 3))
    assert fig is not None


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f01_entrypoints_import_without_legacy_dlib(backend_mode: str) -> None:
    """Feature #1 (Area F2): face.py (cpu) and face_CUDA.py (cuda) import without dlib/face_recognition."""
    import sys

    info = load_entrypoint(backend_mode, reload_module=True)  # type: ignore[arg-type]
    assert info.import_error is None, f"Failed importing {info.module_name}: {info.import_error}"
    assert info.is_modernized is True
    assert "dlib" not in sys.modules
    assert "face_recognition" not in sys.modules


# ===========================================================================
# Feature #2 — ONNX Recognition Models (`models/`) | Area: F2 | 5 cases
# ===========================================================================


def test_f02_default_models_dir_contains_valid_yunet_and_sface_onnx() -> None:
    """Feature #2 (Area F2): models/ holds valid YuNet & SFace ONNX files loadable by OpenCV."""
    models_dir = _require_onnx_models_dir()
    yunet = models_dir / "face_detection_yunet_2023mar.onnx"
    sface = models_dir / "face_recognition_sface_2021dec.onnx"
    assert yunet.is_file() and yunet.stat().st_size > 100_000
    assert sface.is_file() and sface.stat().st_size > 100_000

    det = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.6, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(str(sface), "")
    assert det is not None
    assert rec is not None


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f02_face_engine_loads_models_from_custom_dir(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    backend_mode: str,
) -> None:
    """Feature #2 (Area F2): FaceEngine loads ONNX models from a custom models_dir on CPU & CUDA."""
    models_dir = _require_onnx_models_dir()
    custom_dir = isolated_workspace.root / "custom_models"
    custom_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(models_dir / "face_detection_yunet_2023mar.onnx", custom_dir / "face_detection_yunet_2023mar.onnx")
    shutil.copy2(models_dir / "face_recognition_sface_2021dec.onnx", custom_dir / "face_recognition_sface_2021dec.onnx")

    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(models_dir=str(custom_dir))
    engine = FaceEngine(settings, requested_backend=backend_mode)

    bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    assert bgr is not None
    faces = engine.detect_faces(bgr)
    assert len(faces) >= 1
    emb = engine.extract_embedding(bgr, faces[0])
    flat = np.asarray(emb, dtype=np.float32).reshape(-1)
    assert flat.shape == (128,)


def test_f02_face_engine_loads_custom_model_filenames(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #2 (Area F2): FaceEngine honors configured yunet_model_file and sface_model_file names."""
    models_dir = _require_onnx_models_dir()
    alt_dir = isolated_workspace.root / "alt_models"
    alt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(models_dir / "face_detection_yunet_2023mar.onnx", alt_dir / "yunet_custom.onnx")
    shutil.copy2(models_dir / "face_recognition_sface_2021dec.onnx", alt_dir / "sface_custom.onnx")

    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(
        models_dir=str(alt_dir),
        yunet_model_file="yunet_custom.onnx",
        sface_model_file="sface_custom.onnx",
    )
    engine = FaceEngine(settings, requested_backend="cpu")

    bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[0])
    assert bgr is not None
    faces = engine.detect_faces(bgr)
    assert len(faces) >= 1
    emb = np.asarray(engine.extract_embedding(bgr, faces[0]), dtype=np.float32).reshape(-1)
    assert emb.shape == (128,)


def test_f02_yunet_sface_produce_l2_normalized_128d_embeddings_across_identities(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #2 (Area F2): YuNet+SFace produce finite L2-normalized 128-D float32 embeddings across all identities."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    engine = FaceEngine(_build_recognition_settings(), requested_backend="cpu")

    for ident in FACE_IDENTITIES:
        bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths(ident)[0])
        assert bgr is not None
        faces = engine.detect_faces(bgr)
        assert len(faces) >= 1, f"No face detected for {ident}"
        emb = np.asarray(engine.extract_embedding(bgr, faces[0]))
        assert emb.dtype == np.float32
        flat = emb.reshape(-1)
        assert flat.shape == (128,)
        assert np.all(np.isfinite(flat))
        assert float(np.linalg.norm(flat)) == pytest.approx(1.0, abs=1e-3)


# ===========================================================================
# Feature #3 — Pluggable CPU & CUDA-Fallback Engine | Area: F2, F4 | 6 cases
# ===========================================================================


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f03_face_engine_backend_mode_and_cuda_fallback_contract(backend_mode: str) -> None:
    """Feature #3 (Area F2, F4): FaceEngine exposes backend properties and falls back cleanly on non-CUDA hosts."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    engine = FaceEngine(_build_recognition_settings(), requested_backend=backend_mode)

    assert engine.requested_backend == backend_mode
    assert engine.active_backend in ("cpu", "cuda")
    assert isinstance(engine.cuda_available, bool)
    if backend_mode == "cpu":
        assert engine.active_backend == "cpu"
        assert engine.fallback_reason is None
    else:
        if engine.cuda_available:
            assert engine.active_backend == "cuda"
        else:
            assert engine.active_backend == "cpu"
            assert isinstance(engine.fallback_reason, str) and len(engine.fallback_reason.strip()) > 0


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f03_face_engine_detect_and_extract_embedding_parity(
    face_fixtures: FaceFixtureGenerator,
    backend_mode: str,
) -> None:
    """Feature #3 (Area F2, F4): detect_faces and extract_embedding (explicit vs None face) produce matching embeddings."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    engine = FaceEngine(_build_recognition_settings(), requested_backend=backend_mode)

    a0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    assert a0 is not None
    frame = face_fixtures.make_transformed_frame(a0, size=(640, 480), scale=1.0, angle=3.0)
    faces = engine.detect_faces(frame)
    assert len(faces) >= 1

    emb_with_face = np.asarray(engine.extract_embedding(frame, faces[0]), dtype=np.float32).reshape(-1)
    emb_auto = np.asarray(engine.extract_embedding(frame, None), dtype=np.float32).reshape(-1)
    assert emb_with_face.shape == (128,)
    assert emb_auto.shape == (128,)
    cosine = float(np.dot(emb_with_face, emb_auto))
    assert cosine >= 0.99


@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_f03_face_engine_match_embedding_supports_cosine_and_l2_metrics(
    face_fixtures: FaceFixtureGenerator,
    metric: str,
) -> None:
    """Feature #3 (Area F2, F4): match_embedding matches held-out student_a under both cosine and l2 metrics."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    engine = FaceEngine(_build_recognition_settings(recognition_metric=metric), requested_backend="cpu")
    db = _build_sface_db_from_fixtures(engine, face_fixtures, identities=("student_a", "student_b"), images_per_student=4)

    query_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    assert query_bgr is not None
    query_emb = engine.extract_embedding(query_bgr)
    res = engine.match_embedding(query_emb, db)

    assert res.is_match is True
    assert res.matched_key == "student_a"
    assert 0.0 <= float(res.probability) <= 1.0
    assert np.isfinite(float(res.distance))
    assert np.isfinite(float(res.raw_score))


# ===========================================================================
# Feature #4 — Unified Face Enrollment & DB Store | Area: F3, F4 | 6 cases
# ===========================================================================


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f04_enroll_images_meets_min_enrollment_images(
    face_fixtures: FaceFixtureGenerator,
    backend_mode: str,
) -> None:
    """Feature #4 (Area F3, F4): enroll_images processes >= min_enrollment_images cleanly on CPU and CUDA."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(min_enrollment_images=5)
    engine = FaceEngine(settings, requested_backend=backend_mode)

    paths = [str(p) for p in face_fixtures.get_identity_paths("student_a")]
    embeddings, skipped = engine.enroll_images(paths)
    assert len(embeddings) >= 5
    assert skipped == []
    for emb in embeddings:
        arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        assert arr.shape == (128,)
        assert float(np.linalg.norm(arr)) == pytest.approx(1.0, abs=1e-3)


def test_f04_face_database_store_save_and_load_sface_schema(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #4 (Area F3, F4): FaceDatabaseStore saves and reloads SFace schema with metadata and model_type."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    engine = FaceEngine(_build_recognition_settings(), requested_backend="cpu")
    paths = [str(p) for p in face_fixtures.get_identity_paths("student_a")[:5]]
    embeddings, _ = engine.enroll_images(paths)

    payload = {
        "student_a": {
            "name": "Ali",
            "surname": "Valiyev",
            "father_name": "Hasan",
            "faculty": "IT",
            "direction": "SE",
            "group": "201",
            "encodings": embeddings,
            "model_type": "sface_2021dec",
        }
    }
    _face_db_save(isolated_workspace.database_path, payload)
    loaded = _face_db_load(isolated_workspace.database_path)

    assert "student_a" in loaded
    assert loaded["student_a"]["name"] == "Ali"
    assert loaded["student_a"]["surname"] == "Valiyev"
    assert loaded["student_a"]["model_type"] == "sface_2021dec"
    assert _face_db_is_legacy(loaded) is False
    assert len(loaded["student_a"]["encodings"]) == len(embeddings)
    assert np.allclose(loaded["student_a"]["encodings"][0], embeddings[0], atol=1e-5)


def test_f04_face_database_store_detects_legacy_dlib_db(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #4 (Area F3, F4): FaceDatabaseStore detects and flags legacy float64 dlib .npy DBs cleanly."""
    isolated_workspace.write_legacy_dlib_db(("Legacy Student",))
    raw_loaded = np.load(isolated_workspace.database_path, allow_pickle=True).item()
    assert _face_db_is_legacy(raw_loaded) is True

    try:
        loaded = _face_db_load(isolated_workspace.database_path)
        assert "Legacy Student" in loaded
        assert _face_db_is_legacy(loaded) is True
    except ValueError as exc:
        # Clean LegacyDatabaseError / ValueError rejection on default load is valid;
        # also verify allow_legacy=True loads cleanly if supported.
        assert "legacy" in str(exc).lower() or "dlib" in str(exc).lower() or "sface" in str(exc).lower()
        loaded_allow = _face_db_load(isolated_workspace.database_path, allow_legacy=True)
        assert "Legacy Student" in loaded_allow
        assert _face_db_is_legacy(loaded_allow) is True


def test_f04_enroll_images_skips_non_face_and_retains_valid_faces(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #4 (Area F3, F4): enroll_images skips non-face image while keeping all valid student faces."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    engine = FaceEngine(_build_recognition_settings(), requested_backend="cpu")

    valid_paths = [str(p) for p in face_fixtures.get_identity_paths("student_b")[:5]]
    blank_path = str(face_fixtures.get_negative_path("non_face_blank.png"))
    embeddings, skipped = engine.enroll_images(valid_paths + [blank_path])

    assert len(embeddings) == 5
    assert any("non_face_blank.png" in str(s) for s in skipped)


def test_f04_enrolled_database_distinguishes_students_and_unknown_person(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #4 (Area F3, F4): Enrolled 3-student SFace DB matches held-out students and rejects unknown_person."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    engine = FaceEngine(_build_recognition_settings(), requested_backend="cpu")
    db = _build_sface_db_from_fixtures(
        engine, face_fixtures, identities=("student_a", "student_b", "student_c"), images_per_student=5
    )
    _face_db_save(isolated_workspace.database_path, db)
    reloaded_db = _face_db_load(isolated_workspace.database_path)

    for ident in ("student_a", "student_b", "student_c"):
        test_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths(ident)[5])
        assert test_bgr is not None
        emb = engine.extract_embedding(test_bgr)
        res = engine.match_embedding(emb, reloaded_db)
        assert res.is_match is True
        assert res.matched_key == ident

    unk_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("unknown_person")[0])
    assert unk_bgr is not None
    unk_res = engine.match_embedding(engine.extract_embedding(unk_bgr), reloaded_db)
    assert unk_res.is_match is False


# ===========================================================================
# Feature #5 — Stock Parameters Config Schema (`config.py`) | Area: F10 | 6 cases
# ===========================================================================


def test_f05_app_settings_defaults_valid_across_all_five_sections() -> None:
    """Feature #5 (Area F10): Default AppSettings passes validation and exposes all 5 contracted sections/fields."""
    AppSettings = _lazy_import("attendance_app.config", "AppSettings")
    validate_app_settings = _lazy_import("attendance_app.config", "validate_app_settings")

    cfg = AppSettings()
    assert validate_app_settings(cfg) == []

    expected_fields = {
        "recognition": (
            "backend_mode", "models_dir", "yunet_model_file", "sface_model_file",
            "detector_score_threshold", "detector_nms_threshold", "detector_top_k",
            "recognition_metric", "cosine_threshold", "l2_threshold",
            "probability_threshold", "min_enrollment_images",
            "face_input_width", "face_input_height",
        ),
        "camera": (
            "default_camera_source", "max_camera_probe_index", "camera_backend",
            "frame_width", "frame_height", "process_every_n_frames", "frame_poll_ms",
            "show_video_window", "attendance_window_title", "surveillance_window_title",
            "show_overlay", "overlay_font_scale", "overlay_thickness",
            "color_ontime_bgr", "color_late_bgr", "color_unknown_bgr",
        ),
        "schedule": (
            "schedule_file", "timer_presets", "schedule_poll_interval_sec",
            "countdown_refresh_ms", "mark_absent_on_finish",
        ),
        "paths": (
            "database_path", "contacts_path", "reports_dir", "charts_dir",
            "excel_prefix", "chart_prefix", "cleanup_temp_charts",
        ),
        "reporting_ui": (
            "window_geometry", "theme_bg", "font_family",
            "enable_binomial_analysis", "binomial_fallback_p",
            "chart_figsize_w", "chart_figsize_h", "enable_similarity_analysis",
        ),
    }
    for section, fields in expected_fields.items():
        sec_obj = getattr(cfg, section)
        for field_name in fields:
            assert hasattr(sec_obj, field_name), f"Missing {section}.{field_name}"


def test_f05_app_settings_save_and_load_roundtrip_all_sections(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #5 (Area F10): Custom stock parameters across all 5 sections save and reload faithfully."""
    AppSettings = _lazy_import("attendance_app.config", "AppSettings")
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    save_app_settings = _lazy_import("attendance_app.config", "save_app_settings")
    validate_app_settings = _lazy_import("attendance_app.config", "validate_app_settings")

    cfg = AppSettings()
    cfg.recognition.cosine_threshold = 0.42
    cfg.camera.process_every_n_frames = 3
    cfg.schedule.timer_presets = [5, 12, 25]
    cfg.paths.excel_prefix = "custom_davomat"
    cfg.reporting_ui.binomial_fallback_p = 0.75

    assert validate_app_settings(cfg) == []
    save_app_settings(isolated_workspace.app_settings_path, cfg)
    reloaded = load_app_settings(isolated_workspace.app_settings_path)

    assert reloaded.recognition.cosine_threshold == pytest.approx(0.42)
    assert reloaded.camera.process_every_n_frames == 3
    assert list(reloaded.schedule.timer_presets) == [5, 12, 25]
    assert reloaded.paths.excel_prefix == "custom_davomat"
    assert reloaded.reporting_ui.binomial_fallback_p == pytest.approx(0.75)


def test_f05_app_settings_loads_isolated_workspace_config(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #5 (Area F10): load_app_settings parses IsolatedWorkspace app_settings.json cleanly."""
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    validate_app_settings = _lazy_import("attendance_app.config", "validate_app_settings")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    assert validate_app_settings(cfg) == []
    assert cfg.paths.database_path == str(isolated_workspace.database_path)
    assert cfg.paths.contacts_path == str(isolated_workspace.contacts_path)


def test_f05_app_settings_atomic_utf8_write_with_unicode_values(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #5 (Area F10): save_app_settings writes atomic UTF-8 JSON with Unicode strings and no leftover .tmp files."""
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    save_app_settings = _lazy_import("attendance_app.config", "save_app_settings")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.attendance_window_title = "Davomat — O'zbekiston"
    cfg.paths.excel_prefix = "guruh_hisobot"
    save_app_settings(isolated_workspace.app_settings_path, cfg)

    raw_text = isolated_workspace.app_settings_path.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    assert parsed["camera"]["attendance_window_title"] == "Davomat — O'zbekiston"
    assert parsed["paths"]["excel_prefix"] == "guruh_hisobot"
    tmp_leftovers = list(isolated_workspace.root.glob("*.tmp*"))
    assert tmp_leftovers == []


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f05_app_settings_isolated_path_accepted_by_entrypoints(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
    backend_mode: str,
) -> None:
    """Feature #5 (Area F10): Both face.py and face_CUDA.py accept isolated settings_path without mutating repo root."""
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    save_app_settings = _lazy_import("attendance_app.config", "save_app_settings")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.recognition.cosine_threshold = 0.51
    save_app_settings(isolated_workspace.app_settings_path, cfg)

    root_app_cfg = REPO_ROOT / "app_settings.json"
    root_existed = root_app_cfg.exists()
    root_digest = hashlib.sha256(root_app_cfg.read_bytes()).hexdigest() if root_existed else None

    info = load_entrypoint(backend_mode)  # type: ignore[arg-type]
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(50)
    tk_driver.assert_no_errors()

    if not root_existed:
        assert not root_app_cfg.exists()
    else:
        assert hashlib.sha256(root_app_cfg.read_bytes()).hexdigest() == root_digest


# ===========================================================================
# Feature #6 — SMTP Settings Schema & Validation | Area: F9 | 5 cases
# ===========================================================================


@pytest.mark.parametrize("security_mode", ["none", "starttls", "ssl"])
def test_f06_smtp_settings_validates_all_security_modes(security_mode: str) -> None:
    """Feature #6 (Area F9): SmtpSettings validates none, starttls, and ssl security modes."""
    SmtpSettings = _lazy_import("attendance_app.config", "SmtpSettings")
    validate_smtp_settings = _lazy_import("attendance_app.config", "validate_smtp_settings")

    cfg = SmtpSettings(
        email="sender@example.test",
        smtp_server="127.0.0.1",
        smtp_port=2525,
        password="pw",
        security_mode=security_mode,
        timeout_seconds=5.0,
        sender_name="Sys",
        subject_template="Sub",
        body_template="Body",
        auto_send_after_attendance=False,
    )
    assert validate_smtp_settings(cfg) == []


def test_f06_smtp_settings_save_and_load_roundtrip_all_fields(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #6 (Area F9): save_smtp_settings and load_smtp_settings round-trip every field faithfully."""
    SmtpSettings = _lazy_import("attendance_app.config", "SmtpSettings")
    load_smtp_settings = _lazy_import("attendance_app.config", "load_smtp_settings")
    save_smtp_settings = _lazy_import("attendance_app.config", "save_smtp_settings")

    cfg = SmtpSettings(
        email="uzbek@example.edu",
        smtp_server="mail.example.edu",
        smtp_port=4650,
        password="secret-pw",
        security_mode="ssl",
        timeout_seconds=12.5,
        sender_name="O'quv Bo'limi",
        subject_template="Davomat — {date}",
        body_template="Assalomu alaykum, hisobot ilova qilindi.",
        auto_send_after_attendance=True,
    )
    save_smtp_settings(isolated_workspace.smtp_settings_path, cfg)
    reloaded = load_smtp_settings(isolated_workspace.smtp_settings_path)
    assert reloaded == cfg


def test_f06_smtp_settings_loads_isolated_workspace_defaults_cleanly(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #6 (Area F9): load_smtp_settings loads sanitized IsolatedWorkspace smtp_settings.json."""
    load_smtp_settings = _lazy_import("attendance_app.config", "load_smtp_settings")
    validate_smtp_settings = _lazy_import("attendance_app.config", "validate_smtp_settings")

    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    assert validate_smtp_settings(cfg) == []
    assert cfg.smtp_server == "127.0.0.1"
    assert cfg.email == "attendance@example.test"
    assert cfg.security_mode == "none"


# ===========================================================================
# Feature #7 — Contacts & Schedule UTF-8 Stores | Area: F6, F7 | 5 cases
# ===========================================================================


def test_f07_contacts_store_add_update_delete_crud_roundtrip(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F7): ContactsStore supports add, update, and delete persisted to UTF-8 JSON."""
    ContactsStore = _lazy_import("attendance_app.storage", "ContactsStore")
    store = ContactsStore(isolated_workspace.contacts_path)

    store.add_or_update("Ali Valiyev", "ali@example.edu")
    assert store.load()["Ali Valiyev"]["email"] == "ali@example.edu"

    store.add_or_update("Ali Valiyev", "ali.v@example.edu")
    assert ContactsStore(isolated_workspace.contacts_path).load()["Ali Valiyev"]["email"] == "ali.v@example.edu"

    store.delete("Ali Valiyev")
    assert "Ali Valiyev" not in ContactsStore(isolated_workspace.contacts_path).load()


def test_f07_contacts_store_colon_safe_and_unicode_names(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F7): ContactsStore preserves colons and Uzbek Unicode apostrophes in contact names."""
    ContactsStore = _lazy_import("attendance_app.storage", "ContactsStore")
    store = ContactsStore(isolated_workspace.contacts_path)

    store.add_or_update("Dekan: O'quv bo'limi", "dekan@tuit.uz")
    reloaded = ContactsStore(isolated_workspace.contacts_path).load()
    assert reloaded["Dekan: O'quv bo'limi"]["email"] == "dekan@tuit.uz"


def test_f07_schedule_store_validates_and_persists_active_week(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F6): ScheduleStore validates start <= late < end and persists full weekly schedule."""
    ScheduleStore = _lazy_import("attendance_app.storage", "ScheduleStore")
    data = {day: dict(times) for day, times in DEFAULT_SCHEDULE.items()}
    data["Monday"] = {"start": "08:30", "late": "08:30", "end": "10:00"}

    assert _validate_schedule(data, isolated_workspace.schedule_path) == []
    store = ScheduleStore(isolated_workspace.schedule_path)
    store.save(data)
    assert ScheduleStore(isolated_workspace.schedule_path).load() == data


def test_f07_schedule_store_accepts_explicit_off_day_00_00(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F6): ScheduleStore accepts explicit 00:00/00:00/00:00 off-day entries."""
    ScheduleStore = _lazy_import("attendance_app.storage", "ScheduleStore")
    assert _validate_schedule(DEFAULT_SCHEDULE, isolated_workspace.schedule_path) == []
    store = ScheduleStore(isolated_workspace.schedule_path)
    store.save(DEFAULT_SCHEDULE)
    reloaded = ScheduleStore(isolated_workspace.schedule_path).load()
    assert reloaded["Sunday"] == {"start": "00:00", "late": "00:00", "end": "00:00"}


def test_f07_stores_preserve_raw_utf8_json_encoding(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F6, F7): ContactsStore and ScheduleStore write valid UTF-8 JSON without escape corruption."""
    ContactsStore = _lazy_import("attendance_app.storage", "ContactsStore")
    ScheduleStore = _lazy_import("attendance_app.storage", "ScheduleStore")

    ContactsStore(isolated_workspace.contacts_path).add_or_update("G'olibjon Qodirov", "golib@example.uz")
    ScheduleStore(isolated_workspace.schedule_path).save(DEFAULT_SCHEDULE)

    contacts_raw = json.loads(isolated_workspace.contacts_path.read_text(encoding="utf-8"))
    schedule_raw = json.loads(isolated_workspace.schedule_path.read_text(encoding="utf-8"))
    assert contacts_raw["G'olibjon Qodirov"]["email"] == "golib@example.uz"
    assert schedule_raw["Monday"]["start"] == "09:00"


# ===========================================================================
# Feature #8 — Attendance Session State Machine | Area: F5 | 5 cases
# ===========================================================================


def test_f08_attendance_session_marks_ontime_kelgan() -> None:
    """Feature #8 (Area F5): AttendanceSession records on-time detection as 'Kelgan'."""
    session = _create_attendance_session(["student_a"], "09:00", "09:15", "10:00")
    now = dt.datetime(2026, 11, 30, 9, 5, 0)
    mr = _make_match_result("student_a", is_match=True)
    _mark_session_detection(session, "student_a", mr, now)

    records = session.get_records()
    assert "student_a" in records
    assert _extract_record_status(records["student_a"]) == "Kelgan"


def test_f08_attendance_session_marks_late_kech_qolgan() -> None:
    """Feature #8 (Area F5): AttendanceSession records detection after late cutoff as 'Kech qolgan'."""
    session = _create_attendance_session(["student_b"], "09:00", "09:15", "10:00")
    now = dt.datetime(2026, 11, 30, 9, 22, 0)
    mr = _make_match_result("student_b", is_match=True)
    _mark_session_detection(session, "student_b", mr, now)

    records = session.get_records()
    assert "student_b" in records
    assert _extract_record_status(records["student_b"]) == "Kech qolgan"


def test_f08_attendance_session_finalizes_unseen_students_as_absent_kelmagan() -> None:
    """Feature #8 (Area F5): finalize_absences marks unseen roster students as 'Kelmagan' while keeping seen statuses."""
    session = _create_attendance_session(["student_a", "student_b", "student_c"], "09:00", "09:15", "10:00")
    _mark_session_detection(session, "student_a", _make_match_result("student_a"), dt.datetime(2026, 11, 30, 9, 5))
    _mark_session_detection(session, "student_b", _make_match_result("student_b"), dt.datetime(2026, 11, 30, 9, 20))
    session.finalize_absences(dt.datetime(2026, 11, 30, 10, 0))

    records = session.get_records()
    assert _extract_record_status(records["student_a"]) == "Kelgan"
    assert _extract_record_status(records["student_b"]) == "Kech qolgan"
    assert _extract_record_status(records["student_c"]) == "Kelmagan"


def test_f08_attendance_session_records_unknown_nomalum_cleanly() -> None:
    """Feature #8 (Area F5): Unknown face detection ('Nomalum') does not corrupt enrolled student roster."""
    session = _create_attendance_session(["student_a"], "09:00", "09:15", "10:00")
    unk_mr = _make_match_result(None, display_name="Nomalum", is_match=False, probability=0.1, distance=1.4, raw_score=0.1)
    res = _mark_session_detection(session, None, unk_mr, dt.datetime(2026, 11, 30, 9, 10))

    records = session.get_records()
    if "student_a" in records:
        assert _extract_record_status(records["student_a"]) not in ("Kelgan", "Kech qolgan")
    if res is not None:
        if isinstance(res, dict):
            res_text = " ".join(str(v) for v in res.values()).lower()
        else:
            res_text = " ".join(
                str(getattr(res, a, "")) for a in ("status", "display_name", "name", "matched_key")
            ).lower() + " " + str(res).lower()
        assert "nomalum" in res_text or "unknown" in res_text
    session.finalize_absences(dt.datetime(2026, 11, 30, 10, 0))
    assert _extract_record_status(session.get_records()["student_a"]) == "Kelmagan"


def test_f08_attendance_session_preserves_first_ontime_status_and_resets_cleanly() -> None:
    """Feature #8 (Area F5): Re-detecting an on-time student during late window preserves 'Kelgan'; new session starts clean."""
    session1 = _create_attendance_session(["student_a"], "09:00", "09:15", "10:00")
    _mark_session_detection(session1, "student_a", _make_match_result("student_a"), dt.datetime(2026, 11, 30, 9, 5))
    _mark_session_detection(session1, "student_a", _make_match_result("student_a"), dt.datetime(2026, 11, 30, 9, 25))
    assert _extract_record_status(session1.get_records()["student_a"]) == "Kelgan"

    if hasattr(session1, "reset") and callable(session1.reset):
        session1.reset()
        recs = session1.get_records()
    else:
        session2 = _create_attendance_session(["student_a"], "09:00", "09:15", "10:00")
        recs = session2.get_records()
    assert recs == {} or (
        "student_a" in recs
        and recs["student_a"].get("recorded") is False
        and _extract_record_status(recs["student_a"]) == "Kutilmoqda"
    )


# ===========================================================================
# Feature #9 — Schedule Evaluator & Interruptible Waits | Area: F6 | 5 cases
# ===========================================================================


def test_f09_schedule_evaluator_detects_active_ontime_and_late_windows() -> None:
    """Feature #9 (Area F6): ScheduleEvaluator identifies active on-time and late windows accurately."""
    ScheduleEvaluator = _lazy_import("attendance_app.attendance", "ScheduleEvaluator")
    ev = ScheduleEvaluator()

    ontime_dec = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 11, 30, 9, 5)))
    late_dec = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 11, 30, 9, 20)))

    assert ontime_dec["is_active"] is True
    assert ontime_dec["is_late"] is False
    assert late_dec["is_active"] is True
    assert late_dec["is_late"] is True


def test_f09_schedule_evaluator_waiting_before_same_day_start() -> None:
    """Feature #9 (Area F6): ScheduleEvaluator returns waiting state with positive wait before Monday 09:00."""
    ScheduleEvaluator = _lazy_import("attendance_app.attendance", "ScheduleEvaluator")
    ev = ScheduleEvaluator()

    dec = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 11, 30, 8, 30)))
    assert dec["is_active"] is False
    if dec["wait_seconds"] is not None:
        assert 1700.0 <= dec["wait_seconds"] <= 1900.0
    if dec["next_start"] is not None and isinstance(dec["next_start"], dt.datetime):
        assert dec["next_start"].hour == 9 and dec["next_start"].minute == 0


def test_f09_schedule_evaluator_rollover_skips_sunday_off_day_to_monday() -> None:
    """Feature #9 (Area F6): ScheduleEvaluator skips Sunday 00:00 off-day and rolls over to Monday 09:00."""
    ScheduleEvaluator = _lazy_import("attendance_app.attendance", "ScheduleEvaluator")
    ev = ScheduleEvaluator()

    # 2026-12-05 is Saturday, 2026-12-06 is Sunday, 2026-12-07 is Monday
    sat_after = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 12, 5, 11, 0)))
    sun_noon = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 12, 6, 12, 0)))

    assert sat_after["is_active"] is False
    assert sun_noon["is_active"] is False
    if sat_after["wait_seconds"] is not None:
        assert sat_after["wait_seconds"] > 36 * 3600
    if sun_noon["wait_seconds"] is not None:
        assert 20 * 3600 <= sun_noon["wait_seconds"] <= 22 * 3600
    if sun_noon["next_start"] is not None and isinstance(sun_noon["next_start"], dt.datetime):
        assert sun_noon["next_start"].strftime("%A") == "Monday"


def test_f09_schedule_evaluator_handles_post_end_or_all_off_schedule() -> None:
    """Feature #9 (Area F6): ScheduleEvaluator handles all-00:00 schedule without errors or infinite loops."""
    ScheduleEvaluator = _lazy_import("attendance_app.attendance", "ScheduleEvaluator")
    ev = ScheduleEvaluator()

    all_off = {day: {"start": "00:00", "late": "00:00", "end": "00:00"} for day in DEFAULT_SCHEDULE}
    t0 = time.monotonic()
    dec = _interpret_schedule_decision(ev.evaluate(all_off, dt.datetime(2026, 11, 30, 12, 0)))
    elapsed = time.monotonic() - t0

    assert elapsed < 0.5
    assert dec["is_active"] is False


def test_f09_interruptible_wait_exits_promptly_on_stop_event(
    isolated_workspace: IsolatedWorkspace,
    mock_camera_factory: MockVideoCaptureFactory,
) -> None:
    """Feature #9 (Area F6): Interruptible wait via threading.Event exits promptly (<1s) when signaled."""
    _require_onnx_models_dir()
    attendance_mod = _lazy_import("attendance_app.attendance")
    stop_event = threading.Event()

    # Check if attendance module exposes a wait helper directly; otherwise exercise CameraSessionController with stop_event
    wait_fn = None
    for name in ("interruptible_wait", "wait_until", "wait_with_stop"):
        if hasattr(attendance_mod, name) and callable(getattr(attendance_mod, name)):
            wait_fn = getattr(attendance_mod, name)
            break

    if wait_fn is not None:
        t0 = time.monotonic()
        threading.Timer(0.05, stop_event.set).start()
        sig = inspect.signature(wait_fn)
        params = list(sig.parameters.keys())
        if len(params) >= 2:
            wait_fn(30.0, stop_event)
        else:
            wait_fn(stop_event)
        assert time.monotonic() - t0 < 1.0
    else:
        load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
        FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
        cfg = load_app_settings(isolated_workspace.app_settings_path)
        engine = FaceEngine(cfg.recognition, requested_backend="cpu")
        blank = np.full((480, 640, 3), 128, dtype=np.uint8)
        mock_camera_factory.register(0, lambda: MockVideoCapture([blank], opened=True, loop=True))
        threading.Timer(0.08, stop_event.set).start()
        t0 = time.monotonic()
        _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=0, stop_event=stop_event, max_wait_sec=2.0)
        assert time.monotonic() - t0 < 1.0


# ===========================================================================
# Feature #10 — Camera Capture & OpenCV Overlays | Area: F5 | 6 cases
# ===========================================================================


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f10_camera_controller_processes_webcam_stream_and_recognizes_faces(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    backend_mode: str,
) -> None:
    """Feature #10 (Area F5): CameraSessionController recognizes student_a/b, rejects unknown_person, and releases cap."""
    _require_onnx_models_dir()
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend=backend_mode)
    db = _build_sface_db_from_fixtures(engine, face_fixtures, identities=("student_a", "student_b"), images_per_student=5)

    frame_a = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]))  # type: ignore[arg-type]
    frame_b = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[5]))  # type: ignore[arg-type]
    frame_u = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("unknown_person")[0]))  # type: ignore[arg-type]

    cap = MockVideoCapture([frame_a, frame_b, frame_u], opened=True, loop=False)
    mock_camera_factory.register(0, cap)

    session = _create_attendance_session(
        ["student_a", "student_b"], "00:00", "23:58", "23:59", ref_date=dt.date.today()
    )
    out = _run_camera_controller_session(cfg, engine, db, mock_camera_factory, source=0, session=session)
    records = out["session"].get_records()
    assert "student_a" in records and _extract_record_status(records["student_a"]) in ("Kelgan", "Kech qolgan")
    assert "student_b" in records and _extract_record_status(records["student_b"]) in ("Kelgan", "Kech qolgan")
    assert cap.released is True


def test_f10_camera_controller_ip_url_avoids_cap_dshow(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
) -> None:
    """Feature #10 (Area F5): RTSP/HTTP IP camera URLs never pass cv2.CAP_DSHOW to VideoCapture."""
    _require_onnx_models_dir()
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.camera_backend = "dshow"
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")

    url = "rtsp://127.0.0.1:8554/stream"
    blank = face_fixtures.make_non_face_frame("blank")
    mock_camera_factory.register(url, MockVideoCapture([blank], opened=True, loop=False))

    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=url)
    assert any(src == url and api != cv2.CAP_DSHOW for src, api in mock_camera_factory.calls)


def test_f10_camera_controller_honors_process_every_n_frames(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #10 (Area F5): Setting process_every_n_frames=3 skips intermediate frames while still matching."""
    _require_onnx_models_dir()
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    db = _build_sface_db_from_fixtures(engine, face_fixtures, identities=("student_a",), images_per_student=5)
    frame_a = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]))  # type: ignore[arg-type]

    orig_detect = engine.detect_faces
    counts: list[int] = []

    for n_skip in (1, 3):
        call_count = 0

        def _counting_detect(img: np.ndarray, _orig=orig_detect) -> Any:
            nonlocal call_count
            call_count += 1
            return _orig(img)

        monkeypatch.setattr(engine, "detect_faces", _counting_detect)
        cfg.camera.process_every_n_frames = n_skip
        mock_camera_factory.register(0, MockVideoCapture([frame_a] * 6, opened=True, loop=False))
        session = _create_attendance_session(
            ["student_a"], "00:00", "23:58", "23:59", ref_date=dt.date.today()
        )
        _run_camera_controller_session(cfg, engine, db, mock_camera_factory, source=0, session=session)
        counts.append(call_count)
        assert "student_a" in session.get_records()

    assert counts[0] == 6
    assert counts[1] <= 2


def test_f10_camera_controller_draws_bgr_overlays_for_ontime_late_unknown(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #10 (Area F5): Annotated BGR frames contain configured BGR overlay colors for on-time, late, and unknown."""
    _require_onnx_models_dir()
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_overlay = True
    cfg.camera.show_video_window = True
    cfg.camera.color_ontime_bgr = [0, 255, 0]
    cfg.camera.color_late_bgr = [0, 255, 255]
    cfg.camera.color_unknown_bgr = [0, 0, 255]

    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    db = _build_sface_db_from_fixtures(engine, face_fixtures, identities=("student_a", "student_b"), images_per_student=5)
    frame_a = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]))  # type: ignore[arg-type]
    frame_b = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[5]))  # type: ignore[arg-type]
    frame_u = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("unknown_person")[0]))  # type: ignore[arg-type]

    # Run 1: on-time (student_a) + unknown (unknown_person)
    imshow_on: list[np.ndarray] = []
    monkeypatch.setattr(
        cv2,
        "imshow",
        lambda winname, mat: imshow_on.append(mat.copy()) if isinstance(mat, np.ndarray) else None,
    )
    mock_camera_factory.register(0, MockVideoCapture([frame_a, frame_u], opened=True, loop=False))
    sess_on = _create_attendance_session(
        ["student_a", "student_b"], "00:00", "23:58", "23:59", ref_date=dt.date.today()
    )
    out_on = _run_camera_controller_session(cfg, engine, db, mock_camera_factory, source=0, session=sess_on)

    frames_on = list(out_on["frames"]) + imshow_on
    assert len(frames_on) >= 1, "No annotated frames captured for on-time/unknown overlay check"
    has_green = any(bool(np.any(np.all(f == np.array([0, 255, 0], dtype=np.uint8), axis=-1))) for f in frames_on)
    has_red = any(bool(np.any(np.all(f == np.array([0, 0, 255], dtype=np.uint8), axis=-1))) for f in frames_on)
    assert has_green, "Expected on-time BGR (0, 255, 0) overlay pixels not found"
    assert has_red, "Expected unknown BGR (0, 0, 255) overlay pixels not found"

    # Run 2: late schedule window (student_b)
    now_dt = dt.datetime.now()
    late_hhmm = "00:01" if (now_dt.hour, now_dt.minute) >= (0, 2) else "00:00"
    imshow_late: list[np.ndarray] = []
    monkeypatch.setattr(
        cv2,
        "imshow",
        lambda winname, mat: imshow_late.append(mat.copy()) if isinstance(mat, np.ndarray) else None,
    )
    mock_camera_factory.register(0, MockVideoCapture([frame_b], opened=True, loop=False))
    sess_late = _create_attendance_session(
        ["student_a", "student_b"], "00:00", late_hhmm, "23:59", ref_date=dt.date.today()
    )
    out_late = _run_camera_controller_session(cfg, engine, db, mock_camera_factory, source=0, session=sess_late)

    frames_late = list(out_late["frames"]) + imshow_late
    assert len(frames_late) >= 1, "No annotated frames captured for late overlay check"
    has_yellow = any(bool(np.any(np.all(f == np.array([0, 255, 255], dtype=np.uint8), axis=-1))) for f in frames_late)
    assert has_yellow, "Expected late BGR (0, 255, 255) overlay pixels not found"


def test_f10_camera_controller_stops_cleanly_and_releases_capture(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
) -> None:
    """Feature #10 (Area F5): Looping camera stream exits cleanly (<2s) on stop_event and releases capture."""
    _require_onnx_models_dir()
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    blank = face_fixtures.make_non_face_frame("blank")
    cap = MockVideoCapture([blank], opened=True, loop=True)
    mock_camera_factory.register(0, cap)

    stop_event = threading.Event()
    threading.Timer(0.08, stop_event.set).start()
    t0 = time.monotonic()
    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=0, stop_event=stop_event, max_wait_sec=2.0)
    assert time.monotonic() - t0 < 2.0
    assert cap.released is True


# ===========================================================================
# Feature #11 — Excel, Binomial, Chart & Similarity Reporting | Area: F8 | 6 cases
# ===========================================================================


def _sample_attendance_records() -> dict[str, dict[str, Any]]:
    return {
        "student_a": {"name": "Ali", "surname": "Valiyev", "status": "Kelgan", "time": "09:05:00"},
        "student_b": {"name": "Vali", "surname": "Aliyev", "status": "Kech qolgan", "time": "09:20:00"},
        "student_c": {"name": "Hasan", "surname": "Husanov", "status": "Kelmagan", "time": ""},
    }


def _find_exported_file(artifacts: Any, directory: Path, suffix: str) -> Path:
    for attr in ("excel_path", "xlsx_path", "chart_path", "png_path", "report_path"):
        val = getattr(artifacts, attr, None)
        if val and str(val).lower().endswith(suffix) and Path(val).is_file():
            return Path(val)
    found = sorted(directory.glob(f"*{suffix}"))
    assert found, f"No *{suffix} file created in {directory}"
    return found[-1]


def test_f11_export_attendance_report_creates_3_sheet_xlsx_with_linechart(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #11 (Area F8): export_attendance_report creates 3-sheet .xlsx with Davomat, Ehtimollik Tahlili + LineChart, ChartData."""
    openpyxl = _lazy_import("openpyxl")
    ReportingUiSettings = _lazy_import("attendance_app.config", "ReportingUiSettings")
    export_attendance_report = _lazy_import("attendance_app.reporting", "export_attendance_report")

    settings = ReportingUiSettings(enable_binomial_analysis=True)
    artifacts = export_attendance_report(
        _sample_attendance_records(),
        str(isolated_workspace.reports_dir),
        "davomat",
        settings,
    )
    xlsx_path = _find_exported_file(artifacts, isolated_workspace.reports_dir, ".xlsx")
    wb = openpyxl.load_workbook(xlsx_path)
    assert wb.sheetnames == ["Davomat", "Ehtimollik Tahlili", "ChartData"]

    davomat_text = " ".join(
        str(cell.value)
        for row in wb["Davomat"].iter_rows()
        for cell in row
        if cell.value is not None
    )
    assert "Kelgan" in davomat_text
    assert "Kech qolgan" in davomat_text
    assert "Kelmagan" in davomat_text
    assert len(wb["Ehtimollik Tahlili"]._charts) >= 1


def test_f11_calculate_binomial_distribution_matches_scipy_pmf() -> None:
    """Feature #11 (Area F8): calculate_binomial_distribution matches scipy.stats.binom.pmf mathematically."""
    stats = _lazy_import("scipy.stats")
    calculate_binomial_distribution = _lazy_import("attendance_app.reporting", "calculate_binomial_distribution")

    records = {
        "s1": {"status": "Kelgan"},
        "s2": {"status": "Kelgan"},
        "s3": {"status": "Kech qolgan"},
        "s4": {"status": "Kelmagan"},
    }
    k_vals, probs, p_est, n_val = calculate_binomial_distribution(records, 0.8)
    assert list(k_vals) == [0, 1, 2, 3, 4]
    assert n_val == 4
    assert float(p_est) == pytest.approx(0.75)
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    for k, prob in zip(k_vals, probs):
        assert float(prob) == pytest.approx(float(stats.binom.pmf(k, n_val, p_est)), abs=1e-6)


def test_f11_export_attendance_report_writes_valid_png_chart(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #11 (Area F8): export_attendance_report produces a valid PNG chart image under Agg backend."""
    ReportingUiSettings = _lazy_import("attendance_app.config", "ReportingUiSettings")
    export_attendance_report = _lazy_import("attendance_app.reporting", "export_attendance_report")

    settings = ReportingUiSettings(enable_binomial_analysis=True)
    artifacts = export_attendance_report(
        _sample_attendance_records(),
        str(isolated_workspace.reports_dir),
        "davomat",
        settings,
    )
    png_path = _find_exported_file(artifacts, isolated_workspace.reports_dir, ".png")
    data = png_path.read_bytes()
    assert len(data) > 0
    assert data.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("metric", ["cosine", "l2"])
def test_f11_compute_pairwise_similarity_metrics(
    face_fixtures: FaceFixtureGenerator,
    metric: str,
) -> None:
    """Feature #11 (Area F8): compute_pairwise_similarity computes C(3,2)=3 pairs for cosine and l2."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    compute_pairwise_similarity = _lazy_import("attendance_app.reporting", "compute_pairwise_similarity")

    engine = FaceEngine(_build_recognition_settings(), requested_backend="cpu")
    db = _build_sface_db_from_fixtures(
        engine, face_fixtures, identities=("student_a", "student_b", "student_c"), images_per_student=3
    )
    pairs = compute_pairwise_similarity(db, metric=metric)
    assert len(pairs) == 3


def test_f11_export_attendance_report_honors_output_dir_and_prefix(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #11 (Area F8): export_attendance_report writes .xlsx inside output_dir with configured prefix."""
    ReportingUiSettings = _lazy_import("attendance_app.config", "ReportingUiSettings")
    export_attendance_report = _lazy_import("attendance_app.reporting", "export_attendance_report")

    artifacts = export_attendance_report(
        _sample_attendance_records(),
        str(isolated_workspace.reports_dir),
        "guruh_201",
        ReportingUiSettings(),
    )
    xlsx_path = _find_exported_file(artifacts, isolated_workspace.reports_dir, ".xlsx")
    assert xlsx_path.parent == isolated_workspace.reports_dir
    assert xlsx_path.name.startswith("guruh_201")


# ===========================================================================
# Feature #12 — SMTP Email Client (`mailer.py`) | Area: F9 | 6 cases
# ===========================================================================


@pytest.mark.parametrize("security_mode", ["none", "starttls", "ssl"])
def test_f12_send_attendance_email_security_modes(
    smtp_server_factory: Any,
    security_mode: str,
) -> None:
    """Feature #12 (Area F9): send_attendance_email delivers authenticated email over none, starttls, and ssl."""
    SmtpSettings = _lazy_import("attendance_app.config", "SmtpSettings")
    send_attendance_email = _lazy_import("attendance_app.mailer", "send_attendance_email")

    srv: LocalSmtpServer = smtp_server_factory(
        security_mode=security_mode,
        expected_credentials=("att@example.test", "pw123"),
    )
    cfg = SmtpSettings(
        email="att@example.test",
        smtp_server="127.0.0.1",
        smtp_port=srv.port,
        password="pw123",
        security_mode=security_mode,
        timeout_seconds=5.0,
        sender_name="Attendance System",
        subject_template="Sub",
        body_template="Body",
        auto_send_after_attendance=False,
    )
    send_attendance_email(cfg, "dean@example.test", subject="Test", body="Body")

    assert len(srv.messages) == 1
    cap = srv.messages[0]
    assert cap.tls_used is (security_mode in ("starttls", "ssl"))
    assert cap.auth_username == "att@example.test"
    assert cap.rcpt_to == ["dean@example.test"]


def test_f12_send_attendance_email_attaches_valid_xlsx_report(
    isolated_workspace: IsolatedWorkspace,
    smtp_server_factory: Any,
) -> None:
    """Feature #12 (Area F9): send_attendance_email attaches exported .xlsx intact over STARTTLS."""
    openpyxl = _lazy_import("openpyxl")
    ReportingUiSettings = _lazy_import("attendance_app.config", "ReportingUiSettings")
    SmtpSettings = _lazy_import("attendance_app.config", "SmtpSettings")
    export_attendance_report = _lazy_import("attendance_app.reporting", "export_attendance_report")
    send_attendance_email = _lazy_import("attendance_app.mailer", "send_attendance_email")

    artifacts = export_attendance_report(
        _sample_attendance_records(),
        str(isolated_workspace.reports_dir),
        "davomat",
        ReportingUiSettings(),
    )
    xlsx_path = _find_exported_file(artifacts, isolated_workspace.reports_dir, ".xlsx")

    srv: LocalSmtpServer = smtp_server_factory(
        security_mode="starttls",
        expected_credentials=("att@example.test", "pw123"),
    )
    cfg = SmtpSettings(
        email="att@example.test",
        smtp_server="127.0.0.1",
        smtp_port=srv.port,
        password="pw123",
        security_mode="starttls",
        timeout_seconds=5.0,
        sender_name="Attendance",
        subject_template="Hisobot",
        body_template="Ilova",
        auto_send_after_attendance=False,
    )
    send_attendance_email(cfg, "dean@example.test", attachment_path=str(xlsx_path))

    assert len(srv.messages) == 1
    cap = srv.messages[0]
    assert len(cap.attachments) == 1
    assert cap.attachments[0].filename == xlsx_path.name
    assert cap.attachments[0].data == xlsx_path.read_bytes()
    wb = openpyxl.load_workbook(io.BytesIO(cap.attachments[0].data))
    assert "Davomat" in wb.sheetnames


def test_f12_send_attendance_email_applies_default_templates_when_omitted(
    local_smtp_server: LocalSmtpServer,
) -> None:
    """Feature #12 (Area F9): send_attendance_email applies SmtpSettings subject_template, body_template, and sender_name."""
    SmtpSettings = _lazy_import("attendance_app.config", "SmtpSettings")
    send_attendance_email = _lazy_import("attendance_app.mailer", "send_attendance_email")

    cfg = SmtpSettings(
        email="att@example.test",
        smtp_server="127.0.0.1",
        smtp_port=local_smtp_server.port,
        password="pw",
        security_mode="none",
        timeout_seconds=5.0,
        sender_name="TUIT Davomat",
        subject_template="Kunlik Davomat Hisoboti",
        body_template="Bugungi davomat ilova qilindi.",
        auto_send_after_attendance=False,
    )
    send_attendance_email(cfg, "dean@example.test", subject=None, body=None)

    assert len(local_smtp_server.messages) == 1
    cap = local_smtp_server.messages[0]
    assert "Kunlik Davomat Hisoboti" in cap.subject
    assert "Bugungi davomat ilova qilindi." in cap.text_body
    assert "TUIT Davomat" in cap.sender or "att@example.test" in cap.sender


def test_f12_send_attendance_email_preserves_utf8_and_custom_timeout(
    local_smtp_server: LocalSmtpServer,
) -> None:
    """Feature #12 (Area F9): send_attendance_email preserves Uzbek UTF-8 subject/body with configured timeout."""
    SmtpSettings = _lazy_import("attendance_app.config", "SmtpSettings")
    send_attendance_email = _lazy_import("attendance_app.mailer", "send_attendance_email")

    cfg = SmtpSettings(
        email="att@example.test",
        smtp_server="127.0.0.1",
        smtp_port=local_smtp_server.port,
        password="pw",
        security_mode="none",
        timeout_seconds=5.0,
        sender_name="Attendance",
        subject_template="Default",
        body_template="Default",
        auto_send_after_attendance=False,
    )
    send_attendance_email(
        cfg,
        "dean@example.test",
        subject="Davomat — O'zbekiston",
        body="G'oliblar ro'yxati",
    )
    assert len(local_smtp_server.messages) == 1
    cap = local_smtp_server.messages[0]
    assert "Davomat — O'zbekiston" in cap.subject
    assert "G'oliblar ro'yxati" in cap.text_body


# ===========================================================================
# Feature #13 — Thread-Safe Tkinter App Shell (`ui.py`) | Area: F11 | 6 cases
# ===========================================================================


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f13_create_app_initializes_headless_cleanly(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
    backend_mode: str,
) -> None:
    """Feature #13 (Area F11): create_app boots cleanly on HeadlessTkDriver for CPU and CUDA entrypoints."""
    info = load_entrypoint(backend_mode)  # type: ignore[arg-type]
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    assert app is not None
    tk_driver.pump(100)
    assert len(tk_driver.walk_widgets()) > 1
    tk_driver.assert_no_errors()


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f13_ui_marshals_background_camera_updates_via_queue(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    tk_driver: HeadlessTkDriver,
    backend_mode: str,
) -> None:
    """Feature #13 (Area F11): Background camera thread updates marshal cleanly to Tk main thread via queue/after."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    cfg = load_app_settings(isolated_workspace.app_settings_path)
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    db = _build_sface_db_from_fixtures(engine, face_fixtures, identities=("student_a",), images_per_student=5)
    isolated_workspace.write_sface_db(db)

    frame_a = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]))  # type: ignore[arg-type]
    mock_camera_factory.register(0, lambda: MockVideoCapture([frame_a] * 3, opened=True, loop=False))

    info = load_entrypoint(backend_mode)  # type: ignore[arg-type]
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(50)

    # Start attendance via button or method; fail if neither exists
    try:
        _click_button_any(tk_driver, ("davomatni boshlash", "boshlash", "start"))
    except LookupError:
        if hasattr(app, "start_attendance") and callable(app.start_attendance):
            app.start_attendance()
        else:
            pytest.fail("Neither Start Attendance button nor app.start_attendance() was found")

    assert tk_driver.pump_until(lambda: len(mock_camera_factory.calls) >= 1, timeout=2.0), (
        "Background camera capture was never opened after starting attendance"
    )
    tk_driver.pump(150)

    if hasattr(app, "stop_attendance") and callable(app.stop_attendance):
        app.stop_attendance()
    else:
        try:
            _click_button_any(tk_driver, ("to'xtat", "stop"))
        except LookupError:
            pytest.fail("Neither app.stop_attendance() nor Stop button was found")
    tk_driver.pump(50)
    tk_driver.assert_no_errors()


def test_f13_stop_attendance_is_idempotent(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #13 (Area F11): Calling stop_attendance repeatedly when idle is safe and idempotent."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    if hasattr(app, "stop_attendance") and callable(app.stop_attendance):
        app.stop_attendance()
        app.stop_attendance()
    else:
        btn = _find_button_any(tk_driver, ("to'xtat", "stop"))
        btn.invoke()
        btn.invoke()
    tk_driver.pump(30)
    tk_driver.assert_no_errors()


def test_f13_wm_delete_window_cancels_after_callbacks_cleanly(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #13 (Area F11): WM_DELETE_WINDOW protocol handler cleans up without callback exceptions."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(50)

    handler = tk_driver.root.protocol("WM_DELETE_WINDOW")
    if handler:
        tk_driver.root.tk.call(handler)
    elif hasattr(app, "on_close") and callable(app.on_close):
        app.on_close()
    tk_driver.assert_no_errors()


# ===========================================================================
# Feature #14 — Core UI Screens & Bug Fixes (`ui.py`) | Area: F11 | 5 cases
# ===========================================================================


def test_f14_timer_option_menu_preserves_5_and_switches_presets(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #14 (Area F11): Timer OptionMenu preserves '5' alongside '10', '15', '30' and selects '5' properly."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(50)

    option_menus = [w for w in tk_driver.walk_widgets() if isinstance(w, (tk.OptionMenu, ttk.OptionMenu))]
    assert option_menus, "No OptionMenu found for timer presets"

    target_om = None
    for om in option_menus:
        menu = om["menu"]
        end_idx = menu.index("end")
        if end_idx is None:
            continue
        labels = [str(menu.entrycget(i, "label")) for i in range(end_idx + 1)]
        if "5" in labels and "15" in labels:
            target_om = om
            break
    assert target_om is not None, "Timer OptionMenu with '5' and '15' presets not found"

    tk_driver.select_option_menu(target_om, "15")
    tk_driver.select_option_menu(target_om, "5")
    assert str(target_om.cget("text")) == "5"
    tk_driver.assert_no_errors()


def test_f14_toggle_mode_input_switches_camera_or_schedule_modes(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #14 (Area F11): toggle_mode_input / mode switch toggles input controls cleanly without Tcl errors."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(50)

    if hasattr(app, "toggle_mode_input") and callable(app.toggle_mode_input):
        app.toggle_mode_input()
        tk_driver.pump(30)
        app.toggle_mode_input()
        tk_driver.pump(30)
    else:
        radios = [w for w in tk_driver.walk_widgets() if isinstance(w, (tk.Radiobutton, ttk.Radiobutton))]
        assert radios, "Neither toggle_mode_input nor mode Radiobutton found"
        for rb in radios[:2]:
            rb.invoke()
            tk_driver.pump(20)
    tk_driver.assert_no_errors()


def test_f14_contacts_screen_adds_colon_safe_utf8_contact(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #14 (Area F11): Contacts screen adds colon-containing UTF-8 contact and persists to contacts.json."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(tk_driver, ("kontakt", "contact"))
    name_entry = _find_labeled_input(tk_driver, ("ism", "nom", "name"))
    email_entry = _find_labeled_input(tk_driver, ("email", "pochta", "e-mail"))
    if name_entry is None or email_entry is None:
        entries = _find_mapped_entries(tk_driver)
        assert len(entries) >= 2
        name_entry, email_entry = entries[0], entries[1]

    _set_input_value(tk_driver, name_entry, "Kafedra: AI")
    _set_input_value(tk_driver, email_entry, "ai@example.edu")
    _click_button_any(tk_driver, ("qo'shish", "saqlash", "add", "save"))
    tk_driver.pump(30)

    saved = isolated_workspace.read_json(isolated_workspace.contacts_path)
    assert "Kafedra: AI" in saved
    assert saved["Kafedra: AI"]["email"] == "ai@example.edu"
    tk_driver.assert_no_errors()


def test_f14_schedule_screen_scrollable_form_loads_and_saves_days(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #14 (Area F11): Schedule screen renders scrollable 7-day form and saves valid updates."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(tk_driver, ("jadval", "schedule"))
    widgets = tk_driver.walk_widgets()
    has_scroll = any(isinstance(w, (tk.Canvas, tk.Scrollbar, ttk.Scrollbar)) for w in widgets)
    entries = _find_mapped_entries(tk_driver)
    assert has_scroll and len(entries) >= 7

    # Update Monday's start or end entry safely, then save
    _set_input_value(tk_driver, entries[0], "09:05")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(30)

    saved_sched = isolated_workspace.read_json(isolated_workspace.schedule_path)
    assert isinstance(saved_sched, dict) and "Monday" in saved_sched
    assert any(
        isinstance(day_vals, dict) and "09:05" in day_vals.values()
        for day_vals in saved_sched.values()
    ), f"Updated time '09:05' was not persisted in {saved_sched!r}"
    tk_driver.assert_no_errors()


def test_f14_enrollment_summary_and_similarity_views_open_without_errors(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #14 (Area F11): Enrollment, Summary/Plots, and Similarity screens open cleanly under Agg."""
    _require_onnx_models_dir()
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    cfg = load_app_settings(isolated_workspace.app_settings_path)
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    db = _build_sface_db_from_fixtures(engine, face_fixtures, identities=("student_a", "student_b"), images_per_student=5)
    isolated_workspace.write_sface_db(db)

    tk_driver.filedialog_answers["askopenfilenames"] = tuple(
        str(p) for p in face_fixtures.get_identity_paths("student_c")[:5]
    )

    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    for screen_name, screen_kws in (
        ("Enrollment", ("ro'yxat", "roʻyxat", "qo'shish", "qoʻshish", "talaba", "yangi", "enroll")),
        ("Summary", ("hisobot", "xulosa", "tahlil", "grafik", "statistika", "summary", "report")),
        ("Similarity", ("o'xshash", "oʻxshash", "oxshash", "solishtir", "similarity")),
    ):
        assert _open_screen_by_keywords(tk_driver, screen_kws), f"Failed to open {screen_name} screen"
        tk_driver.pump(40)
    tk_driver.assert_no_errors()


# ===========================================================================
# Feature #15 — In-App SMTP Configuration UI | Area: F9 | 5 cases
# ===========================================================================


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f15_smtp_settings_ui_opens_and_displays_saved_values(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
    backend_mode: str,
) -> None:
    """Feature #15 (Area F9): SMTP Sozlamalari opens on CPU and CUDA and displays saved host/port/email."""
    info = load_entrypoint(backend_mode)  # type: ignore[arg-type]
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(tk_driver, ("smtp",))
    entry_vals = [e.get() for e in tk_driver.find_entries(include_combobox=True)]
    assert "127.0.0.1" in entry_vals
    assert "2525" in entry_vals
    assert "attendance@example.test" in entry_vals
    tk_driver.assert_no_errors()


def test_f15_smtp_settings_ui_edit_save_and_reload_across_restart(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #15 (Area F9): Editing and saving SMTP settings in UI persists to disk and reloads across restart."""
    load_smtp_settings = _lazy_import("attendance_app.config", "load_smtp_settings")
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(tk_driver, ("smtp",))
    host_w = _find_labeled_input(tk_driver, ("server", "host"))
    port_w = _find_labeled_input(tk_driver, ("port",))
    email_w = _find_labeled_input(tk_driver, ("email", "pochta"))
    pw_w = _find_labeled_input(tk_driver, ("parol", "password"))
    sec_w = _find_labeled_input(tk_driver, ("xavfsizlik", "security", "tls", "ssl"), widget_types=(ttk.Combobox, tk.Entry, ttk.Entry))
    assert host_w and port_w and email_w and pw_w

    _set_input_value(tk_driver, host_w, "127.0.0.1")
    _set_input_value(tk_driver, port_w, "2587")
    _set_input_value(tk_driver, email_w, "ui-sender@example.test")
    _set_input_value(tk_driver, pw_w, "ui-secret")
    if sec_w is not None:
        _set_input_value(tk_driver, sec_w, "starttls")

    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(30)

    saved = load_smtp_settings(isolated_workspace.smtp_settings_path)
    assert saved.smtp_port == 2587
    assert saved.email == "ui-sender@example.test"

    # Restart app in a fresh driver to verify disk reload into UI
    with HeadlessTkDriver() as drv2:
        assert drv2.root is not None
        _create_app_for_test(info, drv2.root, isolated_workspace)
        drv2.pump(40)
        assert _open_screen_by_keywords(drv2, ("smtp",))
        vals2 = [e.get() for e in drv2.find_entries(include_combobox=True)]
        assert "2587" in vals2
        assert "ui-sender@example.test" in vals2


def test_f15_smtp_settings_ui_password_mask_toggle(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #15 (Area F9): SMTP password entry is masked by default and toggles visibility cleanly."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("smtp",))

    pw_w = _find_labeled_input(tk_driver, ("parol", "password"))
    if pw_w is None:
        masked = [e for e in _find_mapped_entries(tk_driver) if str(e.cget("show")) != ""]
        assert masked
        pw_w = masked[0]
    assert str(pw_w.cget("show")) != ""

    toggle_w = None
    for w in tk_driver.walk_widgets():
        if isinstance(w, (tk.Button, ttk.Button, tk.Checkbutton, ttk.Checkbutton)):
            txt = _widget_text(w).lower()
            if any(k in txt for k in ("ko'rsat", "yashir", "show", "hide", "parol")):
                toggle_w = w
                break
    assert toggle_w is not None, "Password mask toggle button/checkbutton not found"
    toggle_w.invoke()
    tk_driver.pump(20)
    assert str(pw_w.cget("show")) == ""
    toggle_w.invoke()
    tk_driver.pump(20)
    assert str(pw_w.cget("show")) != ""
    tk_driver.assert_no_errors()


def test_f15_smtp_settings_ui_drives_live_smtp_server_delivery(
    isolated_workspace: IsolatedWorkspace,
    smtp_server_factory: Any,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #15 (Area F9): SMTP settings configured via UI drive authenticated STARTTLS LocalSmtpServer delivery."""
    load_smtp_settings = _lazy_import("attendance_app.config", "load_smtp_settings")
    send_attendance_email = _lazy_import("attendance_app.mailer", "send_attendance_email")

    srv: LocalSmtpServer = smtp_server_factory(
        security_mode="starttls",
        expected_credentials=("ui@example.test", "pass123"),
    )
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("smtp",))

    _set_input_value(tk_driver, _find_labeled_input(tk_driver, ("server", "host")), "127.0.0.1")  # type: ignore[arg-type]
    _set_input_value(tk_driver, _find_labeled_input(tk_driver, ("port",)), str(srv.port))  # type: ignore[arg-type]
    _set_input_value(tk_driver, _find_labeled_input(tk_driver, ("email", "pochta")), "ui@example.test")  # type: ignore[arg-type]
    _set_input_value(tk_driver, _find_labeled_input(tk_driver, ("parol", "password")), "pass123")  # type: ignore[arg-type]
    sec_w = _find_labeled_input(tk_driver, ("xavfsizlik", "security", "tls", "ssl"), widget_types=(ttk.Combobox, tk.Entry, ttk.Entry))
    if sec_w is not None:
        _set_input_value(tk_driver, sec_w, "starttls")

    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(30)

    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    send_attendance_email(cfg, "dean@example.test", subject="UI Live", body="Delivered")
    assert len(srv.messages) == 1
    assert srv.messages[0].tls_used is True


# ===========================================================================
# Feature #16 — In-App Stock Parameters UI | Area: F10 | 5 cases
# ===========================================================================


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f16_stock_settings_ui_displays_all_sections(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
    backend_mode: str,
) -> None:
    """Feature #16 (Area F10): Tizim Sozlamalari opens on CPU and CUDA and displays all stock parameter sections."""
    info = load_entrypoint(backend_mode)  # type: ignore[arg-type]
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))
    notebooks = [w for w in tk_driver.walk_widgets() if isinstance(w, ttk.Notebook)]
    all_labels = " ".join(_widget_text(w).lower() for w in tk_driver.walk_widgets())
    if notebooks:
        tab_texts = " ".join(str(notebooks[0].tab(tid, "text")).lower() for tid in notebooks[0].tabs())
        assert len(notebooks[0].tabs()) >= 3 or len(tab_texts) > 0
    assert any(k in all_labels for k in ("cosine", "tanib", "kamera", "camera", "jadval", "schedule", "yo'l", "path"))
    tk_driver.assert_no_errors()


def test_f16_stock_settings_ui_edit_save_and_reload_across_restart(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #16 (Area F10): Editing stock parameters in Tizim Sozlamalari persists and reloads across restart."""
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    cos_w = _find_labeled_input(tk_driver, ("cosine", "kosinus"))
    pfx_w = _find_labeled_input(tk_driver, ("excel_prefix", "excel prefiks", "prefiks", "prefix"))
    assert cos_w is not None
    _set_input_value(tk_driver, cos_w, "0.44")
    if pfx_w is not None:
        _set_input_value(tk_driver, pfx_w, "ui_hisobot")

    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(30)

    saved = load_app_settings(isolated_workspace.app_settings_path)
    assert saved.recognition.cosine_threshold == pytest.approx(0.44)
    if pfx_w is not None:
        assert saved.paths.excel_prefix == "ui_hisobot"

    with HeadlessTkDriver() as drv2:
        assert drv2.root is not None
        _create_app_for_test(info, drv2.root, isolated_workspace)
        drv2.pump(40)
        assert _open_screen_by_keywords(drv2, ("tizim", "stock", "sozlama", "param"))
        vals2 = [e.get() for e in drv2.find_entries(include_combobox=True)]
        assert "0.44" in vals2


def test_f16_stock_settings_ui_reset_to_defaults_restores_stock_values(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #16 (Area F10): Reset-to-Defaults in Tizim Sozlamalari restores AppSettings stock defaults."""
    AppSettings = _lazy_import("attendance_app.config", "AppSettings")
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    save_app_settings = _lazy_import("attendance_app.config", "save_app_settings")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.recognition.cosine_threshold = 0.55
    save_app_settings(isolated_workspace.app_settings_path, cfg)

    tk_driver.messagebox_answers["askyesno"] = True
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    _click_button_any(tk_driver, ("tiklash", "standart", "default", "reset"))
    tk_driver.pump(30)

    restored = load_app_settings(isolated_workspace.app_settings_path)
    assert restored.recognition.cosine_threshold == pytest.approx(AppSettings().recognition.cosine_threshold)
    tk_driver.assert_no_errors()


def test_f16_stock_settings_ui_threshold_edit_controls_runtime_matching(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    tk_driver: HeadlessTkDriver,
) -> None:
    """Feature #16 (Area F10): cosine_threshold edited in UI measurably controls FaceEngine match acceptance."""
    _require_onnx_models_dir()
    load_app_settings = _lazy_import("attendance_app.config", "load_app_settings")
    FaceEngine = _lazy_import("attendance_app.recognition", "FaceEngine")

    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    cos_w = _find_labeled_input(tk_driver, ("cosine", "kosinus"))
    assert cos_w is not None

    # First set strict 0.99 -> intra-student different transform image fails match
    _set_input_value(tk_driver, cos_w, "0.99")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(25)

    cfg_strict = load_app_settings(isolated_workspace.app_settings_path)
    eng_strict = FaceEngine(cfg_strict.recognition, requested_backend="cpu")
    db = _build_sface_db_from_fixtures(eng_strict, face_fixtures, identities=("student_a",), images_per_student=1)
    q_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    assert q_bgr is not None
    q_emb = eng_strict.extract_embedding(q_bgr)
    assert eng_strict.match_embedding(q_emb, db).is_match is False

    # Relax to 0.36 -> same query matches student_a
    _set_input_value(tk_driver, cos_w, "0.36")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(25)
    cfg_relaxed = load_app_settings(isolated_workspace.app_settings_path)
    eng_relaxed = FaceEngine(cfg_relaxed.recognition, requested_backend="cpu")
    assert eng_relaxed.match_embedding(q_emb, db).is_match is True


# ===========================================================================
# Feature #17 — Separate Entrypoints & Clean Defaults | Area: F2 | 7 cases
# ===========================================================================


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f17_entrypoint_clean_import_and_exports_contract(backend_mode: str) -> None:
    """Feature #17 (Area F2): Entrypoints expose BACKEND_MODE, create_app, main without creating Tk() on import."""
    info = load_entrypoint(backend_mode, reload_module=True)  # type: ignore[arg-type]
    assert info.import_error is None
    assert info.is_modernized is True
    assert info.backend_mode == backend_mode
    assert callable(info.create_app)
    assert callable(info.main)
    assert getattr(tk, "_default_root", None) is None


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f17_entrypoint_create_app_uses_expected_backend_mode(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
    backend_mode: str,
) -> None:
    """Feature #17 (Area F2): create_app initializes AttendanceApp with expected backend mode on CPU and CUDA."""
    info = load_entrypoint(backend_mode)  # type: ignore[arg-type]
    assert info.import_error is None
    assert info.backend_mode == backend_mode
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    assert app is not None
    tk_driver.pump(50)

    observed_modes: list[str] = []
    for attr in ("backend_mode", "requested_backend"):
        val = getattr(app, attr, None)
        if isinstance(val, str):
            observed_modes.append(val.lower())
    for eng_attr in ("face_engine", "engine"):
        eng = getattr(app, eng_attr, None)
        if eng is not None:
            for e_attr in ("requested_backend", "backend_mode"):
                val = getattr(eng, e_attr, None)
                if isinstance(val, str):
                    observed_modes.append(val.lower())
            active = getattr(eng, "active_backend", None)
            if active is not None:
                assert active in ("cpu", "cuda")
    settings_obj = getattr(app, "settings", getattr(app, "app_settings", None))
    if settings_obj is not None and hasattr(settings_obj, "recognition"):
        bm = getattr(settings_obj.recognition, "backend_mode", None)
        if isinstance(bm, str):
            observed_modes.append(bm.lower())

    assert observed_modes, (
        "Created app exposes no public backend_mode/requested_backend/face_engine/settings attribute"
    )
    assert backend_mode in observed_modes, (
        f"Expected {backend_mode!r} to be wired into app, got {observed_modes!r}"
    )
    tk_driver.assert_no_errors()


@pytest.mark.parametrize("backend_mode", ["cpu", "cuda"])
def test_f17_entrypoint_main_runs_and_returns_zero(
    isolated_workspace: IsolatedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    backend_mode: str,
) -> None:
    """Feature #17 (Area F2): main() launches, runs cleanly in isolated CWD without touching root configs, and returns 0."""
    root_smtp = REPO_ROOT / "smtp_settings.json"
    digest_before = hashlib.sha256(root_smtp.read_bytes()).hexdigest() if root_smtp.is_file() else None

    monkeypatch.chdir(isolated_workspace.root)
    monkeypatch.setattr(
        tk.Tk,
        "mainloop",
        lambda self, n=0: (self.withdraw(), self.update(), self.destroy() if self.winfo_exists() else None),
    )

    info = load_entrypoint(backend_mode)  # type: ignore[arg-type]
    assert info.import_error is None and callable(info.main)
    with HeadlessTkDriver():
        rc = info.main()
    assert rc == 0

    if digest_before is not None:
        assert hashlib.sha256(root_smtp.read_bytes()).hexdigest() == digest_before


def test_f17_repo_default_smtp_settings_sanitized_and_readme_updated() -> None:
    """Feature #17 (Area F2): Repo smtp_settings.json has no real credentials and README.md documents both entrypoints."""
    smtp_path = REPO_ROOT / "smtp_settings.json"
    assert smtp_path.is_file()
    smtp_data = json.loads(smtp_path.read_text(encoding="utf-8"))
    pw = str(smtp_data.get("password", ""))
    assert pw == "" or "your_" in pw.lower() or "placeholder" in pw.lower() or "example" in pw.lower()
    assert "bekfurr" not in json.dumps(smtp_data).lower()

    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    assert "face.py" in readme_text
    assert "face_CUDA.py" in readme_text
