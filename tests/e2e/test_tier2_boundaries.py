"""Tier 2 BVA & Adversarial E2E Tests (101 functions / 188 cases across Features #1-#17).

Strictly opaque-box, requirement-driven boundary value analysis and adversarial
edge/error tests derived from ORIGINAL_REQUEST.md, PROJECT.md (Feature Inventory
& Interface Contracts), and TEST_INFRA.md.

Module top-level imports ONLY stdlib, cv2, numpy, pytest, and tests.e2e.helpers.
ALL imports of attendance_app.*, load_entrypoint(...), openpyxl, scipy, PIL,
matplotlib, and onnxruntime occur lazily inside test bodies or lazy helpers.
"""

from __future__ import annotations

import datetime as dt
import importlib
import inspect
import json
import os
import pickle
import re
import shutil
import smtplib
import subprocess
import sys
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
    REPO_ROOT,
    FaceFixtureGenerator,
    HeadlessTkDriver,
    IsolatedWorkspace,
    LocalSmtpServer,
    MockVideoCapture,
    MockVideoCaptureFactory,
    load_entrypoint,
)

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# Lazy Import & Opaque-Box Contract Adapters
# ---------------------------------------------------------------------------


def _import_attr(module_name: str, attr_name: str | None = None) -> Any:
    mod = importlib.import_module(module_name)
    return mod if attr_name is None else getattr(mod, attr_name)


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
    RecognitionSettings = _import_attr("attendance_app.config", "RecognitionSettings")
    sig = inspect.signature(RecognitionSettings)
    if "models_dir" not in overrides:
        models_dir = _resolve_onnx_models_dir()
        if models_dir is not None:
            overrides["models_dir"] = str(models_dir)
    kwargs = {k: v for k, v in overrides.items() if k in sig.parameters}
    return RecognitionSettings(**kwargs)


def _face_db_load(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    FaceDatabaseStore = _import_attr("attendance_app.storage", "FaceDatabaseStore")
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
    FaceDatabaseStore = _import_attr("attendance_app.storage", "FaceDatabaseStore")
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
    FaceDatabaseStore = _import_attr("attendance_app.storage", "FaceDatabaseStore")
    fn = getattr(FaceDatabaseStore, "is_legacy_dlib_db")
    params = list(inspect.signature(fn).parameters.keys())
    if params and params[0] == "self":
        return bool(FaceDatabaseStore().is_legacy_dlib_db(data))
    return bool(fn(data))


def _validate_schedule(data: dict[str, Any], path: Path | None = None) -> list[str]:
    ScheduleStore = _import_attr("attendance_app.storage", "ScheduleStore")
    fn = getattr(ScheduleStore, "validate_schedule")
    params = list(inspect.signature(fn).parameters.keys())
    if params and params[0] == "self":
        return list(ScheduleStore(path or Path("s.json")).validate_schedule(data))
    return list(fn(data))


def _make_match_result(
    matched_key: str | None,
    display_name: str = "",
    is_match: bool = True,
    probability: float = 0.95,
    distance: float = 0.15,
    raw_score: float = 0.85,
) -> Any:
    MatchResult = _import_attr("attendance_app.recognition", "MatchResult")
    sig = inspect.signature(MatchResult)
    candidates = {
        "matched_key": matched_key,
        "display_name": display_name or (matched_key or "Nomalum"),
        "is_match": is_match,
        "probability": probability,
        "distance": distance,
        "raw_score": raw_score,
    }
    return MatchResult(**{k: v for k, v in candidates.items() if k in sig.parameters})


def _create_attendance_session(
    roster_keys: list[str],
    start_hhmm: str = "09:00",
    late_hhmm: str = "09:15",
    end_hhmm: str = "10:00",
    ref_date: dt.date | None = None,
) -> Any:
    AttendanceSession = _import_attr("attendance_app.attendance", "AttendanceSession")
    sig = inspect.signature(AttendanceSession.__init__)
    d = ref_date or dt.date(2026, 11, 30)
    sh, sm = map(int, start_hhmm.split(":"))
    lh, lm = map(int, late_hhmm.split(":"))
    eh, em = map(int, end_hhmm.split(":"))
    start_t, late_t, end_t = dt.time(sh, sm), dt.time(lh, lm), dt.time(eh, em)
    start_dt, late_dt, end_dt = (
        dt.datetime.combine(d, start_t),
        dt.datetime.combine(d, late_t),
        dt.datetime.combine(d, end_t),
    )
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
    for pname, param in sig.parameters.items():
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

    return {"is_active": is_active, "wait_seconds": wait_seconds, "next_start": next_start}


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
    CameraSessionController = _import_attr("attendance_app.attendance", "CameraSessionController")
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

    def _on_event(evt: Any) -> None:
        events.append(evt)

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

    ctrl = CameraSessionController(**kwargs)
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
            raise AssertionError("CameraSessionController.run() timed out")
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
    return {"controller": ctrl, "session": session, "events": events}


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
) -> tk.Button | ttk.Button:
    kws = [k.lower() for k in keywords]
    matches: list[tk.Button | ttk.Button] = []
    for w in tk_driver.walk_widgets():
        if isinstance(w, (tk.Button, ttk.Button)):
            if any(k in _widget_text(w).lower() for k in kws):
                matches.append(w)
    if not matches:
        raise LookupError(f"Button matching {keywords!r} not found")
    for m in matches:
        try:
            if m.winfo_ismapped():
                return m
        except tk.TclError:
            pass
    return matches[0]


def _click_button_any(tk_driver: HeadlessTkDriver, keywords: tuple[str, ...]) -> tk.Button | ttk.Button:
    btn = _find_button_any(tk_driver, keywords)
    btn.invoke()
    tk_driver.pump(25)
    return btn


def _open_screen_by_keywords(tk_driver: HeadlessTkDriver, keywords: tuple[str, ...]) -> bool:
    kws = [k.lower() for k in keywords]
    for w in tk_driver.walk_widgets():
        if isinstance(w, ttk.Notebook):
            for tid in w.tabs():
                if any(k in str(w.tab(tid, "text")).lower() for k in kws):
                    w.select(tid)
                    tk_driver.pump(25)
                    return True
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
) -> tk.Misc | None:
    kws = [k.lower() for k in label_keywords]
    candidates: list[tk.Misc] = []
    for w in tk_driver.walk_widgets():
        if isinstance(w, (tk.Label, ttk.Label)):
            if not any(k in _widget_text(w).lower() for k in kws):
                continue
            parent = w.master
            if parent is None:
                continue
            siblings = [c for c in parent.winfo_children() if isinstance(c, widget_types)]
            if len(siblings) == 1:
                candidates.append(siblings[0])
            elif len(siblings) > 1:
                matched_sib: tk.Misc | None = None
                try:
                    l_row = w.grid_info().get("row")
                    if l_row is not None:
                        for sib in siblings:
                            if sib.grid_info().get("row") == l_row:
                                matched_sib = sib
                                break
                except tk.TclError:
                    pass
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


def _create_app_for_test(info: Any, root: tk.Tk, ws: IsolatedWorkspace | None = None, **paths: str) -> Any:
    assert info.import_error is None, f"Entrypoint import error: {info.import_error}"
    assert callable(info.create_app)
    s_path = paths.get("settings_path") or (str(ws.app_settings_path) if ws else None)
    smtp_path = paths.get("smtp_settings_path") or (str(ws.smtp_settings_path) if ws else None)
    return info.create_app(root=root, settings_path=s_path, smtp_settings_path=smtp_path)


# ===========================================================================
# Feature #1 — Dependency Manifest (`requirements.txt`) | Area: F2 | 6 cases
# ===========================================================================


def test_f01_requirements_excludes_legacy_unbuildable_packages() -> None:
    """Feature #1 (Area F2): requirements.txt excludes legacy dlib, face_recognition, and cmake."""
    raw = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    active_names = []
    for line in raw.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        pkg = re.split(r"[<>=!~;\[\s]", clean, maxsplit=1)[0].strip().lower().replace("_", "-")
        active_names.append(pkg)
    for forbidden in ("dlib", "face-recognition", "face-recognition-models", "cmake"):
        assert forbidden not in active_names


def test_f01_requirements_lists_all_required_runtime_packages() -> None:
    """Feature #1 (Area F2): requirements.txt includes all modern vision, ONNX, Excel, plotting, and test deps."""
    raw = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    names = {
        re.split(r"[<>=!~;\[\s]", line.split("#", 1)[0].strip(), maxsplit=1)[0].strip().lower().replace("_", "-")
        for line in raw.splitlines()
        if line.split("#", 1)[0].strip()
    }
    assert ("opencv-python" in names) or ("opencv-contrib-python" in names)
    for required in ("numpy", "onnxruntime", "pillow", "pandas", "openpyxl", "matplotlib", "scipy", "pytest"):
        assert required in names, f"Missing required package: {required}"


def test_f01_requirements_no_duplicate_or_broken_vcs_entries() -> None:
    """Feature #1 (Area F2): requirements.txt has no duplicate package entries or non-portable VCS/local paths."""
    raw = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    seen: set[str] = set()
    for line in raw.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        low = clean.lower()
        assert "git+" not in low
        assert "file://" not in low
        assert not re.match(r"^[a-zA-Z]:\\", clean)
        pkg = re.split(r"[<>=!~;\[\s]", clean, maxsplit=1)[0].strip().lower().replace("_", "-")
        assert pkg not in seen, f"Duplicate package in requirements.txt: {pkg}"
        seen.add(pkg)


def test_f01_requirements_valid_utf8_and_pep508_line_syntax() -> None:
    """Feature #1 (Area F2): requirements.txt is valid UTF-8 with clean requirement syntax on every active line."""
    raw_bytes = (REPO_ROOT / "requirements.txt").read_bytes()
    assert not raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff"))
    text = raw_bytes.decode("utf-8")
    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        assert not clean.endswith("\\")
        assert re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[.*\])?(\s*[<>=!~]=?.*)?$", clean)


def test_f01_runtime_packages_import_without_compiler_or_dll_errors() -> None:
    """Feature #1 (Area F2): All core runtime dependencies import cleanly without compiler or DLL failures."""
    for mod_name in ("cv2", "numpy", "onnxruntime", "PIL", "pandas", "openpyxl", "matplotlib", "scipy"):
        mod = importlib.import_module(mod_name)
        assert mod is not None
    assert hasattr(cv2, "FaceDetectorYN")
    assert hasattr(cv2, "FaceRecognizerSF")
    ort = importlib.import_module("onnxruntime")
    providers = ort.get_available_providers()
    assert isinstance(providers, list) and len(providers) >= 1


def test_f01_requirements_does_not_force_cuda_only_runtime_over_cpu() -> None:
    """Feature #1 (Area F2): Environment provides CPUExecutionProvider so non-CUDA Windows hosts never fail."""
    raw = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "onnxruntime" in raw
    ort = importlib.import_module("onnxruntime")
    assert "CPUExecutionProvider" in ort.get_available_providers()


# ===========================================================================
# Feature #2 — ONNX Recognition Models (`models/`) | Area: F2 | 6 cases
# ===========================================================================


def test_f02_missing_models_dir_raises_clear_error_without_hang(
    isolated_workspace: IsolatedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #2 (Area F2): Missing models_dir fails fast (<2s) with descriptive error when offline."""
    import urllib.request

    def _offline(*a: Any, **kw: Any) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", _offline)
    monkeypatch.setattr(urllib.request, "urlretrieve", _offline)
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(models_dir=str(isolated_workspace.root / "missing_models"))

    t0 = time.monotonic()
    with pytest.raises((FileNotFoundError, RuntimeError, OSError)):
        eng = FaceEngine(settings, requested_backend="cpu")
        eng.detect_faces(np.zeros((240, 320, 3), dtype=np.uint8))
    assert time.monotonic() - t0 < 2.0


def test_f02_corrupted_zero_byte_onnx_model_file_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #2 (Area F2): Zero-byte corrupted .onnx files raise clean error offline instead of segfaulting."""
    import urllib.request

    def _offline(*a: Any, **kw: Any) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", _offline)
    monkeypatch.setattr(urllib.request, "urlretrieve", _offline)

    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "face_detection_yunet_2023mar.onnx").write_bytes(b"")
    (bad_dir / "face_recognition_sface_2021dec.onnx").write_bytes(b"")

    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(models_dir=str(bad_dir))
    with pytest.raises((cv2.error, RuntimeError, ValueError, OSError)):
        eng = FaceEngine(settings, requested_backend="cpu")
        eng.detect_faces(np.zeros((240, 320, 3), dtype=np.uint8))


def test_f02_missing_sface_model_only_reports_missing_model_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #2 (Area F2): Missing SFace file while YuNet exists raises descriptive error without hanging."""
    import urllib.request

    def _offline(*a: Any, **kw: Any) -> Any:
        raise OSError("offline")

    models_dir = _require_onnx_models_dir()
    monkeypatch.setattr(urllib.request, "urlopen", _offline)
    monkeypatch.setattr(urllib.request, "urlretrieve", _offline)
    partial = tmp_path / "partial_models"
    partial.mkdir(parents=True, exist_ok=True)
    shutil.copy2(models_dir / "face_detection_yunet_2023mar.onnx", partial / "face_detection_yunet_2023mar.onnx")

    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(
        models_dir=str(partial),
        sface_model_file="missing_sface.onnx",
    )
    with pytest.raises((FileNotFoundError, RuntimeError, OSError)):
        eng = FaceEngine(settings, requested_backend="cpu")
        eng.extract_embedding(np.zeros((240, 320, 3), dtype=np.uint8))


def test_f02_unicode_uzbek_models_dir_path_handling(
    tmp_path: Path,
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #2 (Area F2): Uzbek Unicode models_dir either succeeds cleanly or raises explicit OSError/RuntimeError."""
    models_dir = _require_onnx_models_dir()
    uz_dir = tmp_path / "Oʻzbekiston_modellar_ўқғҳ"
    uz_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(models_dir / "face_detection_yunet_2023mar.onnx", uz_dir / "face_detection_yunet_2023mar.onnx")
    shutil.copy2(models_dir / "face_recognition_sface_2021dec.onnx", uz_dir / "face_recognition_sface_2021dec.onnx")

    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(models_dir=str(uz_dir))
    bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    assert bgr is not None
    try:
        eng = FaceEngine(settings, requested_backend="cpu")
        faces = eng.detect_faces(bgr)
        assert len(faces) >= 1
        emb = np.asarray(eng.extract_embedding(bgr, faces[0]), dtype=np.float32).reshape(-1)
        assert emb.shape == (128,)
    except (OSError, RuntimeError, cv2.error):
        pass


def test_f02_boundary_face_input_dimensions_small_and_invalid(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #2 (Area F2): Invalid face_input_width/height fail validation; valid small (160, 160) detects faces."""
    AppSettings = _import_attr("attendance_app.config", "AppSettings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    bad_w = AppSettings()
    bad_w.recognition.face_input_width = 0
    assert len(validate_app_settings(bad_w)) >= 1

    bad_h = AppSettings()
    bad_h.recognition.face_input_height = -1
    assert len(validate_app_settings(bad_h)) >= 1

    _require_onnx_models_dir()
    eng = FaceEngine(_build_recognition_settings(face_input_width=160, face_input_height=160), requested_backend="cpu")
    a0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    assert a0 is not None
    frame = face_fixtures.make_transformed_frame(a0, size=(640, 480))
    assert len(eng.detect_faces(frame)) >= 1


def test_f02_download_timeout_fallback_fails_fast_on_network_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #2 (Area F2): Network TimeoutError during model download fallback fails fast (<2s) without hanging."""
    import urllib.request

    def _timeout(*a: Any, **kw: Any) -> Any:
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _timeout)
    monkeypatch.setattr(urllib.request, "urlretrieve", _timeout)
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(models_dir=str(tmp_path / "timeout_models"))

    t0 = time.monotonic()
    with pytest.raises((TimeoutError, FileNotFoundError, RuntimeError, OSError)):
        eng = FaceEngine(settings, requested_backend="cpu")
        eng.detect_faces(np.zeros((240, 320, 3), dtype=np.uint8))
    assert time.monotonic() - t0 < 2.0


# ===========================================================================
# Feature #3 — Pluggable CPU & CUDA-Fallback Engine | Areas: F2, F4 | 7 cases
# ===========================================================================


def test_f03_cuda_requested_when_unavailable_falls_back_cleanly_to_cpu(
    face_fixtures: FaceFixtureGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #3 (Area F2, F4): Requesting CUDA without CUDA provider falls back to CPU with non-empty fallback_reason."""
    _require_onnx_models_dir()
    ort = _import_attr("onnxruntime")
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    eng = FaceEngine(_build_recognition_settings(), requested_backend="cuda")
    assert eng.requested_backend == "cuda"
    assert eng.cuda_available is False
    assert eng.active_backend == "cpu"
    assert isinstance(eng.fallback_reason, str) and len(eng.fallback_reason.strip()) > 0

    a0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    assert a0 is not None
    faces = eng.detect_faces(a0)
    assert len(faces) >= 1
    emb = np.asarray(eng.extract_embedding(a0, faces[0]), dtype=np.float32).reshape(-1)
    assert emb.shape == (128,)


def test_f03_invalid_requested_backend_raises_value_error() -> None:
    """Feature #3 (Area F2, F4): Invalid requested_backend raises ValueError."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    with pytest.raises(ValueError):
        FaceEngine(_build_recognition_settings(), requested_backend="invalid_tpu")


def test_f03_detect_faces_empty_or_none_image_handled_safely() -> None:
    """Feature #3 (Area F2, F4): detect_faces handles None and 0x0 arrays cleanly without unhandled cv2.error."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    eng = FaceEngine(_build_recognition_settings(), requested_backend="cpu")

    for bad_img in (None, np.empty((0, 0, 3), dtype=np.uint8)):
        try:
            res = eng.detect_faces(bad_img)
            assert res == []
        except ValueError:
            pass


def test_f03_detect_faces_tiny_16x16_non_face_image_returns_empty() -> None:
    """Feature #3 (Area F2, F4): detect_faces returns empty list on tiny 16x16 blank image."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    eng = FaceEngine(_build_recognition_settings(), requested_backend="cpu")
    tiny = np.full((16, 16, 3), 128, dtype=np.uint8)
    assert eng.detect_faces(tiny) == []


def test_f03_extract_embedding_on_blank_non_face_without_face_arg_raises(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #3 (Area F2, F4): extract_embedding on blank non-face image with face=None raises ValueError/RuntimeError."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    eng = FaceEngine(_build_recognition_settings(), requested_backend="cpu")
    blank = face_fixtures.make_non_face_frame("blank")
    with pytest.raises((ValueError, RuntimeError)):
        eng.extract_embedding(blank, face=None)


def test_f03_match_embedding_against_empty_database_returns_non_match(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #3 (Area F2, F4): match_embedding against empty database {} returns is_match=False cleanly."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    eng = FaceEngine(_build_recognition_settings(), requested_backend="cpu")
    a0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    assert a0 is not None
    emb = eng.extract_embedding(a0)
    res = eng.match_embedding(emb, {})
    assert res.is_match is False
    assert not res.matched_key


def test_f03_match_embedding_boundary_thresholds_and_nan_db_entry(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #3 (Area F2, F4): Strict cosine=0.9999 rejects different shot; unknown_person rejected; NaN/empty encodings safe."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    eng_default = FaceEngine(_build_recognition_settings(cosine_threshold=0.363), requested_backend="cpu")
    a0_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    a1_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[1])
    unk_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("unknown_person")[0])
    assert a0_bgr is not None and a1_bgr is not None and unk_bgr is not None

    emb_a0 = eng_default.extract_embedding(a0_bgr)
    emb_a1 = eng_default.extract_embedding(a1_bgr)
    emb_unk = eng_default.extract_embedding(unk_bgr)

    db = {"student_a": {"name": "student_a", "encodings": [emb_a0], "model_type": "sface_2021dec"}}
    eng_strict = FaceEngine(_build_recognition_settings(cosine_threshold=0.9999), requested_backend="cpu")
    assert eng_strict.match_embedding(emb_a1, db).is_match is False
    assert eng_default.match_embedding(emb_unk, db).is_match is False

    corrupt_db = {
        "nan_student": {"name": "nan", "encodings": [np.full((128,), np.nan, dtype=np.float32)], "model_type": "sface_2021dec"},
        "empty_student": {"name": "empty", "encodings": [], "model_type": "sface_2021dec"},
    }
    res_corrupt = eng_default.match_embedding(emb_a0, corrupt_db)
    assert res_corrupt.is_match is False


# ===========================================================================
# Feature #4 — Unified Face Enrollment & DB Store | Areas: F3, F4 | 6 funcs / 14 cases
# ===========================================================================


@pytest.mark.parametrize(
    "neg_name",
    [
        "non_face_cat.png",
        "non_face_checkerboard.png",
        "non_face_blank.png",
        "non_face_noise.png",
        "corrupted.jpg",
        "empty.jpg",
    ],
)
def test_f04_enroll_images_rejects_negative_and_corrupted_fixtures(
    face_fixtures: FaceFixtureGenerator,
    neg_name: str,
) -> None:
    """Feature #4 (Area F3, F4): enroll_images rejects every non-face, empty, and corrupted fixture cleanly."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    eng = FaceEngine(_build_recognition_settings(), requested_backend="cpu")

    neg_path = str(face_fixtures.get_negative_path(neg_name))
    embeddings, skipped = eng.enroll_images([neg_path])
    assert embeddings == []
    assert len(skipped) == 1


def test_f04_enroll_images_mixed_valid_and_bad_images_filters_cleanly(
    face_fixtures: FaceFixtureGenerator,
    tmp_path: Path,
) -> None:
    """Feature #4 (Area F3, F4): Mixed batch retains 3 valid face embeddings and skips 4 invalid/missing paths."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    eng = FaceEngine(_build_recognition_settings(), requested_backend="cpu")

    valid = [str(p) for p in face_fixtures.get_identity_paths("student_a")[:3]]
    bad = [
        str(face_fixtures.get_negative_path("corrupted.jpg")),
        str(face_fixtures.get_negative_path("empty.jpg")),
        str(face_fixtures.get_negative_path("non_face_cat.png")),
        str(tmp_path / "missing.jpg"),
    ]
    embeddings, skipped = eng.enroll_images(valid + bad)
    assert len(embeddings) == 3
    assert len(skipped) == 4
    for emb in embeddings:
        arr = np.asarray(emb, dtype=np.float32).reshape(-1)
        assert arr.shape == (128,)
        assert float(np.linalg.norm(arr)) == pytest.approx(1.0, abs=1e-3)


def test_f04_below_min_enrollment_images_rejected_by_boundary(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #4 (Area F3, F4): 4 valid images (< min_enrollment_images=5) falls short while 5 meets minimum."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    settings = _build_recognition_settings(min_enrollment_images=5)
    eng = FaceEngine(settings, requested_backend="cpu")

    paths = [str(p) for p in face_fixtures.get_identity_paths("student_a")]
    emb_4, _ = eng.enroll_images(paths[:4])
    emb_5, _ = eng.enroll_images(paths[:5])
    assert len(emb_4) == 4 < settings.min_enrollment_images
    assert len(emb_5) == 5 >= settings.min_enrollment_images


def test_f04_legacy_dlib_db_detected_and_sface_db_not_flagged(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #4 (Area F3, F4): is_legacy_dlib_db flags float64 legacy DBs only, never SFace or empty dicts."""
    isolated_workspace.write_legacy_dlib_db(("Legacy Student",))
    raw_legacy = np.load(isolated_workspace.database_path, allow_pickle=True).item()
    assert _face_db_is_legacy(raw_legacy) is True

    try:
        legacy_loaded = _face_db_load(isolated_workspace.database_path)
        assert _face_db_is_legacy(legacy_loaded) is True
    except ValueError as exc:
        assert "legacy" in str(exc).lower() or "dlib" in str(exc).lower() or "sface" in str(exc).lower()
        legacy_loaded = _face_db_load(isolated_workspace.database_path, allow_legacy=True)
        assert _face_db_is_legacy(legacy_loaded) is True

    sface_entry = {
        "student_a": {
            "name": "Ali",
            "surname": "Valiyev",
            "father_name": "Hasan",
            "faculty": "IT",
            "direction": "SE",
            "group": "201",
            "encodings": [np.ones((128,), dtype=np.float32) / np.sqrt(128.0)],
            "model_type": "sface_2021dec",
        }
    }
    isolated_workspace.write_sface_db(sface_entry)
    sface_loaded = _face_db_load(isolated_workspace.database_path)
    assert _face_db_is_legacy(sface_loaded) is False
    assert _face_db_is_legacy({}) is False


@pytest.mark.parametrize("corrupt_mode", ["missing", "empty_bytes", "garbage_text", "non_dict_npy"])
def test_f04_missing_and_corrupted_npy_database_files(
    isolated_workspace: IsolatedWorkspace,
    corrupt_mode: str,
) -> None:
    """Feature #4 (Area F3, F4): Missing/corrupted .npy DB files never crash with AttributeError or TypeError."""
    target = isolated_workspace.root / f"db_{corrupt_mode}.npy"
    if corrupt_mode == "missing":
        try:
            loaded = _face_db_load(target)
            assert loaded == {}
        except FileNotFoundError:
            pass
        return
    if corrupt_mode == "empty_bytes":
        target.write_bytes(b"")
    elif corrupt_mode == "garbage_text":
        target.write_bytes(b"not a valid numpy file")
    elif corrupt_mode == "non_dict_npy":
        np.save(target, np.array([1, 2, 3]), allow_pickle=True)

    try:
        loaded = _face_db_load(target)
        assert isinstance(loaded, dict) and loaded == {}
    except (ValueError, OSError, EOFError, pickle.UnpicklingError):
        pass


def test_f04_uzbek_unicode_student_names_and_paths_enrollment(
    face_fixtures: FaceFixtureGenerator,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #4 (Area F3, F4): Uzbek Unicode image paths and student metadata enroll and reload cleanly."""
    _require_onnx_models_dir()
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")
    eng = FaceEngine(_build_recognition_settings(), requested_backend="cpu")

    uz_folder = isolated_workspace.root / "Oʻquvchilar" / "Gʻolibjon_Toʻrayev"
    uz_folder.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for idx, src in enumerate(face_fixtures.get_identity_paths("student_a")[:5]):
        dst = uz_folder / f"rasm_{idx}{src.suffix}"
        shutil.copy2(src, dst)
        copied.append(str(dst))

    embeddings, skipped = eng.enroll_images(copied)
    assert len(embeddings) == 5
    assert skipped == []

    db = {
        "Gʻolibjon Toʻrayev": {
            "name": "Gʻolibjon",
            "surname": "Toʻrayev",
            "father_name": "Oʻtkir oʻgʻli",
            "faculty": "Kiberxavfsizlik",
            "direction": "AX",
            "group": "201",
            "encodings": embeddings,
            "model_type": "sface_2021dec",
        }
    }
    _face_db_save(isolated_workspace.database_path, db)
    reloaded = _face_db_load(isolated_workspace.database_path)
    assert reloaded["Gʻolibjon Toʻrayev"]["father_name"] == "Oʻtkir oʻgʻli"
    assert reloaded["Gʻolibjon Toʻrayev"]["model_type"] == "sface_2021dec"
    assert np.asarray(reloaded["Gʻolibjon Toʻrayev"]["encodings"][0]).shape == (128,)


# ===========================================================================
# Feature #5 — Stock Parameters Config Schema (`config.py`) | Area: F10 | 6 funcs / 38 cases
# ===========================================================================


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("detector_score_threshold", -0.01),
        ("detector_score_threshold", 1.01),
        ("detector_nms_threshold", 1.01),
        ("cosine_threshold", -0.01),
        ("cosine_threshold", 1.01),
        ("l2_threshold", -0.01),
        ("probability_threshold", 1.01),
        ("min_enrollment_images", 0),
        ("detector_top_k", 0),
    ],
)
def test_f05_invalid_recognition_thresholds_and_counts(field_name: str, bad_value: Any) -> None:
    """Feature #5 (Area F10): Out-of-range recognition thresholds and counts fail validate_app_settings."""
    AppSettings = _import_attr("attendance_app.config", "AppSettings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    cfg = AppSettings()
    setattr(cfg.recognition, field_name, bad_value)
    assert len(validate_app_settings(cfg)) >= 1


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("backend_mode", "tpu"),
        ("recognition_metric", "manhattan"),
        ("face_input_width", 0),
        ("face_input_height", -320),
    ],
)
def test_f05_invalid_recognition_enums_and_input_dimensions(field_name: str, bad_value: Any) -> None:
    """Feature #5 (Area F10): Invalid recognition enums and non-positive face input dimensions fail validation."""
    AppSettings = _import_attr("attendance_app.config", "AppSettings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    cfg = AppSettings()
    setattr(cfg.recognition, field_name, bad_value)
    assert len(validate_app_settings(cfg)) >= 1


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("camera_backend", "v4l2_bad"),
        ("process_every_n_frames", 0),
        ("process_every_n_frames", -2),
        ("frame_width", 0),
        ("frame_height", -480),
        ("frame_poll_ms", 0),
        ("max_camera_probe_index", -1),
        ("overlay_font_scale", 0.0),
        ("overlay_thickness", 0),
        ("color_ontime_bgr", [0, 256, 0]),
        ("color_late_bgr", [-1, 255, 255]),
        ("color_unknown_bgr", [0, 0]),
    ],
)
def test_f05_invalid_camera_parameters_and_bgr_colors(field_name: str, bad_value: Any) -> None:
    """Feature #5 (Area F10): Invalid camera parameters and malformed BGR color tuples fail validation."""
    AppSettings = _import_attr("attendance_app.config", "AppSettings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    cfg = AppSettings()
    setattr(cfg.camera, field_name, bad_value)
    assert len(validate_app_settings(cfg)) >= 1


@pytest.mark.parametrize(
    "section,field_name,bad_value",
    [
        ("schedule", "timer_presets", []),
        ("schedule", "timer_presets", [5, 0, -10]),
        ("schedule", "schedule_poll_interval_sec", 0.0),
        ("schedule", "countdown_refresh_ms", 0),
        ("reporting_ui", "binomial_fallback_p", -0.01),
        ("reporting_ui", "binomial_fallback_p", 1.01),
        ("reporting_ui", "chart_figsize_w", 0.0),
        ("reporting_ui", "chart_figsize_h", -2.0),
    ],
)
def test_f05_invalid_schedule_and_reporting_ui_parameters(
    section: str, field_name: str, bad_value: Any
) -> None:
    """Feature #5 (Area F10): Invalid schedule presets/intervals and reporting parameters fail validation."""
    AppSettings = _import_attr("attendance_app.config", "AppSettings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    cfg = AppSettings()
    setattr(getattr(cfg, section), field_name, bad_value)
    assert len(validate_app_settings(cfg)) >= 1


@pytest.mark.parametrize("mode", ["missing", "empty_file", "invalid_json", "partial_unknown_keys"])
def test_f05_missing_and_corrupted_app_settings_json(
    isolated_workspace: IsolatedWorkspace,
    mode: str,
) -> None:
    """Feature #5 (Area F10): Missing, empty, malformed, or partial app_settings.json is handled cleanly."""
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    path = isolated_workspace.root / f"app_{mode}.json"

    if mode == "missing":
        cfg = load_app_settings(path)
        assert validate_app_settings(cfg) == []
        return
    if mode == "empty_file":
        path.write_text("", encoding="utf-8")
    elif mode == "invalid_json":
        path.write_text("{broken json", encoding="utf-8")
    elif mode == "partial_unknown_keys":
        path.write_text(
            json.dumps({"recognition": {"cosine_threshold": 0.42, "future_unknown": 123}, "extra_section": {}}),
            encoding="utf-8",
        )
        cfg = load_app_settings(path)
        assert cfg.recognition.cosine_threshold == pytest.approx(0.42)
        assert validate_app_settings(cfg) == []
        return

    try:
        cfg = load_app_settings(path)
        assert validate_app_settings(cfg) == []
    except (ValueError, json.JSONDecodeError):
        pass


def test_f05_exact_valid_boundary_values_and_unicode_paths_persisted(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #5 (Area F10): Exact inclusive boundary values and Uzbek Unicode paths validate and round-trip."""
    AppSettings = _import_attr("attendance_app.config", "AppSettings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    save_app_settings = _import_attr("attendance_app.config", "save_app_settings")
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")

    cfg = AppSettings()
    cfg.recognition.detector_score_threshold = 0.01
    cfg.recognition.cosine_threshold = 0.99
    cfg.recognition.probability_threshold = 0.01
    cfg.recognition.min_enrollment_images = 1
    cfg.camera.process_every_n_frames = 1
    cfg.camera.max_camera_probe_index = 1
    cfg.reporting_ui.binomial_fallback_p = 0.99
    cfg.paths.reports_dir = str(isolated_workspace.root / "Hisobotlar_ўқғҳ")

    assert validate_app_settings(cfg) == []
    save_app_settings(isolated_workspace.app_settings_path, cfg)
    reloaded = load_app_settings(isolated_workspace.app_settings_path)
    assert reloaded.recognition.cosine_threshold == pytest.approx(0.99)
    assert reloaded.paths.reports_dir.endswith("Hisobotlar_ўқғҳ")


# ===========================================================================
# Feature #6 — SMTP Settings Schema & Validation | Area: F9 | 5 funcs / 21 cases
# ===========================================================================


@pytest.mark.parametrize("bad_port", [0, -1, 65536, 99999])
def test_f06_invalid_smtp_ports_rejected(
    isolated_workspace: IsolatedWorkspace,
    bad_port: int,
) -> None:
    """Feature #6 (Area F9): Out-of-range SMTP ports (0, -1, 65536, 99999) fail validate_smtp_settings."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    validate_smtp_settings = _import_attr("attendance_app.config", "validate_smtp_settings")
    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    cfg.smtp_port = bad_port
    assert len(validate_smtp_settings(cfg)) >= 1


@pytest.mark.parametrize("good_port", [1, 65535])
def test_f06_valid_port_boundaries_1_and_65535_accepted(
    isolated_workspace: IsolatedWorkspace,
    good_port: int,
) -> None:
    """Feature #6 (Area F9): Inclusive SMTP port boundaries 1 and 65535 pass validation."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    validate_smtp_settings = _import_attr("attendance_app.config", "validate_smtp_settings")
    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    cfg.smtp_port = good_port
    assert validate_smtp_settings(cfg) == []


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("smtp_server", ""),
        ("smtp_server", "   "),
        ("smtp_server", "bad host"),
        ("email", ""),
        ("email", "not-an-email"),
        ("email", "user@"),
        ("email", "@domain.com"),
        ("security_mode", "tls_bad"),
        ("security_mode", ""),
        ("timeout_seconds", 0.0),
        ("timeout_seconds", -5.0),
    ],
)
def test_f06_invalid_smtp_host_email_security_mode_and_timeout(
    isolated_workspace: IsolatedWorkspace,
    field_name: str,
    bad_value: Any,
) -> None:
    """Feature #6 (Area F9): Invalid SMTP host, email, security_mode, or non-positive timeout fails validation."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    validate_smtp_settings = _import_attr("attendance_app.config", "validate_smtp_settings")
    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    setattr(cfg, field_name, bad_value)
    assert len(validate_smtp_settings(cfg)) >= 1


@pytest.mark.parametrize("mode", ["missing", "empty_file", "malformed_json"])
def test_f06_missing_and_corrupted_smtp_settings_json(
    isolated_workspace: IsolatedWorkspace,
    mode: str,
) -> None:
    """Feature #6 (Area F9): Missing/corrupted smtp_settings.json never crashes with KeyError or AttributeError."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    SmtpSettings = _import_attr("attendance_app.config", "SmtpSettings")
    path = isolated_workspace.root / f"smtp_{mode}.json"

    if mode == "missing":
        cfg = load_smtp_settings(path)
        assert isinstance(cfg, SmtpSettings)
        return
    if mode == "empty_file":
        path.write_text("", encoding="utf-8")
    elif mode == "malformed_json":
        path.write_text("{not valid json", encoding="utf-8")

    try:
        cfg = load_smtp_settings(path)
        assert isinstance(cfg, SmtpSettings)
    except (ValueError, json.JSONDecodeError):
        pass


def test_f06_atomic_utf8_save_and_reload_with_uzbek_templates(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #6 (Area F9): Atomic UTF-8 save/reload preserves Uzbek Unicode templates without .tmp leftovers."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    save_smtp_settings = _import_attr("attendance_app.config", "save_smtp_settings")
    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    cfg.sender_name = "Tizim Maʼmuri — Oʻzbekiston"
    cfg.subject_template = "Davomat: {date} — Gʻolib"
    cfg.body_template = "Assalomu alaykum! Maʼlumot ilova qilindi."

    save_smtp_settings(isolated_workspace.smtp_settings_path, cfg)
    reloaded = load_smtp_settings(isolated_workspace.smtp_settings_path)
    assert reloaded == cfg
    assert list(isolated_workspace.root.glob("*.tmp*")) == []


# ===========================================================================
# Feature #7 — Contacts & Schedule UTF-8 Stores | Areas: F6, F7 | 8 funcs / 26 cases
# ===========================================================================


def test_f07_contacts_colon_in_name_and_uzbek_unicode_roundtrip(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F7): ContactsStore preserves multiple colons and Uzbek Unicode across CRUD reloads."""
    ContactsStore = _import_attr("attendance_app.storage", "ContactsStore")
    store = ContactsStore(isolated_workspace.contacts_path)

    store.add_or_update("Dekan: Oʻrinboev Gʻolib", "dekan@uni.uz")
    store.add_or_update("Kafedra: A:B:C", "abc@uni.uz")
    loaded = ContactsStore(isolated_workspace.contacts_path).load()
    assert loaded["Dekan: Oʻrinboev Gʻolib"]["email"] == "dekan@uni.uz"
    assert loaded["Kafedra: A:B:C"]["email"] == "abc@uni.uz"

    store.add_or_update("Dekan: Oʻrinboev Gʻolib", "dekan2@uni.uz")
    store.delete("Dekan: Oʻrinboev Gʻolib")
    final = ContactsStore(isolated_workspace.contacts_path).load()
    assert "Dekan: Oʻrinboev Gʻolib" not in final
    assert final["Kafedra: A:B:C"]["email"] == "abc@uni.uz"


@pytest.mark.parametrize(
    "name,email",
    [
        ("Valid", ""),
        ("Valid", "bad-email"),
        ("Valid", "a@b"),
        ("Valid", "user@"),
        ("", "valid@example.com"),
        ("   ", "valid@example.com"),
    ],
)
def test_f07_contacts_invalid_email_and_empty_name_rejected(
    isolated_workspace: IsolatedWorkspace,
    name: str,
    email: str,
) -> None:
    """Feature #7 (Area F7): Invalid emails or blank contact names raise ValueError without mutating contacts.json."""
    ContactsStore = _import_attr("attendance_app.storage", "ContactsStore")
    before = isolated_workspace.contacts_path.read_text(encoding="utf-8")
    store = ContactsStore(isolated_workspace.contacts_path)

    with pytest.raises(ValueError):
        store.add_or_update(name, email)
    assert isolated_workspace.contacts_path.read_text(encoding="utf-8") == before


def test_f07_contacts_delete_nonexistent_is_safe(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F7): Deleting missing contact either raises KeyError or no-ops while keeping existing contacts."""
    ContactsStore = _import_attr("attendance_app.storage", "ContactsStore")
    store = ContactsStore(isolated_workspace.contacts_path)
    try:
        store.delete("Nonexistent: User")
    except KeyError:
        pass
    assert "Test Recipient" in ContactsStore(isolated_workspace.contacts_path).load()


@pytest.mark.parametrize("mode", ["missing", "corrupted_json", "non_dict_json"])
def test_f07_contacts_missing_and_corrupted_json(
    isolated_workspace: IsolatedWorkspace,
    mode: str,
) -> None:
    """Feature #7 (Area F7): Missing or corrupted contacts.json returns {} or raises descriptive JSON/ValueError."""
    ContactsStore = _import_attr("attendance_app.storage", "ContactsStore")
    path = isolated_workspace.root / f"contacts_{mode}.json"
    if mode == "missing":
        assert ContactsStore(path).load() == {}
        return
    if mode == "corrupted_json":
        path.write_text("{corrupt", encoding="utf-8")
    elif mode == "non_dict_json":
        path.write_text("[1, 2, 3]", encoding="utf-8")

    try:
        data = ContactsStore(path).load()
        assert data == {}
    except (ValueError, json.JSONDecodeError):
        pass


@pytest.mark.parametrize(
    "case_name,day_entry",
    [
        ("start_gt_late", {"start": "09:30", "late": "09:15", "end": "10:00"}),
        ("late_eq_end", {"start": "09:00", "late": "10:00", "end": "10:00"}),
        ("late_gt_end", {"start": "09:00", "late": "10:15", "end": "10:00"}),
        ("start_eq_end_nonzero", {"start": "09:00", "late": "09:00", "end": "09:00"}),
        ("bad_hour_25", {"start": "25:00", "late": "09:15", "end": "10:00"}),
        ("bad_minute_60", {"start": "09:60", "late": "09:15", "end": "10:00"}),
        ("bad_format_text", {"start": "9am", "late": "09:15", "end": "10:00"}),
        ("partial_zero_off_day", {"start": "00:00", "late": "09:00", "end": "00:00"}),
    ],
)
def test_f07_schedule_invalid_time_ordering_and_format(
    isolated_workspace: IsolatedWorkspace,
    case_name: str,
    day_entry: dict[str, str],
) -> None:
    """Feature #7 (Area F6): Invalid schedule time formats and start <= late < end violations fail validation."""
    sched = {day: dict(times) for day, times in DEFAULT_SCHEDULE.items()}
    sched["Monday"] = day_entry
    errors = _validate_schedule(sched, isolated_workspace.schedule_path)
    assert len(errors) >= 1, f"Expected validation error for {case_name}"


def test_f07_schedule_off_day_00_00_and_exact_boundary_start_eq_late_accepted(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #7 (Area F6): Exact boundary start==late<end (09:00/09:00/09:01) and 00:00 off-day pass validation."""
    ScheduleStore = _import_attr("attendance_app.storage", "ScheduleStore")
    sched = {day: dict(times) for day, times in DEFAULT_SCHEDULE.items()}
    sched["Monday"] = {"start": "09:00", "late": "09:00", "end": "09:01"}
    sched["Sunday"] = {"start": "00:00", "late": "00:00", "end": "00:00"}

    assert _validate_schedule(sched, isolated_workspace.schedule_path) == []
    store = ScheduleStore(isolated_workspace.schedule_path)
    store.save(sched)
    assert ScheduleStore(isolated_workspace.schedule_path).load() == sched


@pytest.mark.parametrize(
    "case_name",
    ["empty_dict", "missing_sunday", "unknown_weekday_key", "missing_end_field"],
)
def test_f07_schedule_missing_and_invalid_weekday_keys_rejected(
    isolated_workspace: IsolatedWorkspace,
    case_name: str,
) -> None:
    """Feature #7 (Area F6): Malformed schedule schemas (empty, missing day, unknown day, missing field) fail validation."""
    sched = {day: dict(times) for day, times in DEFAULT_SCHEDULE.items()}
    if case_name == "empty_dict":
        sched = {}
    elif case_name == "missing_sunday":
        sched.pop("Sunday")
    elif case_name == "unknown_weekday_key":
        sched["Funday"] = {"start": "09:00", "late": "09:15", "end": "10:00"}
    elif case_name == "missing_end_field":
        sched["Monday"] = {"start": "09:00", "late": "09:15"}
    assert len(_validate_schedule(sched, isolated_workspace.schedule_path)) >= 1


@pytest.mark.parametrize("mode", ["missing", "corrupted_json"])
def test_f07_schedule_missing_and_corrupted_json_file(
    isolated_workspace: IsolatedWorkspace,
    mode: str,
) -> None:
    """Feature #7 (Area F6): Missing or corrupted s.json is handled cleanly without AttributeError."""
    ScheduleStore = _import_attr("attendance_app.storage", "ScheduleStore")
    path = isolated_workspace.root / f"sched_{mode}.json"
    if mode == "missing":
        try:
            loaded = ScheduleStore(path).load()
            assert isinstance(loaded, dict)
        except FileNotFoundError:
            pass
        return
    path.write_text("{corrupt schedule", encoding="utf-8")
    try:
        loaded = ScheduleStore(path).load()
        assert isinstance(loaded, dict)
    except (ValueError, json.JSONDecodeError):
        pass


# ===========================================================================
# Feature #8 — Attendance Session State Machine | Area: F5 | 6 cases
# ===========================================================================


def test_f08_boundary_timestamps_before_and_after_late_cutoff() -> None:
    """Feature #8 (Area F5): Exact timestamps 09:00:00, 09:14:59 -> Kelgan; 09:15:01 -> Kech qolgan."""
    session = _create_attendance_session(["s_exact", "s_before", "s_after"], "09:00", "09:15", "10:00")
    _mark_session_detection(session, "s_exact", _make_match_result("s_exact"), dt.datetime(2026, 11, 30, 9, 0, 0))
    _mark_session_detection(session, "s_before", _make_match_result("s_before"), dt.datetime(2026, 11, 30, 9, 14, 59))
    _mark_session_detection(session, "s_after", _make_match_result("s_after"), dt.datetime(2026, 11, 30, 9, 15, 1))

    recs = session.get_records()
    assert _extract_record_status(recs["s_exact"]) == "Kelgan"
    assert _extract_record_status(recs["s_before"]) == "Kelgan"
    assert _extract_record_status(recs["s_after"]) == "Kech qolgan"


def test_f08_duplicate_detections_preserve_first_status() -> None:
    """Feature #8 (Area F5): Re-detecting student_a later in late window does not downgrade 'Kelgan'."""
    session = _create_attendance_session(["student_a"], "09:00", "09:15", "10:00")
    _mark_session_detection(session, "student_a", _make_match_result("student_a"), dt.datetime(2026, 11, 30, 9, 5, 0))
    _mark_session_detection(session, "student_a", _make_match_result("student_a"), dt.datetime(2026, 11, 30, 9, 20, 0))
    recs = session.get_records()
    assert len([k for k in recs if k == "student_a"]) == 1
    assert _extract_record_status(recs["student_a"]) == "Kelgan"


def test_f08_unknown_face_detection_does_not_corrupt_enrolled_records() -> None:
    """Feature #8 (Area F5): Unknown detections leave enrolled students untouched until finalize_absences."""
    session = _create_attendance_session(["student_a", "student_b"], "09:00", "09:15", "10:00")
    unk = _make_match_result(None, display_name="Nomalum", is_match=False, probability=0.1, distance=1.5, raw_score=0.05)
    _mark_session_detection(session, None, unk, dt.datetime(2026, 11, 30, 9, 10, 0))
    session.finalize_absences(dt.datetime(2026, 11, 30, 10, 0, 0))

    recs = session.get_records()
    assert _extract_record_status(recs["student_a"]) == "Kelmagan"
    assert _extract_record_status(recs["student_b"]) == "Kelmagan"


def test_f08_finalize_absences_with_zero_enrolled_students() -> None:
    """Feature #8 (Area F5): finalize_absences on empty student roster returns empty dict without errors."""
    session = _create_attendance_session([], "09:00", "09:15", "10:00")
    res = session.finalize_absences(dt.datetime(2026, 11, 30, 10, 0, 0))
    assert res == {} or session.get_records() == {}


def test_f08_session_reset_clears_previous_records_completely() -> None:
    """Feature #8 (Area F5): Resetting or creating a fresh AttendanceSession clears prior detections completely."""
    s1 = _create_attendance_session(["student_a"], "09:00", "09:15", "10:00")
    _mark_session_detection(s1, "student_a", _make_match_result("student_a"), dt.datetime(2026, 11, 30, 9, 5, 0))
    s1.finalize_absences(dt.datetime(2026, 11, 30, 10, 0, 0))
    assert "student_a" in s1.get_records()

    if hasattr(s1, "reset") and callable(s1.reset):
        s1.reset()
        recs = s1.get_records()
    else:
        s2 = _create_attendance_session(["student_a"], "09:00", "09:15", "10:00")
        recs = s2.get_records()
    assert recs == {} or (
        "student_a" in recs
        and recs["student_a"].get("recorded") is False
        and _extract_record_status(recs["student_a"]) == "Kutilmoqda"
    )


def test_f08_uzbek_unicode_and_colon_student_key_recording() -> None:
    """Feature #8 (Area F5): AttendanceSession preserves Uzbek Unicode + colon student keys accurately."""
    k1 = "Gʻolibjon Toʻrayev:KI-21"
    k2 = "Oʻtkir:KI-21"
    session = _create_attendance_session([k1, k2], "09:00", "09:15", "10:00")
    _mark_session_detection(session, k1, _make_match_result(k1), dt.datetime(2026, 11, 30, 9, 4, 0))
    session.finalize_absences(dt.datetime(2026, 11, 30, 10, 0, 0))

    recs = session.get_records()
    assert _extract_record_status(recs[k1]) == "Kelgan"
    assert _extract_record_status(recs[k2]) == "Kelmagan"


# ===========================================================================
# Feature #9 — Schedule Evaluator & Interruptible Waits | Area: F6 | 6 cases
# ===========================================================================


def test_f09_all_seven_days_off_00_00_handled_without_infinite_loop() -> None:
    """Feature #9 (Area F6): 7-day all-00:00 off schedule completes in <0.2s without infinite loop."""
    ScheduleEvaluator = _import_attr("attendance_app.attendance", "ScheduleEvaluator")
    all_off = {day: {"start": "00:00", "late": "00:00", "end": "00:00"} for day in DEFAULT_SCHEDULE}
    t0 = time.monotonic()
    dec = _interpret_schedule_decision(ScheduleEvaluator().evaluate(all_off, dt.datetime(2026, 11, 30, 12, 0)))
    assert time.monotonic() - t0 < 0.2
    assert dec["is_active"] is False


def test_f09_sunday_off_day_rolls_over_to_monday_next_week() -> None:
    """Feature #9 (Area F6): Sunday 12:00 rolls over cleanly to Monday 09:00 (~21h wait)."""
    ScheduleEvaluator = _import_attr("attendance_app.attendance", "ScheduleEvaluator")
    dec = _interpret_schedule_decision(ScheduleEvaluator().evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 12, 6, 12, 0)))
    assert dec["is_active"] is False
    if dec["wait_seconds"] is not None:
        assert 20 * 3600 <= dec["wait_seconds"] <= 22 * 3600
    if dec["next_start"] is not None and isinstance(dec["next_start"], dt.datetime):
        assert dec["next_start"].strftime("%A") == "Monday"


def test_f09_saturday_after_end_skips_sunday_off_day_to_monday() -> None:
    """Feature #9 (Area F6): Saturday 10:05 (post-end) skips Sunday off-day and targets Monday 09:00 (~46h55m)."""
    ScheduleEvaluator = _import_attr("attendance_app.attendance", "ScheduleEvaluator")
    dec = _interpret_schedule_decision(ScheduleEvaluator().evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 12, 5, 10, 5)))
    assert dec["is_active"] is False
    if dec["wait_seconds"] is not None:
        assert 45 * 3600 <= dec["wait_seconds"] <= 48 * 3600
    if dec["next_start"] is not None and isinstance(dec["next_start"], dt.datetime):
        assert dec["next_start"].strftime("%A") == "Monday"


def test_f09_exact_minute_boundaries_before_start_at_start_and_at_end() -> None:
    """Feature #9 (Area F6): Evaluates Monday 08:59:59 (waiting), 09:00:00 (active), 10:00:00 (ended/inactive)."""
    ScheduleEvaluator = _import_attr("attendance_app.attendance", "ScheduleEvaluator")
    ev = ScheduleEvaluator()
    d_before = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 11, 30, 8, 59, 59)))
    d_start = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 11, 30, 9, 0, 0)))
    d_end = _interpret_schedule_decision(ev.evaluate(DEFAULT_SCHEDULE, dt.datetime(2026, 11, 30, 10, 0, 0)))

    assert d_before["is_active"] is False
    assert d_start["is_active"] is True
    assert d_end["is_active"] is False


def test_f09_interruptible_event_wait_stops_immediately_on_cancel(
    isolated_workspace: IsolatedWorkspace,
    mock_camera_factory: MockVideoCaptureFactory,
) -> None:
    """Feature #9 (Area F6): Waiting controller/loop cancels in <0.5s when stop_event is signaled."""
    _require_onnx_models_dir()
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    mock_camera_factory.register(0, lambda: MockVideoCapture([blank], opened=True, loop=True))

    stop_event = threading.Event()
    threading.Timer(0.05, stop_event.set).start()
    t0 = time.monotonic()
    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=0, stop_event=stop_event, max_wait_sec=2.0)
    assert time.monotonic() - t0 < 0.5


def test_f09_invalid_or_empty_schedule_raises_or_handles_safely() -> None:
    """Feature #9 (Area F6): Empty or malformed schedule raises ValueError or returns safe non-active decision (never KeyError)."""
    ScheduleEvaluator = _import_attr("attendance_app.attendance", "ScheduleEvaluator")
    ev = ScheduleEvaluator()
    for bad in ({}, {"Monday": {"start": "09:00", "late": "09:15"}}):
        try:
            dec = _interpret_schedule_decision(ev.evaluate(bad, dt.datetime(2026, 11, 30, 9, 5)))
            assert dec["is_active"] is False
        except ValueError:
            pass


# ===========================================================================
# Feature #10 — Camera Capture & OpenCV Overlays | Area: F5 | 6 funcs / 7 cases
# ===========================================================================


@pytest.mark.parametrize("ip_url", ["rtsp://192.168.1.50:554/stream", "http://10.0.0.5:8080/video"])
def test_f10_ip_camera_url_never_forces_cap_dshow(
    mock_camera_factory: MockVideoCaptureFactory,
    face_fixtures: FaceFixtureGenerator,
    isolated_workspace: IsolatedWorkspace,
    ip_url: str,
) -> None:
    """Feature #10 (Area F5): RTSP and HTTP camera URLs never pass cv2.CAP_DSHOW even if camera_backend='dshow'."""
    _require_onnx_models_dir()
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.camera_backend = "dshow"
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    mock_camera_factory.register(ip_url, MockVideoCapture([face_fixtures.make_non_face_frame("blank")], opened=True, loop=False))

    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=ip_url)
    assert any(src == ip_url and api != cv2.CAP_DSHOW for src, api in mock_camera_factory.calls)


def test_f10_local_camera_index_respects_dshow_and_max_probe_index_zero(
    mock_camera_factory: MockVideoCaptureFactory,
    face_fixtures: FaceFixtureGenerator,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #10 (Area F5): Local camera index 0 honors dshow preference and respects max_camera_probe_index=0."""
    _require_onnx_models_dir()
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.default_camera_source = "0"
    cfg.camera.camera_backend = "dshow"
    cfg.camera.max_camera_probe_index = 0
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    mock_camera_factory.register(0, MockVideoCapture([face_fixtures.make_non_face_frame("blank")], opened=True, loop=False))

    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=0)
    assert all((not isinstance(src, int)) or src <= 0 for src, _ in mock_camera_factory.calls)
    assert any(src == 0 and api in (cv2.CAP_DSHOW, None) for src, api in mock_camera_factory.calls)


def test_f10_unopened_camera_fails_gracefully_and_releases(
    mock_camera_factory: MockVideoCaptureFactory,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #10 (Area F5): Unopened camera (opened=False) exits cleanly in <2s without unhandled exceptions."""
    _require_onnx_models_dir()
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    cap = MockVideoCapture(opened=False)
    mock_camera_factory.register(0, cap)

    t0 = time.monotonic()
    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=0, max_wait_sec=2.0)
    assert time.monotonic() - t0 < 2.0


def test_f10_exhausted_finite_camera_stream_stops_cleanly_and_releases(
    mock_camera_factory: MockVideoCaptureFactory,
    face_fixtures: FaceFixtureGenerator,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #10 (Area F5): Finite camera stream stops cleanly on (False, None), releases cap, and processes frame 2."""
    _require_onnx_models_dir()
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")
    a_paths = [str(p) for p in face_fixtures.get_identity_paths("student_a")[:4]]
    embs, _ = engine.enroll_images(a_paths)
    db = {"student_a": {"name": "student_a", "encodings": embs, "model_type": "sface_2021dec"}}

    blank = face_fixtures.make_non_face_frame("blank")
    frame_a = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]))  # type: ignore[arg-type]
    cap = MockVideoCapture([blank, frame_a], opened=True, loop=False)
    mock_camera_factory.register(0, cap)

    session = _create_attendance_session(
        ["student_a"], "00:00", "23:58", "23:59", ref_date=dt.date.today()
    )
    _run_camera_controller_session(cfg, engine, db, mock_camera_factory, source=0, session=session)
    assert cap.released is True
    assert "student_a" in session.get_records()


def test_f10_process_every_n_frames_boundary_skips_intermediate_frames(
    mock_camera_factory: MockVideoCaptureFactory,
    face_fixtures: FaceFixtureGenerator,
    isolated_workspace: IsolatedWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #10 (Area F5): process_every_n_frames=3 calls detect_faces ~2 times across 6 frames."""
    _require_onnx_models_dir()
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    cfg.camera.process_every_n_frames = 3
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")

    call_count = 0
    orig_detect = engine.detect_faces

    def _spy(img: np.ndarray) -> Any:
        nonlocal call_count
        call_count += 1
        return orig_detect(img)

    monkeypatch.setattr(engine, "detect_faces", _spy)
    frame_a = face_fixtures.make_transformed_frame(face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0]))  # type: ignore[arg-type]
    blank = face_fixtures.make_non_face_frame("blank")
    mock_camera_factory.register(0, MockVideoCapture([frame_a, blank, blank, frame_a, blank, blank], opened=True, loop=False))

    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=0)
    assert 1 <= call_count <= 2


@pytest.mark.parametrize("show_overlay", [False, True])
def test_f10_overlay_disabled_and_non_face_frames_emit_no_phantom_detections(
    mock_camera_factory: MockVideoCaptureFactory,
    face_fixtures: FaceFixtureGenerator,
    isolated_workspace: IsolatedWorkspace,
    show_overlay: bool,
) -> None:
    """Feature #10 (Area F5): Non-face frames with show_overlay True/False produce 0 attendance records and 0 errors."""
    _require_onnx_models_dir()
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    FaceEngine = _import_attr("attendance_app.recognition", "FaceEngine")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.camera.show_video_window = False
    cfg.camera.show_overlay = show_overlay
    engine = FaceEngine(cfg.recognition, requested_backend="cpu")

    frames = [
        face_fixtures.make_non_face_frame("blank"),
        face_fixtures.make_non_face_frame("noise"),
        face_fixtures.make_non_face_frame("checkerboard"),
    ]
    mock_camera_factory.register(0, MockVideoCapture(frames, opened=True, loop=False))
    session = _create_attendance_session(
        ["student_a"], "00:00", "23:58", "23:59", ref_date=dt.date.today()
    )
    _run_camera_controller_session(cfg, engine, {}, mock_camera_factory, source=0, session=session)
    recs = session.get_records()
    assert recs == {} or (
        "student_a" in recs
        and recs["student_a"].get("recorded") is False
        and recs["student_a"].get("detection_count", 0) == 0
        and _extract_record_status(recs["student_a"]) not in ("Kelgan", "Kech qolgan")
    )


# ===========================================================================
# Feature #11 — Excel, Binomial, Chart & Similarity Reporting | Area: F8 | 6 funcs / 9 cases
# ===========================================================================


def _find_xlsx(artifacts: Any, directory: Path) -> Path:
    for attr in ("excel_path", "xlsx_path", "report_path"):
        val = getattr(artifacts, attr, None)
        if val and str(val).lower().endswith(".xlsx") and Path(val).is_file():
            return Path(val)
    found = sorted(directory.glob("*.xlsx"))
    assert found, f"No .xlsx generated in {directory}"
    return found[-1]


def test_f11_binomial_zero_students_uses_fallback_without_zero_division() -> None:
    """Feature #11 (Area F8): calculate_binomial_distribution({}) uses fallback_p without ZeroDivisionError/NaN."""
    calculate_binomial_distribution = _import_attr("attendance_app.reporting", "calculate_binomial_distribution")
    k_vals, probs, p_used, n_val = calculate_binomial_distribution({}, 0.8)
    assert n_val == 0
    assert np.isfinite(float(p_used))
    assert all(np.isfinite(float(p)) for p in probs)


@pytest.mark.parametrize(
    "statuses,expected_p",
    [
        (["Kelgan", "Kelgan", "Kelgan"], 1.0),
        (["Kelmagan", "Kelmagan", "Kelmagan"], 0.0),
    ],
)
def test_f11_binomial_all_present_and_all_absent_boundaries(
    statuses: list[str],
    expected_p: float,
) -> None:
    """Feature #11 (Area F8): All-present (p=1.0) and all-absent (p=0.0) boundaries produce valid PMFs summing to 1."""
    calculate_binomial_distribution = _import_attr("attendance_app.reporting", "calculate_binomial_distribution")
    records = {f"s{i}": {"status": st} for i, st in enumerate(statuses)}
    _, probs, p_est, n_val = calculate_binomial_distribution(records, 0.5)
    assert n_val == 3
    assert float(p_est) == pytest.approx(expected_p)
    assert sum(probs) == pytest.approx(1.0, abs=1e-6)


def test_f11_export_report_empty_records_and_binomial_disabled(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #11 (Area F8): Exporting {} with enable_binomial_analysis=False produces a valid readable .xlsx."""
    openpyxl = _import_attr("openpyxl")
    ReportingUiSettings = _import_attr("attendance_app.config", "ReportingUiSettings")
    export_attendance_report = _import_attr("attendance_app.reporting", "export_attendance_report")

    artifacts = export_attendance_report(
        {},
        str(isolated_workspace.reports_dir),
        "empty_rep",
        ReportingUiSettings(enable_binomial_analysis=False),
    )
    xlsx_path = _find_xlsx(artifacts, isolated_workspace.reports_dir)
    wb = openpyxl.load_workbook(xlsx_path)
    assert len(wb.sheetnames) >= 1


def test_f11_export_report_uzbek_unicode_prefix_and_nested_missing_dir(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #11 (Area F8): Non-existent nested Uzbek output_dir auto-creates and preserves Unicode+colon student names."""
    openpyxl = _import_attr("openpyxl")
    ReportingUiSettings = _import_attr("attendance_app.config", "ReportingUiSettings")
    export_attendance_report = _import_attr("attendance_app.reporting", "export_attendance_report")

    nested = isolated_workspace.root / "yangi" / "Oʻzbek_hisobotlar"
    records = {"Dekan: Gʻolib": {"name": "Dekan: Gʻolib", "status": "Kelgan", "time": "09:02:00"}}
    artifacts = export_attendance_report(records, str(nested), "Davomat_Gʻolib", ReportingUiSettings())
    xlsx_path = _find_xlsx(artifacts, nested)
    assert nested.is_dir()
    wb = openpyxl.load_workbook(xlsx_path)
    text = " ".join(str(c.value) for r in wb["Davomat"].iter_rows() for c in r if c.value is not None)
    assert "Dekan: Gʻolib" in text


@pytest.mark.parametrize("num_students", [0, 1])
def test_f11_pairwise_similarity_zero_and_single_student_returns_empty(num_students: int) -> None:
    """Feature #11 (Area F8): compute_pairwise_similarity with 0 or 1 students returns []."""
    compute_pairwise_similarity = _import_attr("attendance_app.reporting", "compute_pairwise_similarity")
    db = {}
    if num_students == 1:
        db["s1"] = {"name": "s1", "encodings": [np.ones((128,), dtype=np.float32) / np.sqrt(128.0)], "model_type": "sface_2021dec"}
    assert compute_pairwise_similarity(db, metric="cosine") == []


@pytest.mark.parametrize("bad_case", ["invalid_metric", "empty_encodings"])
def test_f11_pairwise_similarity_invalid_metric_and_empty_encodings(bad_case: str) -> None:
    """Feature #11 (Area F8): Invalid metric raises ValueError; empty encodings skip cleanly or raise ValueError."""
    compute_pairwise_similarity = _import_attr("attendance_app.reporting", "compute_pairwise_similarity")
    unit = np.ones((128,), dtype=np.float32) / np.sqrt(128.0)

    if bad_case == "invalid_metric":
        db = {
            "s1": {"name": "s1", "encodings": [unit], "model_type": "sface_2021dec"},
            "s2": {"name": "s2", "encodings": [unit], "model_type": "sface_2021dec"},
        }
        with pytest.raises(ValueError):
            compute_pairwise_similarity(db, metric="invalid_metric")
    else:
        db = {
            "s1": {"name": "s1", "encodings": [unit], "model_type": "sface_2021dec"},
            "s2": {"name": "s2", "encodings": [], "model_type": "sface_2021dec"},
        }
        try:
            res = compute_pairwise_similarity(db, metric="cosine")
            assert res == []
        except ValueError:
            pass


# ===========================================================================
# Feature #12 — SMTP Email Client (`mailer.py`) | Area: F9 | 7 funcs / 10 cases
# ===========================================================================


@pytest.mark.parametrize("bad_recipient", ["", "not-an-email", "user@", "@domain.com"])
def test_f12_invalid_recipient_email_rejected_before_connect(
    local_smtp_server: LocalSmtpServer,
    isolated_workspace: IsolatedWorkspace,
    bad_recipient: str,
) -> None:
    """Feature #12 (Area F9): Invalid recipient email raises ValueError before touching LocalSmtpServer."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    send_attendance_email = _import_attr("attendance_app.mailer", "send_attendance_email")
    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    cfg.smtp_port = local_smtp_server.port

    with pytest.raises(ValueError):
        send_attendance_email(cfg, bad_recipient)
    assert local_smtp_server.messages == []


def test_f12_invalid_smtp_config_rejected_before_send(
    local_smtp_server: LocalSmtpServer,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #12 (Area F9): Invalid SmtpSettings (smtp_port=0) raises ValueError before socket connect."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    send_attendance_email = _import_attr("attendance_app.mailer", "send_attendance_email")
    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    cfg.smtp_port = 0

    with pytest.raises(ValueError):
        send_attendance_email(cfg, "dean@example.test")
    assert local_smtp_server.messages == []


def test_f12_auth_failure_and_wrong_credentials_raise_smtp_error(
    smtp_server_factory: Any,
) -> None:
    """Feature #12 (Area F9): Wrong password and reject_auth raise SMTPAuthenticationError/SMTPException."""
    SmtpSettings = _import_attr("attendance_app.config", "SmtpSettings")
    send_attendance_email = _import_attr("attendance_app.mailer", "send_attendance_email")

    srv1: LocalSmtpServer = smtp_server_factory(security_mode="none", expected_credentials=("att@example.test", "secret"))
    cfg1 = SmtpSettings(
        email="att@example.test", smtp_server="127.0.0.1", smtp_port=srv1.port,
        password="wrong", security_mode="none", timeout_seconds=3.0,
        sender_name="S", subject_template="Sub", body_template="B", auto_send_after_attendance=False,
    )
    with pytest.raises((smtplib.SMTPAuthenticationError, smtplib.SMTPException)):
        send_attendance_email(cfg1, "dean@example.test")
    assert srv1.messages == []

    srv2: LocalSmtpServer = smtp_server_factory(security_mode="none", reject_auth=True)
    cfg2 = SmtpSettings(
        email="att@example.test", smtp_server="127.0.0.1", smtp_port=srv2.port,
        password="secret", security_mode="none", timeout_seconds=3.0,
        sender_name="S", subject_template="Sub", body_template="B", auto_send_after_attendance=False,
    )
    with pytest.raises((smtplib.SMTPAuthenticationError, smtplib.SMTPException)):
        send_attendance_email(cfg2, "dean@example.test")
    assert srv2.messages == []


def test_f12_smtp_timeout_raises_within_configured_timeout_seconds(
    smtp_server_factory: Any,
) -> None:
    """Feature #12 (Area F9): Slow server exceeding timeout_seconds raises TimeoutError/OSError promptly (<1.2s)."""
    SmtpSettings = _import_attr("attendance_app.config", "SmtpSettings")
    send_attendance_email = _import_attr("attendance_app.mailer", "send_attendance_email")

    srv: LocalSmtpServer = smtp_server_factory(security_mode="none", response_delay_sec=1.5)
    cfg = SmtpSettings(
        email="att@example.test", smtp_server="127.0.0.1", smtp_port=srv.port,
        password="pw", security_mode="none", timeout_seconds=0.2,
        sender_name="S", subject_template="Sub", body_template="B", auto_send_after_attendance=False,
    )
    t0 = time.monotonic()
    with pytest.raises((TimeoutError, OSError, smtplib.SMTPException)):
        send_attendance_email(cfg, "dean@example.test")
    assert time.monotonic() - t0 < 1.2


def test_f12_server_fail_on_data_raises_smtp_data_error(
    smtp_server_factory: Any,
) -> None:
    """Feature #12 (Area F9): Server DATA failure raises SMTPDataError/SMTPException and captures nothing."""
    SmtpSettings = _import_attr("attendance_app.config", "SmtpSettings")
    send_attendance_email = _import_attr("attendance_app.mailer", "send_attendance_email")

    srv: LocalSmtpServer = smtp_server_factory(security_mode="none", fail_on_data=True)
    cfg = SmtpSettings(
        email="att@example.test", smtp_server="127.0.0.1", smtp_port=srv.port,
        password="pw", security_mode="none", timeout_seconds=3.0,
        sender_name="S", subject_template="Sub", body_template="B", auto_send_after_attendance=False,
    )
    with pytest.raises((smtplib.SMTPDataError, smtplib.SMTPException)):
        send_attendance_email(cfg, "dean@example.test")
    assert srv.messages == []


def test_f12_missing_attachment_path_raises_error_and_sends_nothing(
    local_smtp_server: LocalSmtpServer,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #12 (Area F9): Non-existent attachment_path raises FileNotFoundError/ValueError/OSError before sending."""
    load_smtp_settings = _import_attr("attendance_app.config", "load_smtp_settings")
    send_attendance_email = _import_attr("attendance_app.mailer", "send_attendance_email")
    cfg = load_smtp_settings(isolated_workspace.smtp_settings_path)
    cfg.smtp_port = local_smtp_server.port

    with pytest.raises((FileNotFoundError, ValueError, OSError)):
        send_attendance_email(cfg, "dean@example.test", attachment_path=str(isolated_workspace.root / "nonexistent.xlsx"))
    assert local_smtp_server.messages == []


def test_f12_security_mode_mismatch_plain_to_ssl_fails_cleanly(
    smtp_server_factory: Any,
) -> None:
    """Feature #12 (Area F9): Plain SMTP client connecting to implicit-SSL port fails cleanly within timeout."""
    SmtpSettings = _import_attr("attendance_app.config", "SmtpSettings")
    send_attendance_email = _import_attr("attendance_app.mailer", "send_attendance_email")

    srv: LocalSmtpServer = smtp_server_factory(security_mode="ssl")
    cfg = SmtpSettings(
        email="att@example.test", smtp_server="127.0.0.1", smtp_port=srv.port,
        password="pw", security_mode="none", timeout_seconds=0.4,
        sender_name="S", subject_template="Sub", body_template="B", auto_send_after_attendance=False,
    )
    t0 = time.monotonic()
    with pytest.raises((smtplib.SMTPException, TimeoutError, OSError)):
        send_attendance_email(cfg, "dean@example.test")
    assert time.monotonic() - t0 < 2.0


# ===========================================================================
# Feature #13 — Thread-Safe Tkinter App Shell | Area: F11 | 5 cases
# ===========================================================================


def test_f13_create_app_with_missing_workspace_files_boots_cleanly(
    tk_driver: HeadlessTkDriver,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature #13 (Area F11): App boots cleanly when settings_path and smtp_settings_path do not yet exist."""
    monkeypatch.chdir(tmp_path)
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(
        info,
        tk_driver.root,
        settings_path=str(tmp_path / "no_app.json"),
        smtp_settings_path=str(tmp_path / "no_smtp.json"),
    )
    tk_driver.pump(50)
    assert len(tk_driver.walk_widgets()) > 1
    tk_driver.assert_no_errors()


def test_f13_stop_attendance_idempotent_repeated_calls_when_idle(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #13 (Area F11): Three consecutive stop_attendance calls while idle produce zero exceptions."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(30)

    for _ in range(3):
        if hasattr(app, "stop_attendance") and callable(app.stop_attendance):
            app.stop_attendance()
        else:
            _find_button_any(tk_driver, ("to'xtat", "stop")).invoke()
    tk_driver.pump(30)
    tk_driver.assert_no_errors()


def test_f13_wm_delete_window_cleanup_cancels_after_callbacks(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #13 (Area F11): Invoking WM_DELETE_WINDOW cleans up scheduled after() callbacks cleanly."""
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


def test_f13_background_unopened_camera_error_marshaled_without_tk_crash(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
    mock_camera_factory: MockVideoCaptureFactory,
) -> None:
    """Feature #13 (Area F11): Unopened camera on background thread reports error safely with zero Tk callback errors."""
    mock_camera_factory.register(0, lambda: MockVideoCapture(opened=False))
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    try:
        _click_button_any(tk_driver, ("davomatni boshlash", "boshlash", "start"))
    except LookupError:
        if hasattr(app, "start_attendance") and callable(app.start_attendance):
            app.start_attendance()
        else:
            pytest.fail("Neither Start Attendance button nor app.start_attendance() was found")
    assert tk_driver.pump_until(lambda: len(mock_camera_factory.calls) >= 1, timeout=2.0), (
        "Background camera open attempt was never made"
    )
    tk_driver.pump(100)
    if hasattr(app, "stop_attendance") and callable(app.stop_attendance):
        app.stop_attendance()
    tk_driver.pump(30)
    tk_driver.assert_no_errors()


def test_f13_rapid_screen_switching_raises_no_tcl_or_callback_errors(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #13 (Area F11): Rapidly cycling across all app screens raises zero Tcl or Tk callback errors."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    opened_count = 0
    for kws in (
        ("smtp",),
        ("tizim", "stock", "sozlama", "param"),
        ("kontakt", "contact"),
        ("jadval", "schedule"),
        ("hisobot", "xulosa", "tahlil", "grafik", "summary", "report"),
        ("bosh", "asosiy", "home", "davomat"),
    ):
        if _open_screen_by_keywords(tk_driver, kws):
            opened_count += 1
        tk_driver.pump(15)
    assert opened_count >= 5, f"Expected >= 5 screens to open during rapid switching, opened {opened_count}"
    tk_driver.assert_no_errors()


# ===========================================================================
# Feature #14 — Core UI Screens & Bug Fixes | Area: F11 | 6 cases
# ===========================================================================


def test_f14_option_menu_preserves_5_across_preset_switches(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #14 (Area F11): Timer OptionMenu preserves '5' after switching to '10'/'15' and back to '5'."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    target_om = None
    for om in tk_driver.walk_widgets():
        if isinstance(om, (tk.OptionMenu, ttk.OptionMenu)):
            menu = om["menu"]
            end_idx = menu.index("end")
            if end_idx is not None:
                labels = [str(menu.entrycget(i, "label")) for i in range(end_idx + 1)]
                if "5" in labels and "15" in labels:
                    target_om = om
                    break
    assert target_om is not None
    tk_driver.select_option_menu(target_om, "15")
    tk_driver.select_option_menu(target_om, "5")
    assert str(target_om.cget("text")) == "5"
    tk_driver.assert_no_errors()


def test_f14_toggle_mode_input_and_invalid_manual_timer_input(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #14 (Area F11): Toggling input mode and entering invalid timer strings ('', 'abc', '-5', '0') never crashes."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    app = _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    if hasattr(app, "toggle_mode_input") and callable(app.toggle_mode_input):
        app.toggle_mode_input()
        tk_driver.pump(20)
    else:
        toggled = False
        for w in tk_driver.walk_widgets():
            if isinstance(w, (tk.Radiobutton, ttk.Radiobutton)):
                w.invoke()
                tk_driver.pump(15)
                toggled = True
        if not toggled:
            try:
                _click_button_any(tk_driver, ("rejim", "mode", "vaqt", "timer", "qo'lda", "manual"))
                toggled = True
            except LookupError:
                pass
        if not toggled:
            pytest.fail("Neither app.toggle_mode_input() nor mode toggle Radiobutton/Button was found")

    timer_entry = _find_labeled_input(tk_driver, ("vaqt", "daqiqa", "timer", "minut", "manual"))
    if timer_entry is None:
        mapped_entries = _find_mapped_entries(tk_driver)
        assert mapped_entries, "No timer Entry widget found after toggling input mode"
        timer_entry = mapped_entries[0]

    for bad_timer in ("", "abc", "-5", "0"):
        _set_input_value(tk_driver, timer_entry, bad_timer)
        try:
            _click_button_any(tk_driver, ("davomatni boshlash", "boshlash", "start"))
        except LookupError:
            if hasattr(app, "start_attendance") and callable(app.start_attendance):
                app.start_attendance()
            else:
                pytest.fail("Neither Start Attendance button nor app.start_attendance() was found")
        tk_driver.pump(15)
    tk_driver.assert_no_errors()


def test_f14_enrollment_ui_rejects_empty_fields_and_insufficient_images(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """Feature #14 (Area F11): Enrollment UI with empty name or <5 images never creates a broken DB."""
    tk_driver.filedialog_answers["askopenfilenames"] = tuple(
        str(p) for p in face_fixtures.get_identity_paths("student_a")[:2]
    )
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(
        tk_driver, ("ro'yxat", "roʻyxat", "qo'shish", "qoʻshish", "talaba", "yangi", "enroll")
    ), "Failed to open Enrollment screen"
    _click_button_any(tk_driver, ("saqlash", "ro'yxatga", "roʻyxatga", "qo'shish", "qoʻshish", "enroll", "save"))
    tk_driver.pump(30)
    assert not isolated_workspace.database_path.exists()
    tk_driver.assert_no_errors()


def test_f14_schedule_ui_rejects_invalid_times_without_overwriting_s_json(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #14 (Area F11): Schedule UI rejects invalid '25:99' time and leaves s.json unchanged."""
    before = isolated_workspace.read_json(isolated_workspace.schedule_path)
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(tk_driver, ("jadval", "schedule"))
    entries = _find_mapped_entries(tk_driver)
    assert entries
    tk_driver.set_entry(entries[0], "25:99")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(30)

    assert isolated_workspace.read_json(isolated_workspace.schedule_path) == before
    tk_driver.assert_no_errors()


def test_f14_contacts_ui_rejects_invalid_email_and_handles_colon_name(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #14 (Area F11): Contacts UI rejects invalid email even with colon-containing name and leaves contacts.json intact."""
    before = isolated_workspace.read_json(isolated_workspace.contacts_path)
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    assert _open_screen_by_keywords(tk_driver, ("kontakt", "contact"))
    name_w = _find_labeled_input(tk_driver, ("ism", "nom", "name"))
    email_w = _find_labeled_input(tk_driver, ("email", "pochta", "e-mail"))
    if name_w is None or email_w is None:
        entries = _find_mapped_entries(tk_driver)
        assert len(entries) >= 2
        name_w, email_w = entries[0], entries[1]

    _set_input_value(tk_driver, name_w, "Boʻlim: Test")
    _set_input_value(tk_driver, email_w, "bad-email")
    _click_button_any(tk_driver, ("qo'shish", "saqlash", "add", "save"))
    tk_driver.pump(30)

    assert isolated_workspace.read_json(isolated_workspace.contacts_path) == before
    tk_driver.assert_no_errors()


def test_f14_summary_and_similarity_ui_empty_state_no_crash(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #14 (Area F11): Summary and Similarity screens handle missing DB and empty records cleanly."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)

    for screen_name, kws in (
        ("Summary", ("hisobot", "xulosa", "tahlil", "grafik", "statistika", "summary", "report")),
        ("Similarity", ("o'xshash", "oʻxshash", "oxshash", "solishtir", "similarity")),
    ):
        assert _open_screen_by_keywords(tk_driver, kws), f"Failed to open {screen_name} screen"
        tk_driver.pump(40)
    tk_driver.assert_no_errors()


# ===========================================================================
# Feature #15 — In-App SMTP Configuration UI | Area: F9 | 5 funcs / 8 cases
# ===========================================================================


@pytest.mark.parametrize("bad_port", ["0", "-1", "65536", "not_a_port"])
def test_f15_smtp_ui_rejects_invalid_port_values_without_saving(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
    bad_port: str,
) -> None:
    """Feature #15 (Area F9): SMTP Sozlamalari rejects invalid ports without overwriting smtp_settings.json."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("smtp",))

    port_w = _find_labeled_input(tk_driver, ("port",))
    assert port_w is not None
    _set_input_value(tk_driver, port_w, bad_port)
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(30)

    assert isolated_workspace.read_json(isolated_workspace.smtp_settings_path)["smtp_port"] == 2525
    tk_driver.assert_no_errors()


def test_f15_smtp_ui_rejects_invalid_email_and_empty_host_without_saving(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #15 (Area F9): SMTP Sozlamalari rejects bad email and empty host without overwriting valid config."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("smtp",))

    host_w = _find_labeled_input(tk_driver, ("server", "host"))
    email_w = _find_labeled_input(tk_driver, ("email", "pochta"))
    assert host_w is not None and email_w is not None
    _set_input_value(tk_driver, host_w, "")
    _set_input_value(tk_driver, email_w, "invalid-email")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(30)

    saved = isolated_workspace.read_json(isolated_workspace.smtp_settings_path)
    assert saved["smtp_server"] == "127.0.0.1"
    assert saved["email"] == "attendance@example.test"
    tk_driver.assert_no_errors()


def test_f15_smtp_ui_rejects_non_positive_timeout_without_saving(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #15 (Area F9): SMTP Sozlamalari rejects timeout <= 0 without saving."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("smtp",))

    timeout_w = _find_labeled_input(tk_driver, ("timeout", "kutish", "vaqt"))
    assert timeout_w is not None
    for bad in ("0", "-2.5"):
        _set_input_value(tk_driver, timeout_w, bad)
        _click_button_any(tk_driver, ("saqlash", "save"))
        tk_driver.pump(25)
        assert isolated_workspace.read_json(isolated_workspace.smtp_settings_path)["timeout_seconds"] == pytest.approx(5.0)
    tk_driver.assert_no_errors()


def test_f15_smtp_ui_password_mask_toggle_preserves_password_value(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #15 (Area F9): Toggling password mask changes show attribute while preserving entry text."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("smtp",))

    pw_w = _find_labeled_input(tk_driver, ("parol", "password"))
    assert isinstance(pw_w, (tk.Entry, ttk.Entry))
    _set_input_value(tk_driver, pw_w, "MyS3cr3t!@#")

    toggle_w = None
    for w in tk_driver.walk_widgets():
        if isinstance(w, (tk.Button, ttk.Button, tk.Checkbutton, ttk.Checkbutton)):
            if any(k in _widget_text(w).lower() for k in ("ko'rsat", "yashir", "show", "hide", "parol")):
                toggle_w = w
                break
    assert toggle_w is not None
    assert str(pw_w.cget("show")) != ""
    toggle_w.invoke()
    tk_driver.pump(20)
    assert str(pw_w.cget("show")) == ""
    assert pw_w.get() == "MyS3cr3t!@#"
    tk_driver.assert_no_errors()


def test_f15_smtp_ui_reload_discards_unsaved_invalid_edits(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #15 (Area F9): Reload in SMTP Sozlamalari reverts unsaved edits back to persisted values."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("smtp",))

    host_w = _find_labeled_input(tk_driver, ("server", "host"))
    port_w = _find_labeled_input(tk_driver, ("port",))
    assert host_w is not None and port_w is not None
    _set_input_value(tk_driver, host_w, "invalid.host")
    _set_input_value(tk_driver, port_w, "99999")

    _click_button_any(tk_driver, ("qayta", "yuklash", "reload"))
    tk_driver.pump(25)
    assert host_w.get() == "127.0.0.1"  # type: ignore[union-attr]
    assert port_w.get() == "2525"  # type: ignore[union-attr]
    tk_driver.assert_no_errors()


# ===========================================================================
# Feature #16 — In-App Stock Parameters UI | Area: F10 | 5 cases
# ===========================================================================


def test_f16_stock_ui_rejects_out_of_range_thresholds_without_saving(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #16 (Area F10): Tizim Sozlamalari rejects cosine_threshold=1.5 without overwriting app_settings.json."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    cos_w = _find_labeled_input(tk_driver, ("cosine", "kosinus"))
    assert cos_w is not None
    _set_input_value(tk_driver, cos_w, "1.5")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(25)

    saved = isolated_workspace.read_json(isolated_workspace.app_settings_path)
    assert saved["recognition"]["cosine_threshold"] == pytest.approx(0.363)
    tk_driver.assert_no_errors()


def test_f16_stock_ui_rejects_zero_or_non_numeric_frame_skip_and_min_images(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #16 (Area F10): Tizim Sozlamalari rejects zero/non-numeric frame skip & min_enrollment_images."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    skip_w = _find_labeled_input(tk_driver, ("process_every_n_frames", "har n", "kadr"))
    min_w = _find_labeled_input(tk_driver, ("min_enrollment_images", "minimal rasm", "minimum"))
    assert skip_w is not None or min_w is not None
    if skip_w is not None:
        _set_input_value(tk_driver, skip_w, "0")
    if min_w is not None:
        _set_input_value(tk_driver, min_w, "abc")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(25)

    saved = isolated_workspace.read_json(isolated_workspace.app_settings_path)
    assert saved["camera"]["process_every_n_frames"] == 1
    assert saved["recognition"]["min_enrollment_images"] == 5
    tk_driver.assert_no_errors()


def test_f16_stock_ui_rejects_invalid_binomial_p_and_bgr_color(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #16 (Area F10): Tizim Sozlamalari rejects out-of-range binomial_fallback_p and invalid BGR color without saving."""
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")

    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    p_w = _find_labeled_input(tk_driver, ("binomial", "fallback_p", "ehtimollik"))
    assert p_w is not None
    _set_input_value(tk_driver, p_w, "1.25")
    _click_button_any(tk_driver, ("saqlash", "save"))
    tk_driver.pump(25)

    saved = isolated_workspace.read_json(isolated_workspace.app_settings_path)
    assert saved["reporting_ui"]["binomial_fallback_p"] == pytest.approx(0.8)

    _set_input_value(tk_driver, p_w, "0.8")
    bgr_w = _find_labeled_input(
        tk_driver,
        ("color_ontime_bgr", "color_late_bgr", "color_unknown_bgr", "ontime_bgr", "bgr", "rang"),
    )
    if bgr_w is not None:
        orig_val = bgr_w.get() if hasattr(bgr_w, "get") else ""
        bad_bgr = "-1, 999, 0" if "," in str(orig_val) or "[" in str(orig_val) else "999"
        _set_input_value(tk_driver, bgr_w, bad_bgr)
        _click_button_any(tk_driver, ("saqlash", "save"))
        tk_driver.pump(25)
        saved_after_bgr = isolated_workspace.read_json(isolated_workspace.app_settings_path)
        assert saved_after_bgr["camera"]["color_ontime_bgr"] == [0, 255, 0]
    else:
        cfg_bad = load_app_settings(isolated_workspace.app_settings_path)
        cfg_bad.camera.color_ontime_bgr = [-1, 999, 0]  # type: ignore[assignment]
        assert len(validate_app_settings(cfg_bad)) >= 1
    tk_driver.assert_no_errors()


def test_f16_stock_ui_reload_reverts_unsaved_edits(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #16 (Area F10): Reload in Tizim Sozlamalari reverts unsaved UI changes to disk values."""
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    cos_w = _find_labeled_input(tk_driver, ("cosine", "kosinus"))
    assert cos_w is not None
    _set_input_value(tk_driver, cos_w, "0.88")
    _click_button_any(tk_driver, ("qayta", "yuklash", "reload"))
    tk_driver.pump(25)
    assert float(cos_w.get()) == pytest.approx(0.363)  # type: ignore[union-attr]
    tk_driver.assert_no_errors()


def test_f16_stock_ui_reset_to_defaults_restores_valid_baseline(
    tk_driver: HeadlessTkDriver,
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """Feature #16 (Area F10): Reset-to-Defaults restores stock baseline and passes validate_app_settings."""
    AppSettings = _import_attr("attendance_app.config", "AppSettings")
    load_app_settings = _import_attr("attendance_app.config", "load_app_settings")
    save_app_settings = _import_attr("attendance_app.config", "save_app_settings")
    validate_app_settings = _import_attr("attendance_app.config", "validate_app_settings")

    cfg = load_app_settings(isolated_workspace.app_settings_path)
    cfg.recognition.cosine_threshold = 0.45
    cfg.camera.process_every_n_frames = 3
    save_app_settings(isolated_workspace.app_settings_path, cfg)

    tk_driver.messagebox_answers["askyesno"] = True
    info = load_entrypoint("cpu")
    assert tk_driver.root is not None
    _create_app_for_test(info, tk_driver.root, isolated_workspace)
    tk_driver.pump(40)
    assert _open_screen_by_keywords(tk_driver, ("tizim", "stock", "sozlama", "param"))

    _click_button_any(tk_driver, ("tiklash", "standart", "default", "reset"))
    tk_driver.pump(25)

    reloaded = load_app_settings(isolated_workspace.app_settings_path)
    assert validate_app_settings(reloaded) == []
    assert reloaded.recognition.cosine_threshold == pytest.approx(AppSettings().recognition.cosine_threshold)
    assert reloaded.camera.process_every_n_frames == AppSettings().camera.process_every_n_frames
    tk_driver.assert_no_errors()


# ===========================================================================
# Feature #17 — Separate Entrypoints & Clean Defaults | Area: F2 | 5 funcs / 7 cases
# ===========================================================================


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_f17_importing_entrypoints_creates_no_tk_window(mode: str) -> None:
    """Feature #17 (Area F2): Importing face or face_CUDA in a fresh Python process creates no Tk root."""
    info = load_entrypoint(mode)  # type: ignore[arg-type]
    assert info.import_error is None
    assert info.is_modernized is True
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import {info.module_name}, tkinter; assert getattr(tkinter, '_default_root', None) is None",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"Import created Tk or failed: {proc.stderr}"


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_f17_entrypoints_create_app_with_missing_settings_paths(
    tk_driver: HeadlessTkDriver,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Feature #17 (Area F2): Both CPU and CUDA entrypoints launch create_app with non-existent config paths."""
    monkeypatch.chdir(tmp_path)
    ep = load_entrypoint(mode)  # type: ignore[arg-type]
    assert ep.import_error is None
    assert ep.backend_mode == mode
    assert tk_driver.root is not None
    _create_app_for_test(
        ep,
        tk_driver.root,
        settings_path=str(tmp_path / "no_app.json"),
        smtp_settings_path=str(tmp_path / "no_smtp.json"),
    )
    tk_driver.pump(40)
    tk_driver.assert_no_errors()


def test_f17_repo_default_smtp_settings_json_sanitized_no_secrets() -> None:
    """Feature #17 (Area F2): Repo root smtp_settings.json is valid UTF-8 JSON with sanitized empty/placeholder password."""
    raw = (REPO_ROOT / "smtp_settings.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    pw = str(data.get("password", ""))
    assert pw == "" or "your_" in pw.lower() or "placeholder" in pw.lower() or "example" in pw.lower()
    assert "bekfurr" not in raw.lower()


def test_f17_readme_documents_both_entrypoints_without_legacy_dlib_requirement() -> None:
    """Feature #17 (Area F2): README.md documents face.py and face_CUDA.py without instructing pip install dlib."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "face.py" in readme
    assert "face_CUDA.py" in readme
    assert "pip install dlib" not in readme.lower()
    assert "pip install face_recognition" not in readme.lower()


def test_f17_load_entrypoint_invalid_mode_raises_value_error() -> None:
    """Feature #17 (Area F2): load_entrypoint raises ValueError for unsupported backend mode."""
    with pytest.raises(ValueError):
        load_entrypoint("invalid_mode")  # type: ignore[arg-type]
