"""Tier 3 E2E Pairwise Cross-Feature Tests (`tests/e2e/test_tier3_pairwise.py`).

Opaque-box pairwise combination tests derived strictly from ``ORIGINAL_REQUEST.md``
and ``PROJECT.md`` (``## Feature Inventory`` #1-#17 & ``## Interface Contracts``).

All imports of ``face``, ``face_CUDA``, and ``attendance_app.*`` are strictly lazy
inside test execution helpers so ``pytest --collect-only`` remains collection-safe.
"""

from __future__ import annotations

import datetime as dt
import gc
import hashlib
import importlib
import inspect
import math
import smtplib
import threading
import time
import tkinter as tk
import zipfile
from pathlib import Path
from tkinter import ttk
from types import SimpleNamespace
from typing import Any, Literal, Sequence

import cv2
import numpy as np
import openpyxl
import pytest

from tests.e2e.helpers import (
    REPO_ROOT,
    EntrypointInfo,
    FaceFixtureGenerator,
    HeadlessTkDriver,
    IsolatedWorkspace,
    LocalSmtpServer,
    MockVideoCapture,
    MockVideoCaptureFactory,
    load_entrypoint,
)

pytestmark = pytest.mark.tier3


# ---------------------------------------------------------------------------
# Lazy Module & Entrypoint Loaders (Collection-Safe)
# ---------------------------------------------------------------------------


def _require_entrypoint(mode: Literal["cpu", "cuda"]) -> EntrypointInfo:
    info = load_entrypoint(mode)
    if not info.is_modernized:
        pytest.fail(
            f"Entrypoint {info.module_name} ({mode}) is not modernized/importable: "
            f"import_error={info.import_error!r}, backend_mode={info.backend_mode!r}"
        )
    return info


def _import_core() -> SimpleNamespace:
    names = (
        "config",
        "storage",
        "recognition",
        "attendance",
        "reporting",
        "mailer",
    )
    loaded: dict[str, Any] = {}
    for name in names:
        mod_name = f"attendance_app.{name}"
        try:
            loaded[name] = importlib.import_module(mod_name)
        except Exception as exc:
            pytest.fail(f"Failed to lazily import {mod_name}: {type(exc).__name__}: {exc}")
    return SimpleNamespace(**loaded)


# ---------------------------------------------------------------------------
# Opaque-Box App Launch, Storage, Reporting & UI Interaction Helpers
# ---------------------------------------------------------------------------


def _snapshot_repo_files() -> dict[Path, str | None]:
    targets = (
        REPO_ROOT / "smtp_settings.json",
        REPO_ROOT / "contacts.json",
        REPO_ROOT / "s.json",
        REPO_ROOT / "face_database.npy",
    )
    snap: dict[Path, str | None] = {}
    for p in targets:
        snap[p] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return snap


def _assert_repo_unmodified(snapshot: dict[Path, str | None]) -> None:
    for path, expected_hash in snapshot.items():
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        assert actual_hash == expected_hash, f"Repo root file mutated during E2E test: {path}"


def _launch_app(
    info: EntrypointInfo,
    driver: HeadlessTkDriver,
    ws: IsolatedWorkspace,
    **extra_overrides: Any,
) -> Any:
    assert info.create_app is not None
    assert driver.root is not None
    sig = inspect.signature(info.create_app)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, Any] = {}
    if "root" in params or accepts_varkw:
        kwargs["root"] = driver.root
    if "settings_path" in params or accepts_varkw:
        kwargs["settings_path"] = str(ws.app_settings_path)
    if "smtp_settings_path" in params or accepts_varkw:
        kwargs["smtp_settings_path"] = str(ws.smtp_settings_path)

    for k, v in extra_overrides.items():
        if k in params or accepts_varkw:
            kwargs[k] = v

    app = info.create_app(**kwargs)
    driver.pump(60)
    driver.assert_no_errors()
    return app


def _db_load(
    face_db_store: Any, path: Path | str, *, allow_legacy: bool = False
) -> dict[str, Any]:
    try:
        return face_db_store.load(str(path), allow_legacy=allow_legacy)
    except TypeError:
        return face_db_store().load(str(path), allow_legacy=allow_legacy)


def _db_save(face_db_store: Any, path: Path | str, data: dict[str, Any]) -> None:
    try:
        face_db_store.save(str(path), data)
    except TypeError:
        face_db_store().save(str(path), data)


def _db_is_legacy(face_db_store: Any, data: dict[str, Any]) -> bool:
    try:
        return bool(face_db_store.is_legacy_dlib_db(data))
    except TypeError:
        return bool(face_db_store().is_legacy_dlib_db(data))


def _enroll_identities(
    core: SimpleNamespace,
    ws: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    identities: Sequence[str],
    backend: str = "cpu",
    max_images: int = 5,
) -> tuple[Any, dict[str, Any]]:
    cfg = core.config.load_app_settings(str(ws.app_settings_path))
    engine = core.recognition.FaceEngine(cfg.recognition, requested_backend=backend)
    db: dict[str, Any] = {}
    for idx, ident in enumerate(identities):
        paths = [str(p) for p in face_fixtures.get_identity_paths(ident)[:max_images]]
        encodings, errors = engine.enroll_images(paths)
        assert len(encodings) >= min(max_images, cfg.recognition.min_enrollment_images), (
            f"Expected >= {cfg.recognition.min_enrollment_images} embeddings for {ident}, "
            f"got {len(encodings)}, errors={errors}"
        )
        db[ident] = {
            "name": ident,
            "surname": f"Student{idx}",
            "father_name": f"Otasining{idx}",
            "faculty": "IT",
            "direction": "SE",
            "group": "101",
            "encodings": encodings,
            "model_type": "sface_2021dec",
        }
    _db_save(core.storage.FaceDatabaseStore, ws.database_path, db)
    reloaded = _db_load(core.storage.FaceDatabaseStore, ws.database_path)
    return engine, reloaded


def _active_ontime_day_schedule(now: dt.datetime | None = None) -> dict[str, str]:
    """Return a valid ``start < late < end`` schedule active & on-time at ``now``."""
    ref = now or dt.datetime.now()
    now_min = ref.hour * 60 + ref.minute
    if now_min < 23 * 60 + 58:
        late_min = min(23 * 60 + 58, max(now_min + 2, now_min + 10))
        end_min = min(23 * 60 + 59, max(late_min + 1, now_min + 30))
        start_min = max(0, min(now_min - 5, late_min - 1))
    else:
        start_min = 23 * 60 + 55
        late_min = 23 * 60 + 58
        end_min = 23 * 60 + 59
    return {
        "start": f"{start_min // 60:02d}:{start_min % 60:02d}",
        "late": f"{late_min // 60:02d}:{late_min % 60:02d}",
        "end": f"{end_min // 60:02d}:{end_min % 60:02d}",
    }


def _make_attendance_session(
    core: SimpleNamespace,
    db: dict[str, Any],
    day_schedule: dict[str, str] | None = None,
    mark_absent_on_finish: bool = True,
    app_settings: Any = None,
    ref_date: dt.date | None = None,
) -> Any:
    cls = core.attendance.AttendanceSession
    sig = inspect.signature(cls)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    sched = day_schedule or _active_ontime_day_schedule()
    base_date = ref_date if ref_date is not None else dt.date.today()
    start_dt = dt.datetime.combine(base_date, dt.time.fromisoformat(sched["start"]))
    late_dt = dt.datetime.combine(base_date, dt.time.fromisoformat(sched["late"]))
    end_dt = dt.datetime.combine(base_date, dt.time.fromisoformat(sched["end"]))

    candidates: dict[str, Any] = {
        "database": db,
        "db": db,
        "enrolled_students": db,
        "students": db,
        "schedule": sched,
        "day_schedule": sched,
        "schedule_day": sched,
        "start_time": start_dt,
        "late_deadline": late_dt,
        "late_time": late_dt,
        "deadline": end_dt,
        "end_time": end_dt,
        "mark_absent_on_finish": mark_absent_on_finish,
        "settings": app_settings,
    }
    kwargs: dict[str, Any] = {}
    for name, param in params.items():
        if name in candidates and candidates[name] is not None:
            kwargs[name] = candidates[name]
        elif param.default is inspect.Parameter.empty and param.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            if "db" in name or "student" in name:
                kwargs[name] = db
    if accepts_varkw and not kwargs:
        kwargs["database"] = db
    return cls(**kwargs)


def _record_status(record: Any) -> str:
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        return str(record.get("status", record.get("holat", "")))
    for attr in ("status", "holat", "state"):
        val = getattr(record, attr, None)
        if val is not None:
            return str(val)
    return str(record)


def _decision_summary(decision: Any) -> tuple[bool, bool, str]:
    """Return ``(is_active, is_late, text_repr)`` from ``ScheduleDecision``."""
    is_active = getattr(decision, "is_active", None)
    if is_active is None:
        state_val = str(
            getattr(decision, "state", getattr(decision, "status", getattr(decision, "mode", "")))
        ).lower()
        is_active = state_val in {"active", "ontime", "on_time", "late", "running"}
    is_late = bool(getattr(decision, "is_late", False))
    if not is_late:
        state_val = str(getattr(decision, "state", getattr(decision, "status", ""))).lower()
        if "late" in state_val or "kech" in state_val:
            is_late = True
    return bool(is_active), is_late, repr(decision)


def _extract_report_paths(artifacts: Any, search_dir: Path) -> tuple[Path, Path | None]:
    excel_path: Path | None = None
    chart_path: Path | None = None
    if isinstance(artifacts, (str, Path)):
        excel_path = Path(artifacts)
    elif isinstance(artifacts, dict):
        for k in ("excel_path", "xlsx_path", "report_path", "excel"):
            if artifacts.get(k):
                excel_path = Path(artifacts[k])
                break
        for k in ("chart_path", "png_path", "image_path", "chart"):
            if artifacts.get(k):
                chart_path = Path(artifacts[k])
                break
    else:
        for attr in ("excel_path", "xlsx_path", "report_path", "excel"):
            val = getattr(artifacts, attr, None)
            if val:
                excel_path = Path(val)
                break
        for attr in ("chart_path", "png_path", "image_path", "chart"):
            val = getattr(artifacts, attr, None)
            if val:
                chart_path = Path(val)
                break

    if excel_path is None:
        found = sorted(search_dir.glob("*.xlsx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if found:
            excel_path = found[0]
    assert excel_path is not None and excel_path.is_file(), (
        f"Expected Excel report file from {artifacts!r} in {search_dir}"
    )
    return excel_path, chart_path


def _assert_valid_3sheet_excel_with_linechart(excel_path: Path) -> openpyxl.Workbook:
    wb = openpyxl.load_workbook(excel_path)
    assert {"Davomat", "Ehtimollik Tahlili", "ChartData"}.issubset(set(wb.sheetnames)), (
        f"Unexpected sheet names in {excel_path}: {wb.sheetnames}"
    )
    with zipfile.ZipFile(excel_path, "r") as zf:
        chart_xmls = [n for n in zf.namelist() if n.startswith("xl/charts/") and n.endswith(".xml")]
        assert chart_xmls, f"No embedded chart XML found in {excel_path}"
        combined_xml = b"".join(zf.read(n) for n in chart_xmls).decode("utf-8", errors="ignore")
        assert "lineChart" in combined_xml, "Expected LineChart XML element inside workbook"
    return wb


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {png_path}"
    ihdr_idx = data.find(b"IHDR")
    assert ihdr_idx != -1, f"Missing IHDR chunk in {png_path}"
    w = int.from_bytes(data[ihdr_idx + 4 : ihdr_idx + 8], "big")
    h = int.from_bytes(data[ihdr_idx + 8 : ihdr_idx + 12], "big")
    return w, h


def _active_containers(driver: HeadlessTkDriver) -> list[tk.Misc]:
    assert driver.root is not None
    toplevels = [
        w
        for w in driver.walk_widgets(driver.root)
        if isinstance(w, tk.Toplevel) and w is not driver.root
    ]
    containers: list[tk.Misc] = []
    for tl in reversed(toplevels):
        try:
            if tl.winfo_exists():
                containers.append(tl)
        except tk.TclError:
            pass
    containers.append(driver.root)
    return containers


def _click_any_button(
    driver: HeadlessTkDriver,
    aliases: Sequence[str],
    root_widget: tk.Misc | None = None,
) -> tk.Misc | None:
    containers = [root_widget] if root_widget is not None else _active_containers(driver)
    for container in containers:
        buttons = [
            w
            for w in driver.walk_widgets(container)
            if isinstance(w, (tk.Button, ttk.Button))
        ]
        for alias in aliases:
            al = alias.lower()
            for btn in buttons:
                try:
                    txt = str(btn.cget("text")).strip().lower()
                except tk.TclError:
                    continue
                if al in txt:
                    btn.invoke()
                    driver.pump(30)
                    return btn
        # Fallback: check ttk.Notebook tabs
        notebooks = [w for w in driver.walk_widgets(container) if isinstance(w, ttk.Notebook)]
        for nb in notebooks:
            for alias in aliases:
                al = alias.lower()
                for tab_id in nb.tabs():
                    tab_txt = str(nb.tab(tab_id, "text")).strip().lower()
                    if al in tab_txt:
                        nb.select(tab_id)
                        driver.pump(30)
                        return nb
    return None


def _open_screen(driver: HeadlessTkDriver, aliases: Sequence[str]) -> tk.Misc:
    widget = _click_any_button(driver, aliases)
    assert widget is not None, f"Could not find screen/button/tab matching {aliases}"
    driver.pump(40)
    return _active_containers(driver)[0]


def _get_widget_value(widget: tk.Misc) -> str:
    if isinstance(widget, (tk.Entry, ttk.Entry, tk.Spinbox, ttk.Spinbox)):
        return str(widget.get())
    if isinstance(widget, (tk.Checkbutton, ttk.Checkbutton)):
        if isinstance(widget, ttk.Checkbutton):
            try:
                return "1" if widget.instate(["selected"]) else "0"
            except tk.TclError:
                pass
        try:
            var_name = str(widget.cget("variable"))
            if var_name:
                return "1" if str(widget.getvar(var_name)) in {"1", "True", "true"} else "0"
        except tk.TclError:
            pass
    try:
        var_name = str(widget.cget("textvariable"))
        if var_name:
            return str(widget.getvar(var_name))
    except tk.TclError:
        pass
    return ""


def _set_input_widget(driver: HeadlessTkDriver, widget: tk.Misc, value: Any) -> None:
    if isinstance(widget, ttk.Combobox):
        driver.select_combobox(widget, str(value))
        return
    if isinstance(widget, (tk.OptionMenu, ttk.OptionMenu)):
        driver.select_option_menu(widget, str(value))
        return
    if isinstance(widget, (tk.Checkbutton, ttk.Checkbutton)):
        target = bool(value)
        current = _get_widget_value(widget) == "1"
        if current != target:
            widget.invoke()
            driver.pump(15)
        return
    if isinstance(widget, (tk.Entry, ttk.Entry, tk.Spinbox, ttk.Spinbox)):
        state = str(widget.cget("state")) if "state" in widget.keys() else "normal"
        if state == "readonly":
            widget.configure(state="normal")
        driver.set_entry(widget, str(value))  # type: ignore[arg-type]
        return
    raise TypeError(f"Unsupported input widget type: {type(widget).__name__}")


def _realize_all_tabs(driver: HeadlessTkDriver, container: tk.Misc) -> list[tuple[ttk.Notebook, Any]]:
    notebooks = [w for w in driver.walk_widgets(container) if isinstance(w, ttk.Notebook)]
    saved_tabs: list[tuple[ttk.Notebook, Any]] = []
    for nb in notebooks:
        try:
            saved_tabs.append((nb, nb.select()))
            for tab_id in nb.tabs():
                nb.select(tab_id)
                driver.pump(5)
        except tk.TclError:
            pass
    return saved_tabs


def _find_input_widget(
    driver: HeadlessTkDriver,
    label_aliases: Sequence[str],
    expected_values: Sequence[str] = (),
    input_types: tuple[type[tk.Misc], ...] = (
        tk.Entry,
        ttk.Entry,
        ttk.Combobox,
        tk.OptionMenu,
        ttk.OptionMenu,
        tk.Spinbox,
        ttk.Spinbox,
        tk.Checkbutton,
        ttk.Checkbutton,
    ),
    tab_aliases: Sequence[str] = (),
) -> tk.Misc:
    def _search_scope(scope_widgets: list[tk.Misc]) -> tk.Misc | None:
        # Strategy A: Label / Checkbutton text match
        for alias in label_aliases:
            al = alias.lower()
            for w in scope_widgets:
                if not isinstance(
                    w, (tk.Label, ttk.Label, tk.Checkbutton, ttk.Checkbutton, tk.LabelFrame, ttk.LabelFrame)
                ):
                    continue
                try:
                    txt = str(w.cget("text")).strip().lower()
                except tk.TclError:
                    continue
                if al not in txt:
                    continue
                if isinstance(w, (tk.Checkbutton, ttk.Checkbutton)) and isinstance(w, input_types):
                    return w
                parent = w.master
                if parent is None:
                    continue
                siblings = list(parent.winfo_children())
                # 1. Same grid row
                try:
                    ginfo = w.grid_info()
                except tk.TclError:
                    ginfo = {}
                if ginfo and "row" in ginfo:
                    w_row = ginfo["row"]
                    w_col = int(ginfo.get("column", 0))
                    row_candidates = []
                    below_candidates = []
                    for sib in siblings:
                        if sib is w or not isinstance(sib, input_types):
                            continue
                        try:
                            sinfo = sib.grid_info()
                        except tk.TclError:
                            continue
                        if sinfo.get("row") == w_row and int(sinfo.get("column", 0)) >= w_col:
                            row_candidates.append(sib)
                        elif sinfo.get("row") == int(w_row) + 1 and int(sinfo.get("column", 0)) == w_col:
                            below_candidates.append(sib)
                    if row_candidates:
                        return row_candidates[0]
                    if below_candidates:
                        return below_candidates[0]
                # 2. Next sibling or sole input in parent container
                if w in siblings:
                    idx = siblings.index(w)
                    for sib in siblings[idx + 1 :]:
                        if isinstance(sib, input_types):
                            return sib
                        nested = [c for c in driver.walk_widgets(sib) if isinstance(c, input_types)]
                        if len(nested) == 1:
                            return nested[0]
                parent_inputs = [s for s in siblings if isinstance(s, input_types)]
                if len(parent_inputs) == 1:
                    return parent_inputs[0]

        # Strategy B: Pre-populated expected value match
        if expected_values:
            expected_set = {str(v) for v in expected_values}
            for w in scope_widgets:
                if isinstance(w, input_types):
                    val = _get_widget_value(w)
                    if val in expected_set:
                        return w

        # Strategy C: Widget name match
        for alias in label_aliases:
            norm = alias.lower().replace(" ", "_")
            for w in scope_widgets:
                if isinstance(w, input_types):
                    wname = w.winfo_name().lower()
                    if norm in wname:
                        return w

        return None

    containers = _active_containers(driver)
    for container in containers:
        all_widgets = driver.walk_widgets(container)
        matched_tab_widgets: list[tk.Misc] = []
        if tab_aliases:
            for nb in [w for w in all_widgets if isinstance(w, ttk.Notebook)]:
                matched_tab_id = None
                for al in tab_aliases:
                    al_low = al.lower()
                    for tab_id in nb.tabs():
                        if al_low in str(nb.tab(tab_id, "text")).lower():
                            matched_tab_id = tab_id
                            break
                    if matched_tab_id is not None:
                        break
                if matched_tab_id is not None:
                    nb.select(matched_tab_id)
                    driver.pump(15)
                    try:
                        matched_tab_widgets.append(nb.nametowidget(matched_tab_id))
                    except (tk.TclError, KeyError):
                        pass

        for tab_widget in matched_tab_widgets:
            found = _search_scope(driver.walk_widgets(tab_widget))
            if found is not None:
                return found

        found = _search_scope(all_widgets)
        if found is not None:
            return found

        # Retry across all notebook tabs if any exist
        notebooks = [w for w in all_widgets if isinstance(w, ttk.Notebook)]
        for nb in notebooks:
            for tab_id in nb.tabs():
                nb.select(tab_id)
                driver.pump(10)
                tab_widget = nb.nametowidget(tab_id)
                found = _search_scope(driver.walk_widgets(tab_widget))
                if found is not None:
                    return found

    raise LookupError(
        f"Could not locate UI input matching aliases={label_aliases}, expected_values={expected_values}"
    )


def _ensure_screen_and_find(
    driver: HeadlessTkDriver,
    screen_aliases: Sequence[str],
    label_aliases: Sequence[str],
    expected_values: Sequence[str] = (),
    input_types: tuple[type[tk.Misc], ...] = (
        tk.Entry,
        ttk.Entry,
        ttk.Combobox,
        tk.OptionMenu,
        ttk.OptionMenu,
        tk.Spinbox,
        ttk.Spinbox,
        tk.Checkbutton,
        ttk.Checkbutton,
    ),
    tab_aliases: Sequence[str] = (),
) -> tk.Misc:
    try:
        return _find_input_widget(
            driver,
            label_aliases,
            expected_values=expected_values,
            input_types=input_types,
            tab_aliases=tab_aliases,
        )
    except LookupError:
        _open_screen(driver, screen_aliases)
        return _find_input_widget(
            driver,
            label_aliases,
            expected_values=expected_values,
            input_types=input_types,
            tab_aliases=tab_aliases,
        )


def _find_schedule_day_entries(
    driver: HeadlessTkDriver,
    day_aliases: Sequence[str],
    expected_start: str,
) -> list[tk.Entry | ttk.Entry]:
    first = _find_input_widget(
        driver,
        day_aliases,
        expected_values=(expected_start,),
        input_types=(tk.Entry, ttk.Entry),
    )
    parent = first.master
    assert parent is not None
    entries = [w for w in parent.winfo_children() if isinstance(w, (tk.Entry, ttk.Entry))]
    try:
        ginfo = first.grid_info()
    except tk.TclError:
        ginfo = {}
    if ginfo and "row" in ginfo:
        row_val = ginfo["row"]
        same_row: list[tuple[int, tk.Entry | ttk.Entry]] = []
        for ent in entries:
            try:
                einfo = ent.grid_info()
            except tk.TclError:
                continue
            if einfo.get("row") == row_val:
                same_row.append((int(einfo.get("column", 0)), ent))
        if same_row:
            same_row.sort(key=lambda item: item[0])
            return [ent for _, ent in same_row]
    return entries


def _save_current_screen(driver: HeadlessTkDriver) -> None:
    btn = _click_any_button(driver, ("saqlash", "save", "qo'llash", "apply"))
    assert btn is not None, "Could not find Save button on active screen"
    driver.pump(50)


def _close_top_dialog_if_any(driver: HeadlessTkDriver) -> None:
    containers = _active_containers(driver)
    if len(containers) > 1 and isinstance(containers[0], tk.Toplevel):
        close_btn = _click_any_button(
            driver, ("yopish", "bekor", "orqaga", "close", "cancel"), root_widget=containers[0]
        )
        if close_btn is None and containers[0].winfo_exists():
            containers[0].destroy()
            driver.pump(20)


# ---------------------------------------------------------------------------
# PW-01 .. PW-20: Pairwise Cross-Feature Tests (20 functions, 24 items)
# ---------------------------------------------------------------------------


def test_pw_01_ui_metric_and_thresholds_vs_live_matching(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-01: Tizim Sozlamalari UI (metric, cosine/l2 thresholds) x live FaceEngine matching."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    _, db = _enroll_identities(core, isolated_workspace, face_fixtures, ("student_a",), backend="cpu")

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))

    probe_a = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]),
        angle=5.0,
        brightness=0.9,
    )
    probe_u = face_fixtures.load_bgr(face_fixtures.get_identity_paths("unknown_person")[0])
    assert probe_u is not None

    # 1. Strict cosine_threshold=0.99 via UI -> transformed student_a rejected
    metric_w = _find_input_widget(
        tk_driver,
        ("metric", "o'lchov", "metrika", "recognition_metric"),
        expected_values=("cosine",),
        tab_aliases=("tanib", "recognition"),
    )
    cos_w = _find_input_widget(
        tk_driver,
        ("cosine", "kosinus", "cosine_threshold"),
        expected_values=("0.363",),
        tab_aliases=("tanib", "recognition"),
    )
    l2_w = _find_input_widget(
        tk_driver,
        ("l2", "evklid", "l2_threshold"),
        expected_values=("1.128",),
        tab_aliases=("tanib", "recognition"),
    )

    _set_input_widget(tk_driver, metric_w, "cosine")
    _set_input_widget(tk_driver, cos_w, "0.99")
    _save_current_screen(tk_driver)

    saved1 = isolated_workspace.read_json(isolated_workspace.app_settings_path)
    assert saved1["recognition"]["recognition_metric"] == "cosine"
    assert float(saved1["recognition"]["cosine_threshold"]) == pytest.approx(0.99, abs=1e-4)

    cfg1 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    eng1 = core.recognition.FaceEngine(cfg1.recognition, requested_backend="cpu")
    emb_a = eng1.extract_embedding(probe_a)
    emb_u = eng1.extract_embedding(probe_u)
    assert eng1.match_embedding(emb_a, db).is_match is False

    # 2. Permissive cosine_threshold=0.35 via UI -> student_a matches, unknown_person rejected
    settings_screen = ("tizim sozlamalari", "tizim", "sozlamalar", "settings")
    cos_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("cosine", "kosinus", "cosine_threshold"),
        expected_values=("0.99",),
        tab_aliases=("tanib", "recognition"),
    )
    _set_input_widget(tk_driver, cos_w, "0.35")
    _save_current_screen(tk_driver)
    cfg2 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    eng2 = core.recognition.FaceEngine(cfg2.recognition, requested_backend="cpu")
    res_a = eng2.match_embedding(emb_a, db)
    res_u = eng2.match_embedding(emb_u, db)
    assert res_a.is_match is True and res_a.matched_key == "student_a"
    assert res_u.is_match is False

    # 3. Switch to L2 metric via UI: strict 0.05 rejects, 1.20 accepts student_a only
    metric_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("metric", "o'lchov", "metrika", "recognition_metric"),
        expected_values=("cosine",),
        tab_aliases=("tanib", "recognition"),
    )
    l2_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("l2", "evklid", "l2_threshold"),
        expected_values=("1.128",),
        tab_aliases=("tanib", "recognition"),
    )
    _set_input_widget(tk_driver, metric_w, "l2")
    _set_input_widget(tk_driver, l2_w, "0.05")
    _save_current_screen(tk_driver)
    cfg3 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    eng3 = core.recognition.FaceEngine(cfg3.recognition, requested_backend="cpu")
    assert eng3.match_embedding(emb_a, db).is_match is False

    l2_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("l2", "evklid", "l2_threshold"),
        expected_values=("0.05",),
        tab_aliases=("tanib", "recognition"),
    )
    _set_input_widget(tk_driver, l2_w, "1.20")
    _save_current_screen(tk_driver)
    cfg4 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    eng4 = core.recognition.FaceEngine(cfg4.recognition, requested_backend="cpu")
    res_l2_a = eng4.match_embedding(emb_a, db)
    res_l2_u = eng4.match_embedding(emb_u, db)
    assert res_l2_a.is_match is True and res_l2_a.matched_key == "student_a"
    assert res_l2_u.is_match is False
    tk_driver.assert_no_errors()


def test_pw_02_ui_camera_skip_resolution_and_overlay_vs_session(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-02: Tizim Sozlamalari camera settings x CameraSessionController x AttendanceSession."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    engine, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b", "student_c")
    )

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))

    skip_w = _find_input_widget(
        tk_driver,
        ("process_every_n_frames", "har n kadr", "skip"),
        expected_values=("1",),
        tab_aliases=("kamera", "camera"),
    )
    w_entry = _find_input_widget(
        tk_driver,
        ("width", "kenglik", "frame_width"),
        expected_values=("640",),
        tab_aliases=("kamera", "camera"),
    )
    h_entry = _find_input_widget(
        tk_driver,
        ("height", "balandlik", "frame_height"),
        expected_values=("480",),
        tab_aliases=("kamera", "camera"),
    )
    scale_w = _find_input_widget(
        tk_driver,
        ("font scale", "shrift", "overlay_font_scale"),
        expected_values=("0.7",),
        tab_aliases=("kamera", "camera"),
    )
    _set_input_widget(tk_driver, skip_w, "3")
    _set_input_widget(tk_driver, w_entry, "800")
    _set_input_widget(tk_driver, h_entry, "600")
    _set_input_widget(tk_driver, scale_w, "1.1")
    _save_current_screen(tk_driver)

    raw_frames = [
        face_fixtures.make_transformed_frame(
            face_fixtures.load_bgr(face_fixtures.get_identity_paths(ident)[5]),
            size=(640, 480),
        )
        for ident in ("student_a", "student_b", "student_c")
    ] * 2

    def _run_camera_with_settings(cfg: Any) -> tuple[dict[str, Any], list[np.ndarray], MockVideoCapture]:
        cap = MockVideoCapture(raw_frames, opened=True, loop=False)
        assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 640.0
        assert cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == 480.0
        mock_camera_factory.register(0, lambda: cap)
        mock_camera_factory.register("0", lambda: cap)
        session = _make_attendance_session(
            core,
            db,
            day_schedule=_active_ontime_day_schedule(),
            mark_absent_on_finish=False,
            app_settings=cfg,
        )
        emitted_frames: list[np.ndarray] = []
        stop_ev = threading.Event()

        def _on_event(ev: Any) -> None:
            frame = ev.get("frame") if isinstance(ev, dict) else getattr(ev, "frame", None)
            if isinstance(frame, np.ndarray):
                emitted_frames.append(frame)

        ctrl_cls = core.attendance.CameraSessionController
        sig = inspect.signature(ctrl_cls)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        cand = {
            "settings": cfg,
            "app_settings": cfg,
            "camera_settings": cfg.camera,
            "engine": engine,
            "face_engine": engine,
            "session": session,
            "attendance_session": session,
            "database": db,
            "video_capture_factory": mock_camera_factory,
            "stop_event": stop_ev,
            "emit_frames": True,
            "on_event": _on_event,
            "callback": _on_event,
            "event_callback": _on_event,
        }
        for k, v in cand.items():
            if k in params:
                kwargs[k] = v
        ctrl = ctrl_cls(**kwargs)
        for runner_name in ("run_blocking", "run", "start", "run_once"):
            runner = getattr(ctrl, runner_name, None)
            if callable(runner):
                res = runner()
                if isinstance(res, threading.Thread):
                    res.join(timeout=5.0)
                    assert not res.is_alive()
                break
        if hasattr(ctrl, "join"):
            ctrl.join(timeout=5.0)
        return session.get_records(), emitted_frames, cap

    cfg_skip3 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    assert cfg_skip3.camera.process_every_n_frames == 3
    assert cfg_skip3.camera.frame_width == 800
    assert cfg_skip3.camera.frame_height == 600
    assert cfg_skip3.camera.overlay_font_scale == pytest.approx(1.1, abs=1e-4)

    recs_n3, frames_n3, cap_n3 = _run_camera_with_settings(cfg_skip3)
    assert cap_n3.get(cv2.CAP_PROP_FRAME_WIDTH) == 800.0
    assert cap_n3.get(cv2.CAP_PROP_FRAME_HEIGHT) == 600.0
    marked_n3 = {k for k, v in recs_n3.items() if k in db and "Kelgan" in _record_status(v)}
    assert len(marked_n3) == 1, f"Expected 1 unique student with skip=3, got {recs_n3}"
    assert frames_n3, "Expected emitted frames when emit_frames=True"
    assert any(not np.array_equal(f, raw_frames[0]) for f in frames_n3), (
        "Expected overlay annotation to modify emitted frame pixels"
    )

    # Compare against process_every_n_frames = 1 via UI (re-open/re-find after Save)
    skip_w = _ensure_screen_and_find(
        tk_driver,
        ("tizim sozlamalari", "tizim", "sozlamalar", "settings"),
        ("process_every_n_frames", "har n kadr", "skip"),
        expected_values=("3",),
        tab_aliases=("kamera", "camera"),
    )
    _set_input_widget(tk_driver, skip_w, "1")
    _save_current_screen(tk_driver)
    cfg_skip1 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    recs_n1, _, _ = _run_camera_with_settings(cfg_skip1)
    marked_n1 = {k for k, v in recs_n1.items() if k in db and "Kelgan" in _record_status(v)}
    assert marked_n1 == {"student_a", "student_b", "student_c"}
    tk_driver.assert_no_errors()


@pytest.mark.parametrize("mode", ["starttls", "ssl", "none"])
def test_pw_03_ui_smtp_security_modes_and_delivery(
    isolated_workspace: IsolatedWorkspace,
    smtp_server_factory: Any,
    mode: Literal["starttls", "ssl", "none"],
) -> None:
    """PW-03: SMTP Sozlamalari UI x security modes (starttls/ssl/none) x restart x live mail."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    srv: LocalSmtpServer = smtp_server_factory(
        security_mode=mode,
        expected_credentials=("teacher@uni.uz", "pass-123!"),
    )

    with HeadlessTkDriver() as drv1:
        _launch_app(info, drv1, isolated_workspace)
        _open_screen(drv1, ("smtp sozlamalari", "smtp"))

        host_w = _find_input_widget(drv1, ("server", "host", "smtp_server"), expected_values=("127.0.0.1",))
        port_w = _find_input_widget(drv1, ("port", "smtp_port"), expected_values=("2525",))
        email_w = _find_input_widget(drv1, ("email", "pochta"), expected_values=("attendance@example.test",))
        pass_w = _find_input_widget(drv1, ("parol", "password"), expected_values=("test-password",))
        sec_w = _find_input_widget(
            drv1,
            ("xavfsizlik", "security", "tls", "ssl", "shifrlash"),
            expected_values=("none", "starttls", "ssl"),
        )
        timeout_w = _find_input_widget(drv1, ("timeout", "kutish"), expected_values=("5.0", "5"))

        _set_input_widget(drv1, host_w, "127.0.0.1")
        _set_input_widget(drv1, port_w, str(srv.port))
        _set_input_widget(drv1, email_w, "teacher@uni.uz")
        _set_input_widget(drv1, pass_w, "pass-123!")
        _set_input_widget(drv1, sec_w, mode)
        _set_input_widget(drv1, timeout_w, "5.0")
        _save_current_screen(drv1)

    gc.collect()

    saved = isolated_workspace.read_json(isolated_workspace.smtp_settings_path)
    assert saved["smtp_port"] == srv.port
    assert saved["email"] == "teacher@uni.uz"
    assert saved["security_mode"] == mode

    # Simulate restart with a fresh sequential Tk driver and app instance
    with HeadlessTkDriver() as drv2:
        _launch_app(info, drv2, isolated_workspace)
        _open_screen(drv2, ("smtp sozlamalari", "smtp"))
        reloaded_port = _find_input_widget(drv2, ("port", "smtp_port"), expected_values=(str(srv.port),))
        assert _get_widget_value(reloaded_port) == str(srv.port)

    app_cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    smtp_cfg = core.config.load_smtp_settings(str(isolated_workspace.smtp_settings_path))
    records = {
        "student_a": {"name": "student_a", "status": "Kelgan", "time": "09:05"},
        "student_b": {"name": "student_b", "status": "Kelmagan", "time": "-"},
    }
    artifacts = core.reporting.export_attendance_report(
        records, str(isolated_workspace.reports_dir), "pw03", app_cfg.reporting_ui
    )
    excel_path, _ = _extract_report_paths(artifacts, isolated_workspace.reports_dir)

    core.mailer.send_attendance_email(
        smtp_cfg, "dean@uni.uz", attachment_path=str(excel_path)
    )
    assert len(srv.messages) == 1
    msg = srv.messages[0]
    assert msg.tls_used is (mode in ("starttls", "ssl"))
    assert msg.auth_username == "teacher@uni.uz"
    assert msg.auth_password == "pass-123!"
    assert msg.rcpt_to == ["dean@uni.uz"]
    assert len(msg.attachments) == 1
    assert msg.attachments[0].filename.endswith(".xlsx")
    assert msg.attachments[0].data[:2] == b"PK"


def test_pw_04_ui_smtp_timeout_vs_slow_local_smtp_server(
    isolated_workspace: IsolatedWorkspace,
    smtp_server_factory: Any,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-04: SMTP Sozlamalari timeout_seconds x slow LocalSmtpServer enforcement."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    slow_srv: LocalSmtpServer = smtp_server_factory(security_mode="none", response_delay_sec=1.0)

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("smtp sozlamalari", "smtp"))

    port_w = _find_input_widget(tk_driver, ("port", "smtp_port"), expected_values=("2525",))
    timeout_w = _find_input_widget(tk_driver, ("timeout", "kutish"), expected_values=("5.0", "5"))
    _set_input_widget(tk_driver, port_w, str(slow_srv.port))
    _set_input_widget(tk_driver, timeout_w, "0.2")
    _save_current_screen(tk_driver)

    smtp_cfg_short = core.config.load_smtp_settings(str(isolated_workspace.smtp_settings_path))
    assert smtp_cfg_short.timeout_seconds == pytest.approx(0.2, abs=1e-4)

    t0 = time.monotonic()
    with pytest.raises((TimeoutError, OSError, smtplib.SMTPException)):
        core.mailer.send_attendance_email(smtp_cfg_short, "dean@uni.uz")
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"SMTP timeout took too long ({elapsed:.2f}s)"
    assert slow_srv.messages == []

    # Increase timeout in UI against responsive server -> succeeds
    ok_srv: LocalSmtpServer = smtp_server_factory(security_mode="none", response_delay_sec=0.25)
    smtp_screen = ("smtp sozlamalari", "smtp")
    port_w = _ensure_screen_and_find(
        tk_driver,
        smtp_screen,
        ("port", "smtp_port"),
        expected_values=(str(slow_srv.port),),
    )
    timeout_w = _ensure_screen_and_find(
        tk_driver,
        smtp_screen,
        ("timeout", "kutish"),
        expected_values=("0.2",),
    )
    _set_input_widget(tk_driver, port_w, str(ok_srv.port))
    _set_input_widget(tk_driver, timeout_w, "2.5")
    _save_current_screen(tk_driver)

    smtp_cfg_ok = core.config.load_smtp_settings(str(isolated_workspace.smtp_settings_path))
    core.mailer.send_attendance_email(smtp_cfg_ok, "dean@uni.uz")
    assert len(ok_srv.messages) == 1
    tk_driver.assert_no_errors()


def test_pw_05_ui_schedule_and_offday_vs_evaluator_and_session(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-05: Scrollable Schedule UI edits + 00:00 off-day x ScheduleEvaluator x AttendanceSession."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    engine, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b", "student_c")
    )

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("jadval", "dars jadvali", "schedule"))

    # Locate Monday start/late/end and Sunday off-day inputs scoped per day row
    row_entries = _find_schedule_day_entries(tk_driver, ("monday", "dushanba"), expected_start="09:00")
    assert len(row_entries) >= 3, f"Expected >= 3 Monday schedule entries, got {len(row_entries)}"
    _set_input_widget(tk_driver, row_entries[0], "08:30")
    _set_input_widget(tk_driver, row_entries[1], "08:45")
    _set_input_widget(tk_driver, row_entries[2], "09:30")

    sun_entries = _find_schedule_day_entries(tk_driver, ("sunday", "yakshanba"), expected_start="00:00")
    assert len(sun_entries) >= 3, f"Expected >= 3 Sunday schedule entries, got {len(sun_entries)}"
    for se in sun_entries[:3]:
        _set_input_widget(tk_driver, se, "00:00")
    _save_current_screen(tk_driver)

    sched_store = core.storage.ScheduleStore(str(isolated_workspace.schedule_path))
    saved_sched = sched_store.load()
    assert sched_store.validate_schedule(saved_sched) == []
    assert saved_sched["Monday"] == {"start": "08:30", "late": "08:45", "end": "09:30"}
    assert saved_sched["Sunday"] == {"start": "00:00", "late": "00:00", "end": "00:00"}

    evaluator = core.attendance.ScheduleEvaluator()
    sun_1000 = dt.datetime(2026, 11, 29, 10, 0)  # Sunday
    mon_0815 = dt.datetime(2026, 11, 30, 8, 15)  # Before Monday start
    mon_0835 = dt.datetime(2026, 11, 30, 8, 35)  # On-time window
    mon_0850 = dt.datetime(2026, 11, 30, 8, 50)  # Late window
    mon_0935 = dt.datetime(2026, 11, 30, 9, 35)  # Ended

    assert _decision_summary(evaluator.evaluate(saved_sched, sun_1000))[0] is False
    assert _decision_summary(evaluator.evaluate(saved_sched, mon_0815))[0] is False
    act_on, late_on, _ = _decision_summary(evaluator.evaluate(saved_sched, mon_0835))
    assert act_on is True and late_on is False
    act_late, late_late, _ = _decision_summary(evaluator.evaluate(saved_sched, mon_0850))
    assert act_late is True and late_late is True
    assert _decision_summary(evaluator.evaluate(saved_sched, mon_0935))[0] is False

    session = _make_attendance_session(
        core,
        db,
        day_schedule=saved_sched["Monday"],
        ref_date=dt.date(2026, 11, 30),
    )
    img_a = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    img_b = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[5])
    assert img_a is not None and img_b is not None
    res_a = engine.match_embedding(engine.extract_embedding(img_a), db)
    res_b = engine.match_embedding(engine.extract_embedding(img_b), db)

    session.mark_detection(res_a.matched_key, res_a, mon_0835)
    session.mark_detection(res_b.matched_key, res_b, mon_0850)
    session.finalize_absences(mon_0935)
    recs = session.get_records()
    assert _record_status(recs["student_a"]) == "Kelgan"
    assert _record_status(recs["student_b"]) == "Kech qolgan"
    assert _record_status(recs["student_c"]) == "Kelmagan"
    tk_driver.assert_no_errors()


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_pw_06_enrollment_db_vs_similarity_and_attendance(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mode: Literal["cpu", "cuda"],
) -> None:
    """PW-06: Enrollment & SFace DB store x CPU/CUDA-fallback FaceEngine x similarity x attendance."""
    info = _require_entrypoint(mode)
    assert info.backend_mode == mode
    core = _import_core()

    engine, db = _enroll_identities(
        core,
        isolated_workspace,
        face_fixtures,
        ("student_a", "student_b", "student_c"),
        backend=mode,
        max_images=5,
    )
    assert engine.requested_backend == mode
    assert engine.active_backend in ("cpu", "cuda")
    if engine.active_backend == "cpu" and mode == "cuda":
        assert engine.fallback_reason, "Expected descriptive fallback_reason when CUDA falls back to CPU"

    assert _db_is_legacy(core.storage.FaceDatabaseStore, db) is False
    for ident in ("student_a", "student_b", "student_c"):
        assert db[ident]["model_type"] == "sface_2021dec"
        assert len(db[ident]["encodings"]) == 5

    pairs = core.reporting.compute_pairwise_similarity(db, metric="cosine")
    assert len(pairs) >= 3
    for pair in pairs:
        score = getattr(
            pair,
            "similarity_prob",
            getattr(
                pair,
                "mean_raw_score",
                getattr(pair, "similarity", getattr(pair, "score", getattr(pair, "value", None))),
            ),
        )
        if score is None and isinstance(pair, dict):
            score = pair.get(
                "similarity_prob",
                pair.get("mean_raw_score", pair.get("similarity", pair.get("score"))),
            )
        assert score is not None and float(score) < 0.40, f"Unexpectedly high cross-student similarity: {pair}"

    session = _make_attendance_session(
        core,
        db,
        day_schedule={"start": "09:00", "late": "09:15", "end": "10:00"},
        ref_date=dt.date(2026, 11, 30),
    )
    now_on = dt.datetime(2026, 11, 30, 9, 5)
    for ident in ("student_a", "student_b", "student_c"):
        probe = face_fixtures.load_bgr(face_fixtures.get_identity_paths(ident)[5])
        assert probe is not None
        res = engine.match_embedding(engine.extract_embedding(probe), db)
        assert res.is_match is True and res.matched_key == ident
        session.mark_detection(res.matched_key, res, now_on)

    recs = session.get_records()
    for ident in ("student_a", "student_b", "student_c"):
        assert _record_status(recs[ident]) == "Kelgan"


def test_pw_07_legacy_dlib_db_vs_startup_similarity_and_reenroll(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-07: Legacy float64 dlib DB detection x graceful Tk startup x SFace re-enrollment."""
    info = _require_entrypoint("cpu")
    core = _import_core()

    isolated_workspace.write_legacy_dlib_db(("Alisher Navoiy", "Bobur Mirzo"))
    with pytest.raises(core.storage.LegacyDatabaseError):
        _db_load(core.storage.FaceDatabaseStore, isolated_workspace.database_path, allow_legacy=False)
    legacy_db = _db_load(
        core.storage.FaceDatabaseStore, isolated_workspace.database_path, allow_legacy=True
    )
    assert _db_is_legacy(core.storage.FaceDatabaseStore, legacy_db) is True

    _launch_app(info, tk_driver, isolated_workspace)
    tk_driver.assert_no_errors()

    calls_before = len(tk_driver.dialog_calls)
    _open_screen(tk_driver, ("o'xshashlik tahlili", "o'xshashlik", "similarity"))
    new_dialogs = tk_driver.dialog_calls[calls_before:]
    assert any(
        d["module"] == "messagebox" and d["func"] in ("showwarning", "showerror")
        for d in new_dialogs
    ), f"Expected graceful legacy DB warning in O'xshashlik Tahlili, got {new_dialogs}"
    _close_top_dialog_if_any(tk_driver)
    tk_driver.assert_no_errors()

    cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    engine = core.recognition.FaceEngine(cfg.recognition, requested_backend="cpu")
    probe = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    assert probe is not None
    with pytest.raises(core.storage.LegacyDatabaseError):
        engine.match_embedding(engine.extract_embedding(probe), legacy_db)

    # Similarity computation on legacy DB must raise LegacyDatabaseError cleanly
    with pytest.raises(core.storage.LegacyDatabaseError):
        core.reporting.compute_pairwise_similarity(legacy_db, metric="cosine")

    # Re-enroll with SFace -> legacy flag becomes False and similarity works cleanly
    _, new_db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b"), backend="cpu"
    )
    assert _db_is_legacy(core.storage.FaceDatabaseStore, new_db) is False
    new_sim = core.reporting.compute_pairwise_similarity(new_db, metric="cosine")
    assert len(new_sim) >= 1
    tk_driver.assert_no_errors()


def test_pw_08_contacts_colon_utf8_vs_email_and_attachment(
    isolated_workspace: IsolatedWorkspace,
    local_smtp_server: LocalSmtpServer,
) -> None:
    """PW-08: ContactsStore colon-safe UTF-8 names x Uzbek student Excel export x SMTP delivery."""
    _require_entrypoint("cpu")
    core = _import_core()

    isolated_workspace.write_json(
        isolated_workspace.smtp_settings_path,
        {
            **isolated_workspace.read_json(isolated_workspace.smtp_settings_path),
            "smtp_port": local_smtp_server.port,
            "security_mode": "none",
        },
    )

    store = core.storage.ContactsStore(str(isolated_workspace.contacts_path))
    colon_name = "Dekan: O'tkirbek Jo'rayev (G'olib)"
    store.add_or_update(colon_name, "otkirbek.jorayev@uni.uz")
    reloaded = core.storage.ContactsStore(str(isolated_workspace.contacts_path)).load()
    assert colon_name in reloaded
    assert reloaded[colon_name]["email"] == "otkirbek.jorayev@uni.uz"

    app_cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    smtp_cfg = core.config.load_smtp_settings(str(isolated_workspace.smtp_settings_path))
    records = {
        "O'g'iloy To'xtayeva": {"name": "O'g'iloy To'xtayeva", "status": "Kelgan", "time": "09:02"}
    }
    artifacts = core.reporting.export_attendance_report(
        records, str(isolated_workspace.reports_dir), "uzb_rep", app_cfg.reporting_ui
    )
    excel_path, _ = _extract_report_paths(artifacts, isolated_workspace.reports_dir)

    subj = "Davomat: O'zbekiston Milliy Universiteti — G'afurov"
    core.mailer.send_attendance_email(
        smtp_cfg,
        reloaded[colon_name]["email"],
        attachment_path=str(excel_path),
        subject=subj,
    )
    assert len(local_smtp_server.messages) == 1
    msg = local_smtp_server.messages[0]
    assert msg.rcpt_to == ["otkirbek.jorayev@uni.uz"]
    assert "O'zbekiston" in msg.subject
    assert len(msg.attachments) == 1

    att_path = isolated_workspace.root / "received.xlsx"
    att_path.write_bytes(msg.attachments[0].data)
    wb = _assert_valid_3sheet_excel_with_linechart(att_path)
    davomat_text = " ".join(
        str(c) for row in wb["Davomat"].iter_rows(values_only=True) for c in row if c is not None
    )
    assert "O'g'iloy To'xtayeva" in davomat_text


def test_pw_09_excel_3sheet_linechart_vs_binomial_and_figsize(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-09: UI reporting_ui settings (binomial fallback_p, figsize) x 3-sheet Excel & PNG chart."""
    info = _require_entrypoint("cpu")
    core = _import_core()

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))

    fb_w = _find_input_widget(
        tk_driver,
        ("fallback", "ehtimol", "binomial_fallback_p"),
        expected_values=("0.8",),
        tab_aliases=("hisobot", "report", "ui"),
    )
    fw_w = _find_input_widget(
        tk_driver,
        ("chart_figsize_w", "grafik keng", "figsize_w", "width"),
        expected_values=("6.0", "6"),
        tab_aliases=("hisobot", "report", "ui"),
    )
    fh_w = _find_input_widget(
        tk_driver,
        ("chart_figsize_h", "grafik baland", "figsize_h", "height"),
        expected_values=("4.0", "4"),
        tab_aliases=("hisobot", "report", "ui"),
    )
    binom_chk = _find_input_widget(
        tk_driver,
        ("binomial", "binom", "enable_binomial_analysis"),
        tab_aliases=("hisobot", "report", "ui"),
    )

    _set_input_widget(tk_driver, binom_chk, True)
    _set_input_widget(tk_driver, fb_w, "0.75")
    _set_input_widget(tk_driver, fw_w, "8.0")
    _set_input_widget(tk_driver, fh_w, "5.0")
    _save_current_screen(tk_driver)

    app_cfg1 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    records = {
        "s1": {"name": "s1", "status": "Kelgan", "time": "09:01"},
        "s2": {"name": "s2", "status": "Kelgan", "time": "09:03"},
        "s3": {"name": "s3", "status": "Kech qolgan", "time": "09:20"},
        "s4": {"name": "s4", "status": "Kelmagan", "time": "-"},
    }
    art1 = core.reporting.export_attendance_report(
        records, str(isolated_workspace.reports_dir), "pw09_a", app_cfg1.reporting_ui
    )
    xl1, png1 = _extract_report_paths(art1, isolated_workspace.reports_dir)
    _assert_valid_3sheet_excel_with_linechart(xl1)
    assert png1 is not None and png1.is_file()
    w1, h1 = _read_png_dimensions(png1)
    assert math.isclose(w1 / h1, 8.0 / 5.0, rel_tol=0.15)

    ks, probs, used_p, total_n = core.reporting.calculate_binomial_distribution(records, 0.75)
    assert total_n == 4
    assert len(ks) == len(probs) == 5
    assert sum(probs) == pytest.approx(1.0, abs=1e-4)

    # Empty records uses fallback_p = 0.75; all-absent (n > 0) uses observed p = 0.0
    _, probs_fb, p_fb, n_fb = core.reporting.calculate_binomial_distribution({}, 0.75)
    assert n_fb == 0 and p_fb == pytest.approx(0.75, abs=1e-4)
    assert sum(probs_fb) == pytest.approx(1.0, abs=1e-4)

    all_absent = {"s1": {"status": "Kelmagan"}, "s2": {"status": "Kelmagan"}}
    _, probs_abs, p_abs, n_abs = core.reporting.calculate_binomial_distribution(all_absent, 0.75)
    assert n_abs == 2 and p_abs == pytest.approx(0.0, abs=1e-4)
    assert sum(probs_abs) == pytest.approx(1.0, abs=1e-4)

    # Square figsize & disabled binomial flag still export cleanly
    settings_screen = ("tizim sozlamalari", "tizim", "sozlamalar", "settings")
    fw_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("chart_figsize_w", "grafik keng", "figsize_w", "width"),
        expected_values=("8.0", "8"),
        tab_aliases=("hisobot", "report", "ui"),
    )
    fh_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("chart_figsize_h", "grafik baland", "figsize_h", "height"),
        expected_values=("5.0", "5"),
        tab_aliases=("hisobot", "report", "ui"),
    )
    binom_chk = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("binomial", "binom", "enable_binomial_analysis"),
        tab_aliases=("hisobot", "report", "ui"),
    )
    _set_input_widget(tk_driver, fw_w, "4.0")
    _set_input_widget(tk_driver, fh_w, "4.0")
    _set_input_widget(tk_driver, binom_chk, False)
    _save_current_screen(tk_driver)
    app_cfg2 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    art2 = core.reporting.export_attendance_report(
        records, str(isolated_workspace.reports_dir), "pw09_b", app_cfg2.reporting_ui
    )
    xl2, png2 = _extract_report_paths(art2, isolated_workspace.reports_dir)
    assert xl2.is_file()
    if png2 is not None and png2.is_file():
        w2, h2 = _read_png_dimensions(png2)
        assert math.isclose(w2 / h2, 1.0, rel_tol=0.15)
    tk_driver.assert_no_errors()


def test_pw_10_custom_paths_prefixes_and_cleanup_vs_artifacts(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-10: UI custom paths/prefixes/cleanup_temp_charts x export_attendance_report artifacts."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    repo_snap = _snapshot_repo_files()

    custom_reports = isolated_workspace.root / "my_reports"
    custom_charts = isolated_workspace.root / "my_charts"

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))

    rep_w = _find_input_widget(
        tk_driver,
        ("reports_dir", "hisobot papka", "hisobotlar"),
        expected_values=(str(isolated_workspace.reports_dir),),
        tab_aliases=("yo'l", "path", "fayl"),
    )
    chart_w = _find_input_widget(
        tk_driver,
        ("charts_dir", "grafik papka", "grafiklar"),
        expected_values=(str(isolated_workspace.charts_dir),),
        tab_aliases=("yo'l", "path", "fayl"),
    )
    xl_pre_w = _find_input_widget(
        tk_driver,
        ("excel_prefix", "excel prefiks"),
        expected_values=("davomat",),
        tab_aliases=("yo'l", "path", "fayl"),
    )
    ch_pre_w = _find_input_widget(
        tk_driver,
        ("chart_prefix", "grafik prefiks"),
        expected_values=("chart",),
        tab_aliases=("yo'l", "path", "fayl"),
    )
    cleanup_w = _find_input_widget(
        tk_driver,
        ("cleanup", "tozalash", "vaqtinchalik"),
        tab_aliases=("yo'l", "path", "fayl"),
    )

    _set_input_widget(tk_driver, rep_w, str(custom_reports))
    _set_input_widget(tk_driver, chart_w, str(custom_charts))
    _set_input_widget(tk_driver, xl_pre_w, "custom_dav")
    _set_input_widget(tk_driver, ch_pre_w, "custom_graf")
    _set_input_widget(tk_driver, cleanup_w, False)
    _save_current_screen(tk_driver)

    cfg1 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    records = {"student_a": {"name": "student_a", "status": "Kelgan", "time": "09:05"}}
    sig = inspect.signature(core.reporting.export_attendance_report)
    kwargs1: dict[str, Any] = {}
    if "charts_dir" in sig.parameters:
        kwargs1["charts_dir"] = str(custom_charts)
    if "chart_prefix" in sig.parameters:
        kwargs1["chart_prefix"] = cfg1.paths.chart_prefix
    if "cleanup_temp_charts" in sig.parameters:
        kwargs1["cleanup_temp_charts"] = cfg1.paths.cleanup_temp_charts

    art1 = core.reporting.export_attendance_report(
        records, cfg1.paths.reports_dir, cfg1.paths.excel_prefix, cfg1.reporting_ui, **kwargs1
    )
    xl1, png1 = _extract_report_paths(art1, custom_reports)
    assert xl1.parent.resolve() == custom_reports.resolve()
    assert xl1.name.startswith("custom_dav")
    if png1 is not None and png1.is_file():
        assert png1.name.startswith("custom_graf") or "chart" in png1.name

    # Enable cleanup_temp_charts=True -> Excel remains, temp PNG removed
    cleanup_w = _ensure_screen_and_find(
        tk_driver,
        ("tizim sozlamalari", "tizim", "sozlamalar", "settings"),
        ("cleanup", "tozalash", "vaqtinchalik"),
        tab_aliases=("yo'l", "path", "fayl"),
    )
    _set_input_widget(tk_driver, cleanup_w, True)
    _save_current_screen(tk_driver)
    cfg2 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    assert cfg2.paths.cleanup_temp_charts is True

    clean_out = isolated_workspace.root / "clean_reports"
    kwargs2: dict[str, Any] = {}
    if "charts_dir" in sig.parameters:
        kwargs2["charts_dir"] = str(custom_charts)
    if "chart_prefix" in sig.parameters:
        kwargs2["chart_prefix"] = cfg2.paths.chart_prefix
    if "cleanup_temp_charts" in sig.parameters:
        kwargs2["cleanup_temp_charts"] = True

    art2 = core.reporting.export_attendance_report(
        records, str(clean_out), cfg2.paths.excel_prefix, cfg2.reporting_ui, **kwargs2
    )
    xl2, png2 = _extract_report_paths(art2, clean_out)
    assert xl2.is_file()
    if "cleanup_temp_charts" in sig.parameters and png2 is not None:
        assert not png2.exists(), f"Expected temp PNG {png2} to be cleaned up"

    _assert_repo_unmodified(repo_snap)
    tk_driver.assert_no_errors()


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_pw_11_camera_source_and_backend_dshow_avoidance(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    mode: Literal["cpu", "cuda"],
) -> None:
    """PW-11: Local webcam index (CAP_DSHOW) vs IP URL (no CAP_DSHOW) across cpu & cuda."""
    info = _require_entrypoint(mode)
    assert info.backend_mode == mode
    core = _import_core()

    engine, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a",), backend=mode
    )
    frame_a = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    )
    rtsp_url = "rtsp://127.0.0.1:8554/cam1"

    for source in ("0", rtsp_url):
        mock_camera_factory.calls.clear()
        mock_camera_factory.register(0, lambda: MockVideoCapture([frame_a], opened=True))
        mock_camera_factory.register("0", lambda: MockVideoCapture([frame_a], opened=True))
        mock_camera_factory.register(rtsp_url, lambda: MockVideoCapture([frame_a], opened=True))

        isolated_workspace.write_json(
            isolated_workspace.app_settings_path,
            {
                **isolated_workspace.read_json(isolated_workspace.app_settings_path),
                "camera": {
                    **isolated_workspace.read_json(isolated_workspace.app_settings_path)["camera"],
                    "default_camera_source": source,
                    "camera_backend": "dshow",
                },
            },
        )
        cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
        session = _make_attendance_session(
            core, db, day_schedule=_active_ontime_day_schedule(), app_settings=cfg
        )
        stop_ev = threading.Event()
        ctrl_cls = core.attendance.CameraSessionController
        sig = inspect.signature(ctrl_cls)
        cand = {
            "settings": cfg,
            "app_settings": cfg,
            "camera_settings": cfg.camera,
            "engine": engine,
            "face_engine": engine,
            "session": session,
            "attendance_session": session,
            "database": db,
            "video_capture_factory": mock_camera_factory,
            "stop_event": stop_ev,
        }
        ctrl = ctrl_cls(**{k: v for k, v in cand.items() if k in sig.parameters})
        for runner_name in ("run_blocking", "run", "start", "run_once"):
            runner = getattr(ctrl, runner_name, None)
            if callable(runner):
                res = runner()
                if isinstance(res, threading.Thread):
                    res.join(timeout=5.0)
                    assert not res.is_alive()
                break
        if hasattr(ctrl, "join"):
            ctrl.join(timeout=5.0)

        assert mock_camera_factory.calls, f"No VideoCapture calls recorded for source={source}"
        called_src, called_api = mock_camera_factory.calls[0]
        if source == "0":
            assert called_src in (0, "0")
            assert called_api == cv2.CAP_DSHOW
        else:
            assert called_src == rtsp_url
            assert called_api != cv2.CAP_DSHOW, "IP/RTSP URL must never force cv2.CAP_DSHOW"
        assert _record_status(session.get_records()["student_a"]) == "Kelgan"


def test_pw_12_mark_absent_on_finish_vs_finalize_and_excel_counts(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-12: UI mark_absent_on_finish toggle x AttendanceSession.finalize_absences x Excel counts."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    engine, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b", "student_c")
    )

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))
    absent_chk = _find_input_widget(
        tk_driver,
        ("kelmagan", "absent", "mark_absent_on_finish"),
        tab_aliases=("jadval", "schedule"),
    )

    probe_a = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    assert probe_a is not None
    res_a = engine.match_embedding(engine.extract_embedding(probe_a), db)

    # Case A: mark_absent_on_finish = True
    _set_input_widget(tk_driver, absent_chk, True)
    _save_current_screen(tk_driver)
    cfg_t = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    assert cfg_t.schedule.mark_absent_on_finish is True

    sess_t = _make_attendance_session(
        core,
        db,
        day_schedule={"start": "09:00", "late": "09:15", "end": "10:00"},
        mark_absent_on_finish=True,
        app_settings=cfg_t,
        ref_date=dt.date(2026, 11, 30),
    )
    sess_t.mark_detection("student_a", res_a, dt.datetime(2026, 11, 30, 9, 5))
    sess_t.finalize_absences(dt.datetime(2026, 11, 30, 10, 5))
    recs_t = sess_t.get_records()
    assert _record_status(recs_t["student_a"]) == "Kelgan"
    assert _record_status(recs_t["student_b"]) == "Kelmagan"
    assert _record_status(recs_t["student_c"]) == "Kelmagan"

    art_t = core.reporting.export_attendance_report(
        recs_t, str(isolated_workspace.reports_dir), "pw12_true", cfg_t.reporting_ui
    )
    xl_t, _ = _extract_report_paths(art_t, isolated_workspace.reports_dir)
    wb_t = openpyxl.load_workbook(xl_t)
    vals_t = [str(c) for row in wb_t["Davomat"].iter_rows(values_only=True) for c in row if c is not None]
    assert vals_t.count("Kelgan") >= 1 and vals_t.count("Kelmagan") >= 2

    # Case B: mark_absent_on_finish = False
    absent_chk = _ensure_screen_and_find(
        tk_driver,
        ("tizim sozlamalari", "tizim", "sozlamalar", "settings"),
        ("kelmagan", "absent", "mark_absent_on_finish"),
        tab_aliases=("jadval", "schedule"),
    )
    _set_input_widget(tk_driver, absent_chk, False)
    _save_current_screen(tk_driver)
    cfg_f = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    assert cfg_f.schedule.mark_absent_on_finish is False

    sess_f = _make_attendance_session(
        core,
        db,
        day_schedule={"start": "09:00", "late": "09:15", "end": "10:00"},
        mark_absent_on_finish=False,
        app_settings=cfg_f,
        ref_date=dt.date(2026, 11, 30),
    )
    sess_f.mark_detection("student_a", res_a, dt.datetime(2026, 11, 30, 9, 5))
    sess_f.finalize_absences(dt.datetime(2026, 11, 30, 10, 5))
    recs_f = sess_f.get_records()
    assert _record_status(recs_f["student_a"]) == "Kelgan"
    for absent_key in ("student_b", "student_c"):
        if absent_key in recs_f:
            assert _record_status(recs_f[absent_key]) != "Kelmagan"

    art_f = core.reporting.export_attendance_report(
        recs_f, str(isolated_workspace.reports_dir), "pw12_false", cfg_f.reporting_ui
    )
    xl_f, _ = _extract_report_paths(art_f, isolated_workspace.reports_dir)
    wb_f = openpyxl.load_workbook(xl_f)
    vals_f = [str(c) for row in wb_f["Davomat"].iter_rows(values_only=True) for c in row if c is not None]
    assert vals_f.count("Kelgan") >= 1
    tk_driver.assert_no_errors()


def test_pw_13_timer_preset_5_and_toggle_mode_vs_tk_driver(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-13: OptionMenu preserving '5' x timer_presets x toggle_mode_input x clean Tk exit."""
    info = _require_entrypoint("cpu")
    _launch_app(info, tk_driver, isolated_workspace)

    option_menus = [
        w
        for w in tk_driver.walk_widgets(tk_driver.root)
        if isinstance(w, (tk.OptionMenu, ttk.OptionMenu))
    ]
    timer_om: tk.OptionMenu | ttk.OptionMenu | None = None
    for om in option_menus:
        menu = om["menu"]
        end_idx = menu.index("end")
        if end_idx is None:
            continue
        labels = [str(menu.entrycget(i, "label")) for i in range(end_idx + 1)]
        if "10" in labels and "15" in labels and "30" in labels:
            timer_om = om
            assert "5" in labels, f"OptionMenu missing '5' preset: {labels}"
            break
    assert timer_om is not None, "Could not locate timer preset OptionMenu"

    tk_driver.select_option_menu(timer_om, "15")
    tk_driver.select_option_menu(timer_om, "5")
    assert _get_widget_value(timer_om) == "5" or str(timer_om.cget("text")) == "5"

    # Exercise mode toggle controls repeatedly (radiobuttons / toggle buttons)
    toggles = [
        w
        for w in tk_driver.walk_widgets(tk_driver.root)
        if isinstance(w, (tk.Radiobutton, ttk.Radiobutton, tk.Checkbutton, ttk.Checkbutton))
    ]
    for tog in toggles[:4]:
        tog.invoke()
        tk_driver.pump(10)

    if tk_driver.root is not None:
        proto = tk_driver.root.protocol("WM_DELETE_WINDOW")
        if proto:
            tk_driver.root.tk.call(proto)
            try:
                if tk_driver.root.winfo_exists():
                    tk_driver.pump(20)
            except tk.TclError:
                pass
    tk_driver.assert_no_errors()


def test_pw_14_cross_entrypoint_parity_shared_persisted_configs(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    local_smtp_server: LocalSmtpServer,
) -> None:
    """PW-14: face.py writes UI configs -> face_CUDA.py reloads & produces identical Excel/attendance."""
    cpu_info = _require_entrypoint("cpu")
    cuda_info = _require_entrypoint("cuda")
    core = _import_core()

    # App #1: face.py configures thresholds, excel_prefix, and SMTP port via UI
    with HeadlessTkDriver() as drv1:
        _launch_app(cpu_info, drv1, isolated_workspace)
        _open_screen(drv1, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))
        cos_w = _find_input_widget(drv1, ("cosine", "kosinus"), expected_values=("0.363",))
        xl_w = _find_input_widget(drv1, ("excel_prefix", "excel prefiks"), expected_values=("davomat",))
        _set_input_widget(drv1, cos_w, "0.40")
        _set_input_widget(drv1, xl_w, "parity_rep")
        _save_current_screen(drv1)
        _close_top_dialog_if_any(drv1)

        _open_screen(drv1, ("smtp sozlamalari", "smtp"))
        port_w = _find_input_widget(drv1, ("port", "smtp_port"), expected_values=("2525",))
        _set_input_widget(drv1, port_w, str(local_smtp_server.port))
        _save_current_screen(drv1)
        _close_top_dialog_if_any(drv1)

    gc.collect()

    # App #2: face_CUDA.py reloads exact persisted configs
    with HeadlessTkDriver() as drv2:
        _launch_app(cuda_info, drv2, isolated_workspace)
        _open_screen(drv2, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))
        cos_w2 = _find_input_widget(drv2, ("cosine", "kosinus"), expected_values=("0.4", "0.40"))
        assert float(_get_widget_value(cos_w2)) == pytest.approx(0.40, abs=1e-4)

    _, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b"), backend="cpu"
    )
    cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    assert cfg.paths.excel_prefix == "parity_rep"

    frame_a = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    assert frame_a is not None
    statuses_by_mode: dict[str, dict[str, str]] = {}
    for mode in ("cpu", "cuda"):
        eng = core.recognition.FaceEngine(cfg.recognition, requested_backend=mode)
        sess = _make_attendance_session(
            core,
            db,
            day_schedule={"start": "09:00", "late": "09:15", "end": "10:00"},
            app_settings=cfg,
            ref_date=dt.date(2026, 11, 30),
        )
        res = eng.match_embedding(eng.extract_embedding(frame_a), db)
        sess.mark_detection(res.matched_key, res, dt.datetime(2026, 11, 30, 9, 5))
        sess.finalize_absences(dt.datetime(2026, 11, 30, 10, 5))
        recs = sess.get_records()
        statuses_by_mode[mode] = {k: _record_status(recs[k]) for k in ("student_a", "student_b")}
        art = core.reporting.export_attendance_report(
            recs, str(isolated_workspace.reports_dir), f"{cfg.paths.excel_prefix}_{mode}", cfg.reporting_ui
        )
        xl, _ = _extract_report_paths(art, isolated_workspace.reports_dir)
        _assert_valid_3sheet_excel_with_linechart(xl)

    assert statuses_by_mode["cpu"] == statuses_by_mode["cuda"] == {
        "student_a": "Kelgan",
        "student_b": "Kelmagan",
    }


def test_pw_15_ui_stock_reset_to_defaults_vs_runtime_matching(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-15: Tizim Sozlamalari Reset-to-Defaults x FaceEngine matching recovery."""
    info = _require_entrypoint("cpu")
    core = _import_core()

    isolated_workspace.write_json(
        isolated_workspace.app_settings_path,
        {
            **isolated_workspace.read_json(isolated_workspace.app_settings_path),
            "recognition": {
                **isolated_workspace.read_json(isolated_workspace.app_settings_path)["recognition"],
                "cosine_threshold": 0.99,
            },
            "paths": {
                **isolated_workspace.read_json(isolated_workspace.app_settings_path)["paths"],
                "excel_prefix": "custom_tmp",
            },
        },
    )
    _, db = _enroll_identities(core, isolated_workspace, face_fixtures, ("student_a",))
    probe = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    assert probe is not None

    cfg_before = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    eng_before = core.recognition.FaceEngine(cfg_before.recognition, requested_backend="cpu")
    assert eng_before.match_embedding(eng_before.extract_embedding(probe), db).is_match is False

    tk_driver.messagebox_answers["askyesno"] = True
    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))
    reset_btn = _click_any_button(
        tk_driver, ("tiklash", "standart", "default", "reset", "asl holat")
    )
    assert reset_btn is not None, "Reset-to-defaults button not found in Tizim Sozlamalari"
    _save_current_screen(tk_driver)

    cfg_after = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    assert cfg_after.recognition.cosine_threshold < 0.99
    assert cfg_after.paths.excel_prefix != "custom_tmp"

    eng_after = core.recognition.FaceEngine(cfg_after.recognition, requested_backend="cpu")
    res_after = eng_after.match_embedding(eng_after.extract_embedding(probe), db)
    assert res_after.is_match is True and res_after.matched_key == "student_a"
    tk_driver.assert_no_errors()


def test_pw_16_ui_auto_send_after_attendance_vs_camera_and_smtp(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    local_smtp_server: LocalSmtpServer,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-16: auto_send_after_attendance=True x finite mocked camera x automatic LocalSmtpServer delivery."""
    info = _require_entrypoint("cpu")
    core = _import_core()

    _enroll_identities(core, isolated_workspace, face_fixtures, ("student_a",))
    core.storage.ContactsStore(str(isolated_workspace.contacts_path)).save(
        {"Dean": {"email": "dean@uni.uz"}}
    )
    isolated_workspace.write_json(
        isolated_workspace.smtp_settings_path,
        {
            **isolated_workspace.read_json(isolated_workspace.smtp_settings_path),
            "smtp_port": local_smtp_server.port,
            "security_mode": "none",
            "auto_send_after_attendance": True,
        },
    )
    today_name = dt.datetime.now().strftime("%A")
    sched = isolated_workspace.read_json(isolated_workspace.schedule_path)
    sched[today_name] = _active_ontime_day_schedule()
    isolated_workspace.write_json(isolated_workspace.schedule_path, sched)

    frame_a = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    )
    blank = face_fixtures.make_non_face_frame("blank")
    mock_camera_factory.register(0, lambda: MockVideoCapture([frame_a, blank], opened=True, loop=False))
    mock_camera_factory.register("0", lambda: MockVideoCapture([frame_a, blank], opened=True, loop=False))

    _launch_app(info, tk_driver, isolated_workspace, video_capture_factory=mock_camera_factory)
    start_btn = _click_any_button(tk_driver, ("davomatni boshlash", "boshlash", "start"))
    assert start_btn is not None, "Start attendance button not found"

    delivered = tk_driver.pump_until(lambda: len(local_smtp_server.messages) >= 1, timeout=6.0)
    if not delivered:
        # Stop session explicitly in case auto-send runs on session stop
        _click_any_button(tk_driver, ("to'xtatish", "yakunlash", "stop"))
        delivered = tk_driver.pump_until(lambda: len(local_smtp_server.messages) >= 1, timeout=6.0)

    assert delivered, "Expected automatic email delivery when auto_send_after_attendance=True"
    msg = local_smtp_server.messages[0]
    assert "dean@uni.uz" in msg.rcpt_to
    assert any(att.filename.endswith(".xlsx") for att in msg.attachments)
    tk_driver.assert_no_errors()


def test_pw_17_onnx_detector_threshold_and_size_vs_transformed_and_negatives(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """PW-17: ONNX YuNet detector_score_threshold & input size x transformed vs negative frames on cuda entrypoint."""
    _require_entrypoint("cuda")
    core = _import_core()

    transformed = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0]),
        size=(640, 480),
        scale=0.85,
        angle=10.0,
        brightness=0.85,
    )
    negatives = [
        face_fixtures.load_bgr(face_fixtures.get_negative_path(name))
        for name in (
            "non_face_cat.png",
            "non_face_checkerboard.png",
            "non_face_blank.png",
            "non_face_noise.png",
        )
    ]

    cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    cfg.recognition.detector_score_threshold = 0.5
    cfg.recognition.face_input_width = 320
    cfg.recognition.face_input_height = 320
    eng_normal = core.recognition.FaceEngine(cfg.recognition, requested_backend="cuda")
    assert len(eng_normal.detect_faces(transformed)) == 1
    for neg in negatives:
        assert neg is not None
        assert len(eng_normal.detect_faces(neg)) == 0

    cfg_strict = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    cfg_strict.recognition.detector_score_threshold = 0.999
    eng_strict = core.recognition.FaceEngine(cfg_strict.recognition, requested_backend="cuda")
    assert len(eng_strict.detect_faces(transformed)) == 0

    cfg_recover = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    cfg_recover.recognition.detector_score_threshold = 0.6
    eng_recover = core.recognition.FaceEngine(cfg_recover.recognition, requested_backend="cuda")
    assert len(eng_recover.detect_faces(transformed)) == 1


def test_pw_18_thread_safe_camera_stop_and_wm_delete_vs_looping_stream(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-18: Thread-safe queue+after() UI marshaling + idempotent stop + WM_DELETE_WINDOW x looping stream."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    _enroll_identities(core, isolated_workspace, face_fixtures, ("student_a", "student_b"))

    today_name = dt.datetime.now().strftime("%A")
    sched = isolated_workspace.read_json(isolated_workspace.schedule_path)
    sched[today_name] = _active_ontime_day_schedule()
    isolated_workspace.write_json(isolated_workspace.schedule_path, sched)

    frames = [
        face_fixtures.make_transformed_frame(
            face_fixtures.load_bgr(face_fixtures.get_identity_paths(ident)[0])
        )
        for ident in ("student_a", "student_b")
    ]
    mock_camera_factory.register(0, lambda: MockVideoCapture(frames, opened=True, loop=True))
    mock_camera_factory.register("0", lambda: MockVideoCapture(frames, opened=True, loop=True))

    _launch_app(info, tk_driver, isolated_workspace, video_capture_factory=mock_camera_factory)
    calls_before = len(mock_camera_factory.calls)
    start_btn = _click_any_button(tk_driver, ("davomatni boshlash", "boshlash", "start"))
    assert start_btn is not None, "Start attendance button not found"
    assert tk_driver.pump_until(
        lambda: len(mock_camera_factory.calls) > calls_before, timeout=3.0
    ), "Expected CameraSessionController to open a fresh capture after starting attendance"
    session_cap = mock_camera_factory.created_captures[-1]
    assert not session_cap.released
    tk_driver.pump(120)

    # Idempotent stop invocation (twice)
    stop_btn1 = _click_any_button(tk_driver, ("to'xtatish", "yakunlash", "stop"))
    assert stop_btn1 is not None, "Stop attendance button not found on first click"
    tk_driver.pump(50)
    stop_btn2 = _click_any_button(tk_driver, ("to'xtatish", "yakunlash", "stop"))
    assert stop_btn2 is not None, "Stop attendance button not found on second click"
    tk_driver.pump(50)

    if tk_driver.root is not None:
        proto = tk_driver.root.protocol("WM_DELETE_WINDOW")
        if proto:
            tk_driver.root.tk.call(proto)
            try:
                if tk_driver.root.winfo_exists():
                    tk_driver.pump(80)
            except tk.TclError:
                pass

    deadline = time.monotonic() + 3.0
    while not session_cap.released and time.monotonic() < deadline:
        try:
            if tk_driver.root is not None and tk_driver.root.winfo_exists():
                tk_driver.pump(20)
            else:
                time.sleep(0.02)
        except tk.TclError:
            time.sleep(0.02)
    assert session_cap.released is True
    tk_driver.assert_no_errors()


def test_pw_19_ui_validation_rejects_bad_edits_preserving_runtime(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    local_smtp_server: LocalSmtpServer,
    tk_driver: HeadlessTkDriver,
) -> None:
    """PW-19: Invalid UI edits rejected by validate_smtp_settings / validate_app_settings without corrupting runtime."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    _enroll_identities(core, isolated_workspace, face_fixtures, ("student_a",))

    isolated_workspace.write_json(
        isolated_workspace.smtp_settings_path,
        {
            **isolated_workspace.read_json(isolated_workspace.smtp_settings_path),
            "smtp_port": local_smtp_server.port,
        },
    )

    _launch_app(info, tk_driver, isolated_workspace)

    # Invalid SMTP port -> error dialog & preserved valid port
    _open_screen(tk_driver, ("smtp sozlamalari", "smtp"))
    port_w = _find_input_widget(
        tk_driver, ("port", "smtp_port"), expected_values=(str(local_smtp_server.port),)
    )
    _set_input_widget(tk_driver, port_w, "99999")
    _save_current_screen(tk_driver)
    assert any(
        d["module"] == "messagebox" and d["func"] in ("showerror", "showwarning")
        for d in tk_driver.dialog_calls
    )
    assert isolated_workspace.read_json(isolated_workspace.smtp_settings_path)["smtp_port"] == local_smtp_server.port
    _close_top_dialog_if_any(tk_driver)

    # Invalid cosine_threshold=1.5 -> error dialog & preserved valid threshold
    calls_before = len(tk_driver.dialog_calls)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))
    cos_w = _find_input_widget(tk_driver, ("cosine", "kosinus"), expected_values=("0.363",))
    _set_input_widget(tk_driver, cos_w, "1.5")
    _save_current_screen(tk_driver)
    new_calls = tk_driver.dialog_calls[calls_before:]
    assert any(
        d["module"] == "messagebox" and d["func"] in ("showerror", "showwarning")
        for d in new_calls
    )
    assert float(
        isolated_workspace.read_json(isolated_workspace.app_settings_path)["recognition"]["cosine_threshold"]
    ) == pytest.approx(0.363, abs=1e-4)

    # Working SMTP delivery still succeeds with preserved config
    smtp_cfg = core.config.load_smtp_settings(str(isolated_workspace.smtp_settings_path))
    core.mailer.send_attendance_email(smtp_cfg, "dean@uni.uz")
    assert len(local_smtp_server.messages) == 1
    tk_driver.assert_no_errors()


def test_pw_20_multi_face_frame_x_late_schedule_x_excel_and_similarity(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
) -> None:
    """PW-20: Multi-face frame x ScheduleEvaluator on-time->late transition x 3-sheet Excel x similarity."""
    _require_entrypoint("cpu")
    core = _import_core()

    # Verify requirements stack packages are importable (#1)
    for mod in ("cv2", "numpy", "onnxruntime", "PIL", "pandas", "openpyxl", "matplotlib", "scipy"):
        importlib.import_module(mod)

    engine, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b", "student_c")
    )
    a_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    b_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[5])
    c_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_c")[5])
    assert a_bgr is not None and b_bgr is not None and c_bgr is not None

    multi = face_fixtures.make_multi_face_frame(a_bgr, b_bgr, size=(640, 480))
    faces = engine.detect_faces(multi)
    assert len(faces) >= 2

    sched = {"Monday": {"start": "09:00", "late": "09:15", "end": "10:00"}}
    evaluator = core.attendance.ScheduleEvaluator()
    t_ontime = dt.datetime(2026, 11, 30, 9, 5)
    t_late = dt.datetime(2026, 11, 30, 9, 20)
    t_end = dt.datetime(2026, 11, 30, 10, 5)

    assert _decision_summary(evaluator.evaluate(sched, t_ontime))[:2] == (True, False)
    assert _decision_summary(evaluator.evaluate(sched, t_late))[:2] == (True, True)

    session = _make_attendance_session(
        core, db, day_schedule=sched["Monday"], ref_date=dt.date(2026, 11, 30)
    )
    for f in faces:
        emb = engine.extract_embedding(multi, f)
        res = engine.match_embedding(emb, db)
        assert res.is_match is True
        session.mark_detection(res.matched_key, res, t_ontime)

    res_c = engine.match_embedding(engine.extract_embedding(c_bgr), db)
    assert res_c.is_match is True and res_c.matched_key == "student_c"
    session.mark_detection(res_c.matched_key, res_c, t_late)
    session.finalize_absences(t_end)

    recs = session.get_records()
    assert _record_status(recs["student_a"]) == "Kelgan"
    assert _record_status(recs["student_b"]) == "Kelgan"
    assert _record_status(recs["student_c"]) == "Kech qolgan"

    cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    art = core.reporting.export_attendance_report(
        recs, str(isolated_workspace.reports_dir), "pw20", cfg.reporting_ui
    )
    xl, _ = _extract_report_paths(art, isolated_workspace.reports_dir)
    wb = _assert_valid_3sheet_excel_with_linechart(xl)
    dav_vals = [str(c) for row in wb["Davomat"].iter_rows(values_only=True) for c in row if c is not None]
    assert dav_vals.count("Kelgan") >= 2
    assert dav_vals.count("Kech qolgan") >= 1

    sim_pairs = core.reporting.compute_pairwise_similarity(db, metric="cosine")
    assert len(sim_pairs) == 3
