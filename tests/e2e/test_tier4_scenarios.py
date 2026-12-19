"""Tier 4 Real-World Multi-Step E2E Scenarios (`tests/e2e/test_tier4_scenarios.py`).

9 realistic user-lifecycle scenarios (S1-S9, 11 collected test executions across
``face.py`` and ``face_CUDA.py``) derived strictly from ``ORIGINAL_REQUEST.md``,
``PROJECT.md``, and ``TEST_INFRA.md``.

All imports of ``face``, ``face_CUDA``, and ``attendance_app.*`` are strictly lazy
inside test execution helpers so ``pytest --collect-only`` remains collection-safe.
"""

from __future__ import annotations

import datetime as dt
import gc
import hashlib
import importlib
import inspect
import threading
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

pytestmark = pytest.mark.tier4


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
    names = ("config", "storage", "recognition", "attendance", "reporting", "mailer")
    loaded: dict[str, Any] = {}
    for name in names:
        mod_name = f"attendance_app.{name}"
        try:
            loaded[name] = importlib.import_module(mod_name)
        except Exception as exc:
            pytest.fail(f"Failed to lazily import {mod_name}: {type(exc).__name__}: {exc}")
    return SimpleNamespace(**loaded)


# ---------------------------------------------------------------------------
# Opaque-Box App, Storage, Reporting & UI Helpers
# ---------------------------------------------------------------------------


def _snapshot_repo_files() -> dict[Path, str | None]:
    targets = (
        REPO_ROOT / "smtp_settings.json",
        REPO_ROOT / "contacts.json",
        REPO_ROOT / "s.json",
        REPO_ROOT / "face_database.npy",
    )
    return {
        p: (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
        for p in targets
    }


def _assert_repo_unmodified(snapshot: dict[Path, str | None]) -> None:
    for path, expected in snapshot.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        assert actual == expected, f"Repo root file mutated during E2E scenario: {path}"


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
    num_images: int = 6,
) -> tuple[Any, dict[str, Any]]:
    cfg = core.config.load_app_settings(str(ws.app_settings_path))
    engine = core.recognition.FaceEngine(cfg.recognition, requested_backend=backend)
    db: dict[str, Any] = {}
    for idx, ident in enumerate(identities):
        paths = [str(p) for p in face_fixtures.get_identity_paths(ident)[:num_images]]
        encodings, errors = engine.enroll_images(paths)
        assert len(encodings) >= cfg.recognition.min_enrollment_images, (
            f"Enrollment failed for {ident}: {len(encodings)} encodings, errors={errors}"
        )
        for enc in encodings:
            assert enc.dtype == np.float32 and enc.shape == (128,)
        db[ident] = {
            "name": ident,
            "surname": f"Familiya{idx}",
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


def _post_end_timestamp(
    day_schedule: dict[str, str],
    ref_date: dt.date | None = None,
) -> dt.datetime:
    """Return a same-day datetime strictly after ``day_schedule['end']`` (clamped at 23:59:59)."""
    base_date = ref_date or dt.date.today()
    end_h, end_m = (int(part) for part in day_schedule["end"].split(":"))
    end_dt = dt.datetime.combine(base_date, dt.time(end_h, end_m))
    day_cap = dt.datetime.combine(base_date, dt.time(23, 59, 59))
    return min(end_dt + dt.timedelta(minutes=5), day_cap)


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


def _run_camera_controller(
    core: SimpleNamespace,
    cfg: Any,
    engine: Any,
    session: Any,
    db: dict[str, Any],
    mock_camera_factory: MockVideoCaptureFactory,
) -> list[np.ndarray]:
    emitted_frames: list[np.ndarray] = []
    stop_ev = threading.Event()

    def _on_event(ev: Any) -> None:
        frame = ev.get("frame") if isinstance(ev, dict) else getattr(ev, "frame", None)
        if isinstance(frame, np.ndarray):
            emitted_frames.append(frame)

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
        "on_event": _on_event,
        "callback": _on_event,
        "event_callback": _on_event,
        "emit_frames": True,
    }
    ctrl = ctrl_cls(**{k: v for k, v in cand.items() if k in sig.parameters})
    for runner_name in ("run_blocking", "run", "start", "run_once"):
        runner = getattr(ctrl, runner_name, None)
        if callable(runner):
            handle = runner()
            if isinstance(handle, threading.Thread):
                handle.join(timeout=5.0)
            break
    if hasattr(ctrl, "join"):
        ctrl.join(timeout=5.0)
    return emitted_frames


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


def _decision_state(decision: Any) -> tuple[bool, bool, str]:
    is_active = getattr(decision, "is_active", None)
    if is_active is None:
        st = str(
            getattr(decision, "state", getattr(decision, "status", getattr(decision, "mode", "")))
        ).lower()
        is_active = st in {"active", "ontime", "on_time", "late", "running"}
    is_late = bool(getattr(decision, "is_late", False))
    if not is_late:
        st = str(getattr(decision, "state", getattr(decision, "status", ""))).lower()
        if "late" in st or "kech" in st:
            is_late = True
    next_win = getattr(decision, "next_window", None)
    target_day = str(
        getattr(next_win, "day", "")
        if next_win is not None
        else getattr(
            decision,
            "target_day",
            getattr(decision, "next_day", getattr(decision, "day_name", "")),
        )
    )
    return bool(is_active), is_late, target_day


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
    assert excel_path is not None and excel_path.is_file()
    return excel_path, chart_path


def _verify_3sheet_excel_and_chart(excel_path: Path, png_path: Path | None = None) -> openpyxl.Workbook:
    wb = openpyxl.load_workbook(excel_path)
    assert {"Davomat", "Ehtimollik Tahlili", "ChartData"}.issubset(set(wb.sheetnames)), (
        f"Expected 3 sheets, got {wb.sheetnames}"
    )
    with zipfile.ZipFile(excel_path, "r") as zf:
        chart_xmls = [n for n in zf.namelist() if n.startswith("xl/charts/") and n.endswith(".xml")]
        assert chart_xmls, f"Missing embedded chart XML in {excel_path}"
        xml_text = b"".join(zf.read(n) for n in chart_xmls).decode("utf-8", errors="ignore")
        assert "lineChart" in xml_text, "Expected embedded LineChart in Ehtimollik Tahlili"
    if png_path is not None and png_path.is_file():
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    return wb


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
            w for w in driver.walk_widgets(container) if isinstance(w, (tk.Button, ttk.Button))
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
        notebooks = [w for w in driver.walk_widgets(container) if isinstance(w, ttk.Notebook)]
        for nb in notebooks:
            for alias in aliases:
                al = alias.lower()
                for tab_id in nb.tabs():
                    if al in str(nb.tab(tab_id, "text")).strip().lower():
                        nb.select(tab_id)
                        driver.pump(30)
                        return nb
    return None


def _open_screen(driver: HeadlessTkDriver, aliases: Sequence[str]) -> tk.Misc:
    widget = _click_any_button(driver, aliases)
    assert widget is not None, f"Screen button/tab not found for aliases={aliases}"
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
                if isinstance(w, input_types) and _get_widget_value(w) in expected_set:
                    return w

        # Strategy C: Widget name match
        for alias in label_aliases:
            norm = alias.lower().replace(" ", "_")
            for w in scope_widgets:
                if isinstance(w, input_types) and norm in w.winfo_name().lower():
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

        for nb in [w for w in all_widgets if isinstance(w, ttk.Notebook)]:
            for tab_id in nb.tabs():
                nb.select(tab_id)
                driver.pump(10)
                tab_widget = nb.nametowidget(tab_id)
                found = _search_scope(driver.walk_widgets(tab_widget))
                if found is not None:
                    return found

    raise LookupError(
        f"Input widget not found for aliases={label_aliases}, expected_values={expected_values}"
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


def _find_contact_entries(driver: HeadlessTkDriver, container: tk.Misc) -> tuple[tk.Misc, tk.Misc]:
    try:
        name_w = _find_input_widget(
            driver, ("ism", "nom", "name", "fio", "kontakt"), input_types=(tk.Entry, ttk.Entry)
        )
        email_w = _find_input_widget(
            driver, ("email", "pochta", "manzil"), input_types=(tk.Entry, ttk.Entry)
        )
        if name_w is not email_w:
            return name_w, email_w
    except LookupError:
        pass
    entries = driver.find_entries(container)
    assert len(entries) >= 2, f"Expected >= 2 Entry fields in Contacts screen, got {len(entries)}"
    return entries[0], entries[1]


def _select_contact_in_ui(driver: HeadlessTkDriver, container: tk.Misc, needle: str) -> bool:
    for w in driver.walk_widgets(container):
        if isinstance(w, tk.Listbox):
            for idx in range(w.size()):
                if needle in str(w.get(idx)):
                    w.selection_clear(0, tk.END)
                    w.selection_set(idx)
                    w.activate(idx)
                    w.event_generate("<<ListboxSelect>>")
                    driver.pump(20)
                    return True
        elif isinstance(w, ttk.Treeview):
            for iid in w.get_children():
                item = w.item(iid)
                text_blob = " ".join(str(v) for v in (item.get("text", ""), *item.get("values", ())))
                if needle in text_blob:
                    w.selection_set(iid)
                    w.focus(iid)
                    w.event_generate("<<TreeviewSelect>>")
                    driver.pump(20)
                    return True
    return False


def _collect_contact_display_rows(driver: HeadlessTkDriver, container: tk.Misc) -> list[str]:
    rows: list[str] = []
    for w in driver.walk_widgets(container):
        if isinstance(w, tk.Listbox):
            for idx in range(w.size()):
                rows.append(str(w.get(idx)))
        elif isinstance(w, ttk.Treeview):
            for iid in w.get_children():
                item = w.item(iid)
                rows.append(" ".join(str(v) for v in (item.get("text", ""), *item.get("values", ()))))
    return rows


def _save_current_screen(driver: HeadlessTkDriver) -> None:
    btn = _click_any_button(driver, ("saqlash", "save", "qo'llash", "apply"))
    assert btn is not None, "Save button not found on active screen"
    driver.pump(50)


def _close_top_dialog_if_any(driver: HeadlessTkDriver) -> None:
    containers = _active_containers(driver)
    if len(containers) > 1 and isinstance(containers[0], tk.Toplevel):
        btn = _click_any_button(
            driver, ("yopish", "bekor", "orqaga", "close", "cancel"), root_widget=containers[0]
        )
        if btn is None and containers[0].winfo_exists():
            containers[0].destroy()
            driver.pump(20)


# ---------------------------------------------------------------------------
# S1-S9: Realistic Multi-Step E2E Scenarios
# ---------------------------------------------------------------------------


def test_s1_morning_lecture_attendance_lifecycle_cpu(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    tk_driver: HeadlessTkDriver,
) -> None:
    """S1: Cold launch face.py -> enroll 3 students -> on-time/late/absent/unknown -> Excel + PNG."""
    repo_snap = _snapshot_repo_files()
    info = _require_entrypoint("cpu")
    core = _import_core()

    _launch_app(info, tk_driver, isolated_workspace, video_capture_factory=mock_camera_factory)

    # Enroll 3 students (6 images each) via SFace pipeline + verify DB schema
    engine, db = _enroll_identities(
        core,
        isolated_workspace,
        face_fixtures,
        ("student_a", "student_b", "student_c"),
        backend="cpu",
        num_images=6,
    )
    assert set(db.keys()) == {"student_a", "student_b", "student_c"}

    # Simulate morning lecture stream: on-time (student_a + unknown_person + blank), then late (student_b)
    frame_a = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]),
        angle=4.0,
        brightness=0.95,
    )
    frame_u = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("unknown_person")[0])
    )
    frame_b = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[5])
    )
    frame_blank = face_fixtures.make_non_face_frame("blank")

    day_sched = {"start": "09:00", "late": "09:15", "end": "10:00"}
    session = _make_attendance_session(
        core,
        db,
        day_schedule=day_sched,
        mark_absent_on_finish=True,
        ref_date=dt.date(2026, 11, 30),
    )

    t_ontime = dt.datetime(2026, 11, 30, 9, 5)
    t_late = dt.datetime(2026, 11, 30, 9, 20)
    t_end = dt.datetime(2026, 11, 30, 10, 5)

    for frm in (frame_a, frame_u, frame_blank):
        for f in engine.detect_faces(frm):
            res = engine.match_embedding(engine.extract_embedding(frm, f), db)
            session.mark_detection(res.matched_key, res, t_ontime)

    for f in engine.detect_faces(frame_b):
        res_b = engine.match_embedding(engine.extract_embedding(frame_b, f), db)
        session.mark_detection(res_b.matched_key, res_b, t_late)

    session.finalize_absences(t_end)
    records = session.get_records()
    assert _record_status(records["student_a"]) == "Kelgan"
    assert _record_status(records["student_b"]) == "Kech qolgan"
    assert _record_status(records["student_c"]) == "Kelmagan"
    # Unknown person must not overwrite enrolled student records
    assert len([k for k in ("student_a", "student_b", "student_c") if k in records]) == 3

    cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    artifacts = core.reporting.export_attendance_report(
        records, str(isolated_workspace.reports_dir), "s1_morning", cfg.reporting_ui
    )
    excel_path, chart_path = _extract_report_paths(artifacts, isolated_workspace.reports_dir)
    _verify_3sheet_excel_and_chart(excel_path, chart_path)

    _, probs, _, n_students = core.reporting.calculate_binomial_distribution(records, 0.8)
    assert n_students == 3
    assert sum(probs) == pytest.approx(1.0, abs=1e-4)

    tk_driver.assert_no_errors()
    _assert_repo_unmodified(repo_snap)


def test_s2_in_app_smtp_config_persistence_and_live_delivery(
    isolated_workspace: IsolatedWorkspace,
    smtp_server_factory: Any,
) -> None:
    """S2: SMTP Sozlamalari edit -> save -> restart -> verify UI & JSON -> live STARTTLS + .xlsx email."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    srv: LocalSmtpServer = smtp_server_factory(
        security_mode="starttls",
        expected_credentials=("sender@school.uz", "StrongPass!23"),
    )

    with HeadlessTkDriver() as drv1:
        _launch_app(info, drv1, isolated_workspace)
        _open_screen(drv1, ("smtp sozlamalari", "smtp"))

        host_w = _find_input_widget(drv1, ("server", "host", "smtp_server"), expected_values=("127.0.0.1",))
        port_w = _find_input_widget(drv1, ("port", "smtp_port"), expected_values=("2525",))
        email_w = _find_input_widget(drv1, ("email", "pochta"), expected_values=("attendance@example.test",))
        pass_w = _find_input_widget(drv1, ("parol", "password"), expected_values=("test-password",))
        sec_w = _find_input_widget(
            drv1, ("xavfsizlik", "security", "tls", "ssl"), expected_values=("none", "starttls", "ssl")
        )
        timeout_w = _find_input_widget(drv1, ("timeout", "kutish"), expected_values=("5.0", "5"))

        _set_input_widget(drv1, host_w, "127.0.0.1")
        _set_input_widget(drv1, port_w, str(srv.port))
        _set_input_widget(drv1, email_w, "sender@school.uz")
        _set_input_widget(drv1, pass_w, "StrongPass!23")
        _set_input_widget(drv1, sec_w, "starttls")
        _set_input_widget(drv1, timeout_w, "5.0")
        _save_current_screen(drv1)

    gc.collect()

    # Simulated restart: verify both UI and JSON persisted values
    with HeadlessTkDriver() as drv2:
        _launch_app(info, drv2, isolated_workspace)
        _open_screen(drv2, ("smtp sozlamalari", "smtp"))

        r_host = _find_input_widget(drv2, ("server", "host", "smtp_server"), expected_values=("127.0.0.1",))
        r_port = _find_input_widget(drv2, ("port", "smtp_port"), expected_values=(str(srv.port),))
        r_email = _find_input_widget(drv2, ("email", "pochta"), expected_values=("sender@school.uz",))
        assert _get_widget_value(r_host) == "127.0.0.1"
        assert _get_widget_value(r_port) == str(srv.port)
        assert _get_widget_value(r_email) == "sender@school.uz"

    app_cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    smtp_cfg = core.config.load_smtp_settings(str(isolated_workspace.smtp_settings_path))
    assert smtp_cfg.security_mode == "starttls"
    assert smtp_cfg.smtp_port == srv.port

    records = {
        "student_a": {"name": "student_a", "status": "Kelgan", "time": "09:04"},
        "student_b": {"name": "student_b", "status": "Kech qolgan", "time": "09:20"},
    }
    artifacts = core.reporting.export_attendance_report(
        records, str(isolated_workspace.reports_dir), "s2_report", app_cfg.reporting_ui
    )
    excel_path, _ = _extract_report_paths(artifacts, isolated_workspace.reports_dir)

    core.mailer.send_attendance_email(
        smtp_cfg, "recipient@example.test", attachment_path=str(excel_path)
    )
    assert len(srv.messages) == 1
    cap = srv.messages[0]
    assert cap.tls_used is True
    assert cap.auth_username == "sender@school.uz"
    assert cap.auth_password == "StrongPass!23"
    assert cap.rcpt_to == ["recipient@example.test"]
    assert len(cap.attachments) == 1
    att_file = isolated_workspace.root / "s2_delivered.xlsx"
    att_file.write_bytes(cap.attachments[0].data)
    _verify_3sheet_excel_and_chart(att_file)


def test_s3_in_app_stock_parameters_validation_persistence_and_reset(
    isolated_workspace: IsolatedWorkspace,
) -> None:
    """S3: Tizim Sozlamalari invalid input rejection -> multi-section edit -> restart -> reset defaults."""
    info = _require_entrypoint("cpu")
    core = _import_core()

    with HeadlessTkDriver() as drv1:
        _launch_app(info, drv1, isolated_workspace)
        _open_screen(drv1, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))

        cos_w = _find_input_widget(
            drv1, ("cosine", "kosinus", "cosine_threshold"), expected_values=("0.363",), tab_aliases=("tanib", "recognition")
        )
        # Out-of-range threshold rejected
        _set_input_widget(drv1, cos_w, "2.5")
        _save_current_screen(drv1)
        assert any(
            d["module"] == "messagebox" and d["func"] in ("showerror", "showwarning")
            for d in drv1.dialog_calls
        )
        assert float(
            isolated_workspace.read_json(isolated_workspace.app_settings_path)["recognition"]["cosine_threshold"]
        ) == pytest.approx(0.363, abs=1e-4)

        # Valid multi-section custom edits (re-find widgets after Save attempt)
        settings_screen = ("tizim sozlamalari", "tizim", "sozlamalar", "settings")
        cos_w = _ensure_screen_and_find(
            drv1,
            settings_screen,
            ("cosine", "kosinus", "cosine_threshold"),
            expected_values=("0.363", "2.5"),
            tab_aliases=("tanib", "recognition"),
        )
        min_img_w = _find_input_widget(
            drv1, ("min_enrollment", "minimal rasm", "rasm soni"), expected_values=("5",), tab_aliases=("tanib", "recognition")
        )
        skip_w = _find_input_widget(
            drv1, ("process_every_n_frames", "kadr", "skip"), expected_values=("1",), tab_aliases=("kamera", "camera")
        )
        scale_w = _find_input_widget(
            drv1, ("overlay_font_scale", "shrift"), expected_values=("0.7",), tab_aliases=("kamera", "camera")
        )
        poll_w = _find_input_widget(
            drv1, ("schedule_poll", "tekshirish", "interval"), expected_values=("0.2",), tab_aliases=("jadval", "schedule")
        )
        xl_pre_w = _find_input_widget(
            drv1, ("excel_prefix", "excel prefiks"), expected_values=("davomat",), tab_aliases=("yo'l", "path", "fayl")
        )

        _set_input_widget(drv1, cos_w, "0.42")
        _set_input_widget(drv1, min_img_w, "4")
        _set_input_widget(drv1, skip_w, "2")
        _set_input_widget(drv1, scale_w, "1.1")
        _set_input_widget(drv1, poll_w, "0.5")
        _set_input_widget(drv1, xl_pre_w, "custom_davomat")
        _save_current_screen(drv1)

    gc.collect()

    # Restart #2: verify persistence, then reset-to-defaults
    with HeadlessTkDriver(messagebox_answers={"askyesno": True}) as drv2:
        _launch_app(info, drv2, isolated_workspace)
        _open_screen(drv2, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))

        persisted_cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
        assert persisted_cfg.recognition.cosine_threshold == pytest.approx(0.42, abs=1e-4)
        assert persisted_cfg.recognition.min_enrollment_images == 4
        assert persisted_cfg.camera.process_every_n_frames == 2
        assert persisted_cfg.camera.overlay_font_scale == pytest.approx(1.1, abs=1e-4)
        assert persisted_cfg.schedule.schedule_poll_interval_sec == pytest.approx(0.5, abs=1e-4)
        assert persisted_cfg.paths.excel_prefix == "custom_davomat"

        r_cos = _find_input_widget(
            drv2, ("cosine", "kosinus", "cosine_threshold"), expected_values=("0.42",), tab_aliases=("tanib", "recognition")
        )
        assert float(_get_widget_value(r_cos)) == pytest.approx(0.42, abs=1e-4)

        reset_btn = _click_any_button(drv2, ("tiklash", "standart", "default", "reset", "asl holat"))
        assert reset_btn is not None, "Reset-to-defaults button not found"
        _save_current_screen(drv2)

        defaults = core.config.AppSettings()
        restored = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
        assert restored.recognition.cosine_threshold == pytest.approx(
            defaults.recognition.cosine_threshold, abs=1e-4
        )
        assert restored.camera.process_every_n_frames == defaults.camera.process_every_n_frames
        assert restored.paths.excel_prefix == defaults.paths.excel_prefix


def test_s4_contacts_colon_utf8_crud_and_ssl_report_distribution(
    isolated_workspace: IsolatedWorkspace,
    smtp_server_factory: Any,
) -> None:
    """S4: Colon-safe UTF-8 contact CRUD -> restart persistence -> SSL report distribution."""
    info = _require_entrypoint("cpu")
    core = _import_core()
    srv: LocalSmtpServer = smtp_server_factory(
        security_mode="ssl",
        expected_credentials=("admin@uni.uz", "SslPass!99"),
    )

    isolated_workspace.write_json(
        isolated_workspace.smtp_settings_path,
        {
            **isolated_workspace.read_json(isolated_workspace.smtp_settings_path),
            "smtp_port": srv.port,
            "email": "admin@uni.uz",
            "password": "SslPass!99",
            "security_mode": "ssl",
        },
    )

    name_1 = "Dekan: O'zbekiston Milliy Universiteti (G'afurov)"
    name_2 = "Kafedra: Bo'lim Boshlig'i — Yo'ldoshev"
    name_3 = "Vaqtinchalik: O'chiriladigan"

    with HeadlessTkDriver(messagebox_answers={"askyesno": True}) as drv1:
        _launch_app(info, drv1, isolated_workspace)
        contacts_btn = _click_any_button(drv1, ("kontakt", "aloqa", "contact"))
        assert contacts_btn is not None, "Contacts screen button/tab not found"
        drv1.pump(40)
        contacts_container = _active_containers(drv1)[0]

        def _ui_upsert_contact(cname: str, cemail: str, update_mode: bool = False) -> None:
            if update_mode:
                assert _select_contact_in_ui(drv1, contacts_container, cname), (
                    f"Could not select {cname!r} in Contacts UI list before update"
                )
            name_w, email_w = _find_contact_entries(drv1, contacts_container)
            _set_input_widget(drv1, name_w, cname)
            _set_input_widget(drv1, email_w, cemail)
            btn_aliases = (
                ("yangilash", "tahrirlash", "o'zgartirish", "saqlash", "qo'shish", "update", "edit", "save", "add")
                if update_mode
                else ("qo'shish", "saqlash", "add", "save")
            )
            action_btn = _click_any_button(drv1, btn_aliases, root_widget=contacts_container)
            assert action_btn is not None, f"Contacts add/update button not found ({btn_aliases})"
            drv1.pump(30)

        _ui_upsert_contact(name_1, "dekan.gafurov@uni.uz")
        _ui_upsert_contact(name_2, "yoldoshev@uni.uz")
        _ui_upsert_contact(name_3, "temp@uni.uz")
        _ui_upsert_contact(name_1, "dekan.updated@uni.uz", update_mode=True)

        assert _select_contact_in_ui(drv1, contacts_container, name_3), (
            f"Could not select {name_3!r} in Contacts UI list before deletion"
        )
        del_btn = _click_any_button(
            drv1, ("o'chirish", "ochirish", "delete", "remove"), root_widget=contacts_container
        )
        assert del_btn is not None, "Contacts delete button not found"
        drv1.pump(30)

        # Persist explicitly if Contacts screen has a standalone Save button
        if _click_any_button(drv1, ("saqlash", "save"), root_widget=contacts_container) is not None:
            drv1.pump(30)

    gc.collect()

    raw_contacts = isolated_workspace.read_json(isolated_workspace.contacts_path)
    assert name_1 in raw_contacts and raw_contacts[name_1]["email"] == "dekan.updated@uni.uz"
    assert name_2 in raw_contacts and raw_contacts[name_2]["email"] == "yoldoshev@uni.uz"
    assert name_3 not in raw_contacts

    with HeadlessTkDriver() as drv2:
        _launch_app(info, drv2, isolated_workspace)
        contacts_btn2 = _click_any_button(drv2, ("kontakt", "aloqa", "contact"))
        assert contacts_btn2 is not None, "Contacts screen button/tab not found after restart"
        drv2.pump(40)
        contacts_container2 = _active_containers(drv2)[0]
        displayed_rows = _collect_contact_display_rows(drv2, contacts_container2)
        joined_display = "\n".join(displayed_rows)
        assert name_1 in joined_display, f"Expected {name_1!r} in restarted Contacts UI: {displayed_rows}"
        assert "dekan.updated@uni.uz" in joined_display
        assert name_2 in joined_display, f"Expected {name_2!r} in restarted Contacts UI: {displayed_rows}"
        assert name_3 not in joined_display, f"Deleted contact {name_3!r} still in UI: {displayed_rows}"

        reloaded = core.storage.ContactsStore(str(isolated_workspace.contacts_path)).load()
        assert reloaded[name_1]["email"] == "dekan.updated@uni.uz"

    app_cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    smtp_cfg = core.config.load_smtp_settings(str(isolated_workspace.smtp_settings_path))
    records = {
        "O'tkirbek": {"name": "O'tkirbek", "status": "Kelgan", "time": "09:01"},
        "G'olib": {"name": "G'olib", "status": "Kelmagan", "time": "-"},
    }
    artifacts = core.reporting.export_attendance_report(
        records, str(isolated_workspace.reports_dir), "s4_ssl", app_cfg.reporting_ui
    )
    excel_path, _ = _extract_report_paths(artifacts, isolated_workspace.reports_dir)

    core.mailer.send_attendance_email(
        smtp_cfg, reloaded[name_1]["email"], attachment_path=str(excel_path)
    )
    assert len(srv.messages) == 1
    cap = srv.messages[0]
    assert cap.tls_used is True
    assert cap.rcpt_to == ["dekan.updated@uni.uz"]
    assert len(cap.attachments) == 1
    att_file = isolated_workspace.root / "s4_ssl.xlsx"
    att_file.write_bytes(cap.attachments[0].data)
    _verify_3sheet_excel_and_chart(att_file)


def test_s5_runtime_behavior_controlled_by_ui_stock_settings(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    tk_driver: HeadlessTkDriver,
) -> None:
    """S5: UI stock settings (cosine_threshold, process_every_n_frames, overlay) control runtime behavior."""
    info = _require_entrypoint("cpu")
    core = _import_core()

    engine, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a",), backend="cpu", num_images=5
    )

    _launch_app(info, tk_driver, isolated_workspace)
    _open_screen(tk_driver, ("tizim sozlamalari", "tizim", "sozlamalar", "settings"))

    cos_w = _find_input_widget(
        tk_driver, ("cosine", "kosinus", "cosine_threshold"), expected_values=("0.363",), tab_aliases=("tanib", "recognition")
    )
    skip_w = _find_input_widget(
        tk_driver, ("process_every_n_frames", "kadr", "skip"), expected_values=("1",), tab_aliases=("kamera", "camera")
    )
    scale_w = _find_input_widget(
        tk_driver, ("overlay_font_scale", "shrift"), expected_values=("0.7",), tab_aliases=("kamera", "camera")
    )

    a_frame = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5]),
        angle=5.0,
        brightness=0.92,
    )
    blank = face_fixtures.make_non_face_frame("blank")
    five_seq = [blank, a_frame, a_frame, a_frame, blank]

    # Step 1: permissive threshold 0.35 + skip=1 -> student_a matched ("Kelgan")
    settings_screen = ("tizim sozlamalari", "tizim", "sozlamalar", "settings")
    _set_input_widget(tk_driver, cos_w, "0.35")
    _set_input_widget(tk_driver, skip_w, "1")
    _set_input_widget(tk_driver, scale_w, "0.8")
    _save_current_screen(tk_driver)

    cfg1 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    eng1 = core.recognition.FaceEngine(cfg1.recognition, requested_backend="cpu")
    sess1 = _make_attendance_session(
        core,
        db,
        day_schedule=_active_ontime_day_schedule(),
        mark_absent_on_finish=False,
        app_settings=cfg1,
    )
    mock_camera_factory.register(0, lambda: MockVideoCapture(five_seq, opened=True))
    mock_camera_factory.register("0", lambda: MockVideoCapture(five_seq, opened=True))
    frames1 = _run_camera_controller(core, cfg1, eng1, sess1, db, mock_camera_factory)
    assert _record_status(sess1.get_records()["student_a"]) == "Kelgan"

    # Step 2: strict threshold 0.99 + skip=1 -> identical frame rejected ("Nomalum" / not matched)
    cos_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("cosine", "kosinus", "cosine_threshold"),
        expected_values=("0.35",),
        tab_aliases=("tanib", "recognition"),
    )
    skip_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("process_every_n_frames", "kadr", "skip"),
        expected_values=("1",),
        tab_aliases=("kamera", "camera"),
    )
    _set_input_widget(tk_driver, cos_w, "0.99")
    _set_input_widget(tk_driver, skip_w, "1")
    _save_current_screen(tk_driver)

    cfg2 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    eng2 = core.recognition.FaceEngine(cfg2.recognition, requested_backend="cpu")
    assert eng2.match_embedding(eng2.extract_embedding(a_frame), db).is_match is False

    # Step 3: threshold 0.35 + skip=5 + overlay scale 1.4 -> 0 student matches due to frame skip
    cos_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("cosine", "kosinus", "cosine_threshold"),
        expected_values=("0.99",),
        tab_aliases=("tanib", "recognition"),
    )
    skip_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("process_every_n_frames", "kadr", "skip"),
        expected_values=("1",),
        tab_aliases=("kamera", "camera"),
    )
    scale_w = _ensure_screen_and_find(
        tk_driver,
        settings_screen,
        ("overlay_font_scale", "shrift"),
        expected_values=("0.8",),
        tab_aliases=("kamera", "camera"),
    )
    _set_input_widget(tk_driver, cos_w, "0.35")
    _set_input_widget(tk_driver, skip_w, "5")
    _set_input_widget(tk_driver, scale_w, "1.4")
    _save_current_screen(tk_driver)

    cfg3 = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    assert cfg3.camera.process_every_n_frames == 5
    assert cfg3.camera.overlay_font_scale == pytest.approx(1.4, abs=1e-4)
    eng3 = core.recognition.FaceEngine(cfg3.recognition, requested_backend="cpu")
    sess3 = _make_attendance_session(
        core,
        db,
        day_schedule=_active_ontime_day_schedule(),
        mark_absent_on_finish=False,
        app_settings=cfg3,
    )
    mock_camera_factory.register(0, lambda: MockVideoCapture(five_seq, opened=True))
    mock_camera_factory.register("0", lambda: MockVideoCapture(five_seq, opened=True))
    frames3 = _run_camera_controller(core, cfg3, eng3, sess3, db, mock_camera_factory)
    recs3 = sess3.get_records()
    assert "student_a" not in recs3 or _record_status(recs3["student_a"]) != "Kelgan"
    assert frames1
    assert any(not np.array_equal(f, blank) for f in frames1)
    assert isinstance(frames3, list)
    tk_driver.assert_no_errors()


def test_s6_face_cuda_launch_fallback_and_attendance_parity(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    tk_driver: HeadlessTkDriver,
) -> None:
    """S6: face_CUDA.py launch, CUDA->CPU fallback, IP camera URL no-DSHOW, CPU/CUDA Excel parity."""
    cpu_info = _require_entrypoint("cpu")
    cuda_info = _require_entrypoint("cuda")
    assert cpu_info.backend_mode == "cpu"
    assert cuda_info.backend_mode == "cuda"
    core = _import_core()

    rtsp_url = "rtsp://127.0.0.1:8554/classroom"
    isolated_workspace.write_json(
        isolated_workspace.app_settings_path,
        {
            **isolated_workspace.read_json(isolated_workspace.app_settings_path),
            "camera": {
                **isolated_workspace.read_json(isolated_workspace.app_settings_path)["camera"],
                "default_camera_source": rtsp_url,
                "camera_backend": "dshow",
            },
        },
    )

    _launch_app(cuda_info, tk_driver, isolated_workspace, video_capture_factory=mock_camera_factory)
    tk_driver.assert_no_errors()

    cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    cuda_eng = core.recognition.FaceEngine(cfg.recognition, requested_backend="cuda")
    assert cuda_eng.active_backend in ("cpu", "cuda")
    if cuda_eng.active_backend == "cpu":
        assert cuda_eng.fallback_reason, "Expected fallback_reason when CUDA is unavailable"

    _, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b", "student_c"), backend="cuda"
    )
    frame_a = face_fixtures.make_transformed_frame(
        face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    )
    mock_camera_factory.calls.clear()
    mock_camera_factory.register(rtsp_url, lambda: MockVideoCapture([frame_a], opened=True))

    now_ref = dt.datetime.now()
    active_sched = _active_ontime_day_schedule(now_ref)
    post_end_dt = _post_end_timestamp(active_sched, ref_date=now_ref.date())
    sess_cuda = _make_attendance_session(
        core, db, day_schedule=active_sched, app_settings=cfg, ref_date=now_ref.date()
    )
    _run_camera_controller(core, cfg, cuda_eng, sess_cuda, db, mock_camera_factory)
    assert mock_camera_factory.calls
    src_called, api_called = mock_camera_factory.calls[0]
    assert src_called == rtsp_url and api_called != cv2.CAP_DSHOW

    sess_cuda.finalize_absences(post_end_dt)

    # CPU parity run with identical DB & frames
    cpu_eng = core.recognition.FaceEngine(cfg.recognition, requested_backend="cpu")
    mock_camera_factory.register(rtsp_url, lambda: MockVideoCapture([frame_a], opened=True))
    sess_cpu = _make_attendance_session(
        core, db, day_schedule=active_sched, app_settings=cfg, ref_date=now_ref.date()
    )
    _run_camera_controller(core, cfg, cpu_eng, sess_cpu, db, mock_camera_factory)
    sess_cpu.finalize_absences(post_end_dt)

    recs_cuda = sess_cuda.get_records()
    recs_cpu = sess_cpu.get_records()
    assert _record_status(recs_cuda["student_a"]) == "Kelgan"
    assert _record_status(recs_cuda["student_b"]) == "Kelmagan"
    assert _record_status(recs_cuda["student_c"]) == "Kelmagan"
    for ident in ("student_a", "student_b", "student_c"):
        assert _record_status(recs_cuda[ident]) == _record_status(recs_cpu[ident])

    art_cuda = core.reporting.export_attendance_report(
        recs_cuda, str(isolated_workspace.reports_dir), "s6_cuda", cfg.reporting_ui
    )
    art_cpu = core.reporting.export_attendance_report(
        recs_cpu, str(isolated_workspace.reports_dir), "s6_cpu", cfg.reporting_ui
    )
    xl_cuda, _ = _extract_report_paths(art_cuda, isolated_workspace.reports_dir)
    xl_cpu, _ = _extract_report_paths(art_cpu, isolated_workspace.reports_dir)
    wb_cuda = _verify_3sheet_excel_and_chart(xl_cuda)
    wb_cpu = _verify_3sheet_excel_and_chart(xl_cpu)
    assert wb_cuda.sheetnames == wb_cpu.sheetnames
    assert list(wb_cuda["ChartData"].iter_rows(values_only=True)) == list(
        wb_cpu["ChartData"].iter_rows(values_only=True)
    )


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_s7_legacy_dlib_database_migration_and_reenrollment(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mode: Literal["cpu", "cuda"],
) -> None:
    """S7: Legacy float64 dlib DB -> graceful app startup -> SFace re-enroll -> live match -> restart."""
    info = _require_entrypoint(mode)
    core = _import_core()

    isolated_workspace.write_legacy_dlib_db(("Legacy Student 1", "Legacy Student 2"))
    with pytest.raises(core.storage.LegacyDatabaseError):
        _db_load(core.storage.FaceDatabaseStore, isolated_workspace.database_path)
    legacy_db = _db_load(
        core.storage.FaceDatabaseStore,
        isolated_workspace.database_path,
        allow_legacy=True,
    )
    assert _db_is_legacy(core.storage.FaceDatabaseStore, legacy_db) is True

    # App #1 starts cleanly on legacy dlib DB without crashing
    with HeadlessTkDriver() as drv1:
        _launch_app(info, drv1, isolated_workspace)
        drv1.assert_no_errors()

    gc.collect()

    # Re-enroll student_a into SFace DB -> live match succeeds -> clean restart
    engine, new_db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a",), backend=mode, num_images=6
    )
    assert _db_is_legacy(core.storage.FaceDatabaseStore, new_db) is False
    assert new_db["student_a"]["model_type"] == "sface_2021dec"

    probe = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    assert probe is not None
    res = engine.match_embedding(engine.extract_embedding(probe), new_db)
    assert res.is_match is True and res.matched_key == "student_a"

    session = _make_attendance_session(
        core,
        new_db,
        day_schedule={"start": "09:00", "late": "09:15", "end": "10:00"},
        ref_date=dt.date(2026, 11, 30),
    )
    session.mark_detection(res.matched_key, res, dt.datetime(2026, 11, 30, 9, 5))
    assert _record_status(session.get_records()["student_a"]) == "Kelgan"

    with HeadlessTkDriver() as drv2:
        _launch_app(info, drv2, isolated_workspace)
        drv2.assert_no_errors()
        reloaded = _db_load(core.storage.FaceDatabaseStore, isolated_workspace.database_path)
        assert _db_is_legacy(core.storage.FaceDatabaseStore, reloaded) is False


@pytest.mark.parametrize("mode", ["cpu", "cuda"])
def test_s8_multi_face_classroom_frame_and_similarity_audit(
    isolated_workspace: IsolatedWorkspace,
    face_fixtures: FaceFixtureGenerator,
    mock_camera_factory: MockVideoCaptureFactory,
    tk_driver: HeadlessTkDriver,
    mode: Literal["cpu", "cuda"],
) -> None:
    """S8: Multi-face frame marks both students in one session + pairwise similarity audit + Agg chart."""
    info = _require_entrypoint(mode)
    core = _import_core()

    engine, db = _enroll_identities(
        core, isolated_workspace, face_fixtures, ("student_a", "student_b", "student_c"), backend=mode
    )
    a0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[5])
    b0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[5])
    assert a0 is not None and b0 is not None
    multi = face_fixtures.make_multi_face_frame(a0, b0, size=(640, 480))

    cfg = core.config.load_app_settings(str(isolated_workspace.app_settings_path))
    mock_camera_factory.register(0, lambda: MockVideoCapture([multi, multi, multi], opened=True))
    mock_camera_factory.register("0", lambda: MockVideoCapture([multi, multi, multi], opened=True))

    now_ref = dt.datetime.now()
    active_sched = _active_ontime_day_schedule(now_ref)
    session = _make_attendance_session(
        core,
        db,
        day_schedule=active_sched,
        mark_absent_on_finish=True,
        app_settings=cfg,
        ref_date=now_ref.date(),
    )
    _run_camera_controller(core, cfg, engine, session, db, mock_camera_factory)
    session.finalize_absences(_post_end_timestamp(active_sched, ref_date=now_ref.date()))
    recs = session.get_records()
    assert _record_status(recs["student_a"]) == "Kelgan"
    assert _record_status(recs["student_b"]) == "Kelgan"
    assert _record_status(recs["student_c"]) == "Kelmagan"

    # Cross-identity vs intra-identity similarity audit
    pairs = core.reporting.compute_pairwise_similarity(db, metric="cosine")
    assert len(pairs) == 3
    cross_scores: list[float] = []
    for p in pairs:
        raw = p.get("mean_raw_score") if isinstance(p, dict) else getattr(p, "mean_raw_score", None)
        prob = p.get("similarity_prob") if isinstance(p, dict) else getattr(p, "similarity_prob", None)
        assert raw is not None, f"Missing mean_raw_score on SimilarityPair: {p!r}"
        assert prob is not None, f"Missing similarity_prob on SimilarityPair: {p!r}"
        assert float(prob) <= 0.35
        cross_scores.append(float(raw))
    assert max(cross_scores) <= 0.35

    intra_scores: list[float] = []
    for ident in ("student_a", "student_b", "student_c"):
        e0, e1 = db[ident]["encodings"][0], db[ident]["encodings"][1]
        cos = float(np.dot(e0, e1) / (np.linalg.norm(e0) * np.linalg.norm(e1)))
        intra_scores.append(cos)
    assert min(intra_scores) >= 0.70
    assert min(intra_scores) > max(cross_scores)

    _launch_app(info, tk_driver, isolated_workspace)
    sim_btn = _click_any_button(tk_driver, ("o'xshashlik", "similarity", "taqqoslash"))
    assert sim_btn is not None, "Similarity analysis button/tab not found"
    tk_driver.pump(50)
    _close_top_dialog_if_any(tk_driver)
    tk_driver.assert_no_errors()


def test_s9_weekly_schedule_rollover_offday_and_timer_preset_5(
    isolated_workspace: IsolatedWorkspace,
    tk_driver: HeadlessTkDriver,
) -> None:
    """S9: Scrollable schedule UI + Sunday 00:00 off-day + OptionMenu '5' + rollover + WM_DELETE_WINDOW."""
    info = _require_entrypoint("cpu")
    core = _import_core()

    _launch_app(info, tk_driver, isolated_workspace)

    # Verify OptionMenu preserves "5" and selects cleanly
    option_menus = [
        w
        for w in tk_driver.walk_widgets(tk_driver.root)
        if isinstance(w, (tk.OptionMenu, ttk.OptionMenu))
    ]
    timer_om = None
    for om in option_menus:
        menu = om["menu"]
        end_idx = menu.index("end")
        if end_idx is None:
            continue
        labels = [str(menu.entrycget(i, "label")) for i in range(end_idx + 1)]
        if {"5", "10", "15", "30"}.issubset(set(labels)):
            timer_om = om
            break
    assert timer_om is not None, "Timer preset OptionMenu containing '5', '10', '15', '30' not found"
    tk_driver.select_option_menu(timer_om, "10")
    tk_driver.select_option_menu(timer_om, "5")
    assert _get_widget_value(timer_om) == "5" or str(timer_om.cget("text")) == "5"

    # Open scrollable schedule UI, edit Monday (non-default) + Sunday 00:00 off-day, save & assert s.json
    _open_screen(tk_driver, ("jadval", "dars jadvali", "schedule"))
    mon_entries = _find_schedule_day_entries(tk_driver, ("monday", "dushanba"), expected_start="09:00")
    assert len(mon_entries) >= 3, f"Expected >= 3 Monday schedule entries, got {len(mon_entries)}"
    _set_input_widget(tk_driver, mon_entries[0], "08:30")
    _set_input_widget(tk_driver, mon_entries[1], "08:45")
    _set_input_widget(tk_driver, mon_entries[2], "09:45")

    sun_entries = _find_schedule_day_entries(tk_driver, ("sunday", "yakshanba"), expected_start="00:00")
    assert len(sun_entries) >= 3, f"Expected >= 3 Sunday schedule entries, got {len(sun_entries)}"
    for se in sun_entries[:3]:
        _set_input_widget(tk_driver, se, "00:00")
    _save_current_screen(tk_driver)
    _close_top_dialog_if_any(tk_driver)

    sched_store = core.storage.ScheduleStore(str(isolated_workspace.schedule_path))
    saved = sched_store.load()
    assert sched_store.validate_schedule(saved) == []
    assert saved["Monday"] == {"start": "08:30", "late": "08:45", "end": "09:45"}
    assert saved["Sunday"] == {"start": "00:00", "late": "00:00", "end": "00:00"}

    evaluator = core.attendance.ScheduleEvaluator()
    sat_wait = dt.datetime(2026, 11, 28, 8, 50)
    sat_on = dt.datetime(2026, 11, 28, 9, 5)
    sat_late = dt.datetime(2026, 11, 28, 9, 20)
    sat_end = dt.datetime(2026, 11, 28, 10, 5)
    sun_mid = dt.datetime(2026, 11, 29, 12, 0)

    assert _decision_state(evaluator.evaluate(saved, sat_wait))[0] is False
    act_on, late_on, _ = _decision_state(evaluator.evaluate(saved, sat_on))
    assert act_on is True and late_on is False
    act_late, late_late, _ = _decision_state(evaluator.evaluate(saved, sat_late))
    assert act_late is True and late_late is True

    act_sat_end, _, day_sat_end = _decision_state(evaluator.evaluate(saved, sat_end))
    act_sun, _, day_sun = _decision_state(evaluator.evaluate(saved, sun_mid))
    assert act_sat_end is False and act_sun is False
    assert day_sat_end and ("monday" in day_sat_end.lower() or "dushanba" in day_sat_end.lower())
    assert day_sun and ("monday" in day_sun.lower() or "dushanba" in day_sun.lower())

    # Clean WM_DELETE_WINDOW shutdown
    if tk_driver.root is not None:
        proto = tk_driver.root.protocol("WM_DELETE_WINDOW")
        if proto:
            tk_driver.root.tk.call(proto)
            try:
                if tk_driver.root.winfo_exists():
                    tk_driver.pump(30)
            except tk.TclError:
                pass
    tk_driver.assert_no_errors()
