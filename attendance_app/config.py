"""Application configuration dataclasses, validation, and atomic JSON persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Literal

logger = logging.getLogger(__name__)

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_EMAIL_RE = EMAIL_PATTERN
_GEOMETRY_RE = re.compile(r"^(\d+)x(\d+)$")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_LEGACY_CAMERA_LABEL_RE = re.compile(r"^Kamera\s+\d+\s+\(Indeks:\s*(\d+)\)$", re.ASCII)

SecurityMode = Literal["starttls", "ssl", "none"]
BackendMode = Literal["cpu", "cuda"]
RecognitionMetric = Literal["cosine", "l2"]
CameraBackend = Literal["auto", "dshow", "msmf"]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def normalize_camera_source(source: int | str) -> int | str:
    """Normalize a local camera index, legacy camera label, or IP camera URL."""
    if isinstance(source, bool):
        raise ValueError("Camera source must be an int index or non-empty string, not bool.")
    if isinstance(source, int):
        if source < 0:
            raise ValueError(f"Camera index must be >= 0, got {source}.")
        return source
    if isinstance(source, str):
        text = source.strip()
        if not text:
            raise ValueError("Camera source string must not be empty.")
        if text.isascii() and text.isdigit():
            return int(text)
        if text.isdigit() or text.isnumeric():
            raise ValueError(f"Camera index must use ASCII digits 0-9, got {text!r}.")
        if (
            text.startswith("-")
            and len(text) > 1
            and (text[1:].isdigit() or text[1:].isnumeric())
        ):
            raise ValueError(f"Camera index must be >= 0, got {text!r}.")
        match = _LEGACY_CAMERA_LABEL_RE.match(text)
        if match:
            return int(match.group(1))
        return text
    raise ValueError(f"Unsupported camera source type: {type(source).__name__}.")


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Atomically write JSON data to *path* using UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            delete=False,
            suffix=".tmp",
        ) as tmp_file:
            tmp_path = tmp_file.name
            json.dump(payload, tmp_file, indent=4, ensure_ascii=False, allow_nan=False)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


@dataclass
class SmtpSettings:
    """SMTP configuration settings (defaults contain zero real credentials)."""

    email: str = ""
    smtp_server: str = ""
    smtp_port: int = 587
    password: str = ""
    security_mode: SecurityMode = "starttls"
    timeout_seconds: float = 15.0
    sender_name: str = ""
    subject_template: str = "Davomat Hisoboti {timestamp}"
    body_template: str = (
        "Davomat hisoboti va ehtimollik tahlili ilova sifatida yuborildi."
    )
    auto_send_after_attendance: bool = False


@dataclass
class RecognitionSettings:
    """Face detection and recognition engine settings."""

    backend_mode: BackendMode = "cpu"
    models_dir: str = "models"
    yunet_model_file: str = "face_detection_yunet_2023mar.onnx"
    sface_model_file: str = "face_recognition_sface_2021dec.onnx"
    detector_score_threshold: float = 0.6
    detector_nms_threshold: float = 0.3
    detector_top_k: int = 5000
    recognition_metric: RecognitionMetric = "cosine"
    cosine_threshold: float = 0.363
    l2_threshold: float = 1.128
    probability_threshold: float = 0.5
    min_enrollment_images: int = 4
    face_input_width: int = 320
    face_input_height: int = 320


@dataclass
class CameraSettings:
    """Camera capture and OpenCV overlay settings."""

    default_camera_source: str = "0"
    max_camera_probe_index: int = 3
    camera_backend: CameraBackend = "auto"
    frame_width: int = 640
    frame_height: int = 480
    process_every_n_frames: int = 1
    frame_poll_ms: int = 30
    show_video_window: bool = True
    attendance_window_title: str = "Davomat"
    surveillance_window_title: str = "Kuzatuv"
    show_overlay: bool = True
    overlay_font_scale: float = 0.8
    overlay_thickness: int = 2
    color_ontime_bgr: tuple[int, int, int] = (0, 255, 0)
    color_late_bgr: tuple[int, int, int] = (0, 165, 255)
    color_unknown_bgr: tuple[int, int, int] = (0, 0, 255)


@dataclass
class ScheduleSettings:
    """Schedule polling and countdown timer settings."""

    schedule_file: str = "s.json"
    timer_presets: list[int] = field(default_factory=lambda: [5, 10, 15, 30])
    schedule_poll_interval_sec: float = 1.0
    countdown_refresh_ms: int = 1000
    mark_absent_on_finish: bool = True


@dataclass
class PathsSettings:
    """File and export directory paths."""

    database_path: str = "face_database.npy"
    contacts_path: str = "contacts.json"
    reports_dir: str = "reports"
    charts_dir: str = "charts"
    excel_prefix: str = "attendance_"
    chart_prefix: str = "distribution_"
    cleanup_temp_charts: bool = True


@dataclass
class ReportingUiSettings:
    """Reporting analysis and Tkinter UI appearance settings."""

    window_geometry: str = "1000x700"
    theme_bg: str = "#f0f2f5"
    font_family: str = "Helvetica"
    enable_binomial_analysis: bool = True
    binomial_fallback_p: float = 0.2
    chart_figsize_w: float = 10.0
    chart_figsize_h: float = 6.0
    enable_similarity_analysis: bool = True


@dataclass
class AppSettings:
    """Top-level application settings grouped by functional domain."""

    recognition: RecognitionSettings = field(default_factory=RecognitionSettings)
    camera: CameraSettings = field(default_factory=CameraSettings)
    schedule: ScheduleSettings = field(default_factory=ScheduleSettings)
    paths: PathsSettings = field(default_factory=PathsSettings)
    reporting_ui: ReportingUiSettings = field(default_factory=ReportingUiSettings)


def validate_smtp_settings(cfg: SmtpSettings) -> list[str]:
    """Validate *cfg* and return a list of human-readable error strings."""
    if not isinstance(cfg, SmtpSettings):
        return ["SmtpSettings instance is required."]

    errors: list[str] = []

    if (
        not isinstance(cfg.email, str)
        or "\r" in cfg.email
        or "\n" in cfg.email
        or not _EMAIL_RE.match(cfg.email.strip())
    ):
        errors.append("email must be a valid email address.")

    if not isinstance(cfg.smtp_server, str):
        errors.append("smtp_server must be a string.")
    else:
        server = cfg.smtp_server.strip()
        if not server or any(ch.isspace() for ch in server):
            errors.append("smtp_server must be a non-empty hostname without whitespace.")

    if not _is_int(cfg.smtp_port) or not (1 <= cfg.smtp_port <= 65535):
        errors.append("smtp_port must be an integer between 1 and 65535.")

    if cfg.security_mode not in ("starttls", "ssl", "none"):
        errors.append("security_mode must be one of 'starttls', 'ssl', or 'none'.")

    if not isinstance(cfg.password, str):
        errors.append("password must be a string.")
    elif cfg.security_mode in ("starttls", "ssl") and not cfg.password:
        errors.append("password is required when security_mode is 'starttls' or 'ssl'.")

    if not _is_real_number(cfg.timeout_seconds) or not (
        0.0 < float(cfg.timeout_seconds) <= 300.0
    ):
        errors.append("timeout_seconds must be a finite number in (0, 300].")

    if not isinstance(cfg.sender_name, str):
        errors.append("sender_name must be a string.")
    elif "\r" in cfg.sender_name or "\n" in cfg.sender_name:
        errors.append("sender_name must not contain CR or LF characters.")

    if not _is_non_empty_str(cfg.subject_template):
        errors.append("subject_template must be a non-empty string.")

    if not isinstance(cfg.body_template, str):
        errors.append("body_template must be a string.")

    if not isinstance(cfg.auto_send_after_attendance, bool):
        errors.append("auto_send_after_attendance must be a boolean.")

    return errors


def _validate_bgr_color(value: Any, field_name: str, errors: list[str]) -> None:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        errors.append(f"{field_name} must be a 3-element BGR tuple.")
        return
    if not all(_is_int(c) and 0 <= c <= 255 for c in value):
        errors.append(f"{field_name} channels must be integers in 0..255.")


def validate_app_settings(cfg: AppSettings) -> list[str]:
    """Validate *cfg* across all sections and return a list of error strings."""
    if not isinstance(cfg, AppSettings):
        return ["AppSettings instance is required."]

    errors: list[str] = []

    rec = cfg.recognition
    if not isinstance(rec, RecognitionSettings):
        errors.append("recognition must be a RecognitionSettings instance.")
    else:
        if rec.backend_mode not in ("cpu", "cuda"):
            errors.append("recognition.backend_mode must be 'cpu' or 'cuda'.")
        for fname in ("models_dir", "yunet_model_file", "sface_model_file"):
            if not _is_non_empty_str(getattr(rec, fname)):
                errors.append(f"recognition.{fname} must be a non-empty string.")
        if not _is_real_number(rec.detector_score_threshold) or not (
            0.0 < float(rec.detector_score_threshold) <= 1.0
        ):
            errors.append("recognition.detector_score_threshold must be in (0, 1].")
        if not _is_real_number(rec.detector_nms_threshold) or not (
            0.0 < float(rec.detector_nms_threshold) <= 1.0
        ):
            errors.append("recognition.detector_nms_threshold must be in (0, 1].")
        if not _is_int(rec.detector_top_k) or rec.detector_top_k < 1:
            errors.append("recognition.detector_top_k must be an integer >= 1.")
        if rec.recognition_metric not in ("cosine", "l2"):
            errors.append("recognition.recognition_metric must be 'cosine' or 'l2'.")
        if not _is_real_number(rec.cosine_threshold) or not (
            0.0 < float(rec.cosine_threshold) <= 1.0
        ):
            errors.append("recognition.cosine_threshold must be in (0, 1].")
        if not _is_real_number(rec.l2_threshold) or not (
            0.0 < float(rec.l2_threshold) < 2.0
        ):
            errors.append(
                "recognition.l2_threshold must be in (0, 2) for unit-normalized SFace embeddings."
            )
        if not _is_real_number(rec.probability_threshold) or not (
            0.0 <= float(rec.probability_threshold) <= 1.0
        ):
            errors.append("recognition.probability_threshold must be in [0, 1].")
        if not _is_int(rec.min_enrollment_images) or rec.min_enrollment_images < 1:
            errors.append("recognition.min_enrollment_images must be an integer >= 1.")
        if not _is_int(rec.face_input_width) or rec.face_input_width < 32:
            errors.append("recognition.face_input_width must be an integer >= 32.")
        if not _is_int(rec.face_input_height) or rec.face_input_height < 32:
            errors.append("recognition.face_input_height must be an integer >= 32.")

    cam = cfg.camera
    if not isinstance(cam, CameraSettings):
        errors.append("camera must be a CameraSettings instance.")
    else:
        if not _is_non_empty_str(cam.default_camera_source):
            errors.append("camera.default_camera_source must be a non-empty string.")
        else:
            try:
                normalize_camera_source(cam.default_camera_source)
            except ValueError as exc:
                errors.append(f"camera.default_camera_source is invalid: {exc}")
        if not _is_int(cam.max_camera_probe_index) or cam.max_camera_probe_index < 1:
            errors.append("camera.max_camera_probe_index must be an integer >= 1.")
        if cam.camera_backend not in ("auto", "dshow", "msmf"):
            errors.append("camera.camera_backend must be 'auto', 'dshow', or 'msmf'.")
        if not _is_int(cam.frame_width) or cam.frame_width <= 0:
            errors.append("camera.frame_width must be an integer > 0.")
        if not _is_int(cam.frame_height) or cam.frame_height <= 0:
            errors.append("camera.frame_height must be an integer > 0.")
        if not _is_int(cam.process_every_n_frames) or cam.process_every_n_frames < 1:
            errors.append("camera.process_every_n_frames must be an integer >= 1.")
        if not _is_int(cam.frame_poll_ms) or cam.frame_poll_ms < 1:
            errors.append("camera.frame_poll_ms must be an integer >= 1.")
        if not isinstance(cam.show_video_window, bool):
            errors.append("camera.show_video_window must be a boolean.")
        if not _is_non_empty_str(cam.attendance_window_title):
            errors.append("camera.attendance_window_title must be a non-empty string.")
        if not _is_non_empty_str(cam.surveillance_window_title):
            errors.append("camera.surveillance_window_title must be a non-empty string.")
        if not isinstance(cam.show_overlay, bool):
            errors.append("camera.show_overlay must be a boolean.")
        if not _is_real_number(cam.overlay_font_scale) or float(cam.overlay_font_scale) <= 0.0:
            errors.append("camera.overlay_font_scale must be > 0.")
        if not _is_int(cam.overlay_thickness) or cam.overlay_thickness < 1:
            errors.append("camera.overlay_thickness must be an integer >= 1.")
        _validate_bgr_color(cam.color_ontime_bgr, "camera.color_ontime_bgr", errors)
        _validate_bgr_color(cam.color_late_bgr, "camera.color_late_bgr", errors)
        _validate_bgr_color(cam.color_unknown_bgr, "camera.color_unknown_bgr", errors)

    sched = cfg.schedule
    if not isinstance(sched, ScheduleSettings):
        errors.append("schedule must be a ScheduleSettings instance.")
    else:
        if not _is_non_empty_str(sched.schedule_file):
            errors.append("schedule.schedule_file must be a non-empty string.")
        if (
            not isinstance(sched.timer_presets, list)
            or not sched.timer_presets
            or not all(_is_int(v) and v >= 1 for v in sched.timer_presets)
        ):
            errors.append(
                "schedule.timer_presets must be a non-empty list of integers >= 1."
            )
        if (
            not _is_real_number(sched.schedule_poll_interval_sec)
            or float(sched.schedule_poll_interval_sec) <= 0.0
        ):
            errors.append("schedule.schedule_poll_interval_sec must be > 0.")
        if not _is_int(sched.countdown_refresh_ms) or sched.countdown_refresh_ms < 50:
            errors.append("schedule.countdown_refresh_ms must be an integer >= 50.")
        if not isinstance(sched.mark_absent_on_finish, bool):
            errors.append("schedule.mark_absent_on_finish must be a boolean.")

    paths = cfg.paths
    if not isinstance(paths, PathsSettings):
        errors.append("paths must be a PathsSettings instance.")
    else:
        for fname in (
            "database_path",
            "contacts_path",
            "reports_dir",
            "charts_dir",
            "excel_prefix",
            "chart_prefix",
        ):
            if not _is_non_empty_str(getattr(paths, fname)):
                errors.append(f"paths.{fname} must be a non-empty string.")
        if not isinstance(paths.cleanup_temp_charts, bool):
            errors.append("paths.cleanup_temp_charts must be a boolean.")

    ui = cfg.reporting_ui
    if not isinstance(ui, ReportingUiSettings):
        errors.append("reporting_ui must be a ReportingUiSettings instance.")
    else:
        if not isinstance(ui.window_geometry, str):
            errors.append("reporting_ui.window_geometry must be a string.")
        else:
            match = _GEOMETRY_RE.match(ui.window_geometry.strip())
            if not match or int(match.group(1)) < 400 or int(match.group(2)) < 300:
                errors.append(
                    "reporting_ui.window_geometry must match '<W>x<H>' with W>=400 and H>=300."
                )
        if not isinstance(ui.theme_bg, str) or not _HEX_COLOR_RE.match(ui.theme_bg.strip()):
            errors.append("reporting_ui.theme_bg must be a 6-digit hex color like '#f0f2f5'.")
        if not _is_non_empty_str(ui.font_family):
            errors.append("reporting_ui.font_family must be a non-empty string.")
        if not isinstance(ui.enable_binomial_analysis, bool):
            errors.append("reporting_ui.enable_binomial_analysis must be a boolean.")
        if not _is_real_number(ui.binomial_fallback_p) or not (
            0.0 < float(ui.binomial_fallback_p) < 1.0
        ):
            errors.append("reporting_ui.binomial_fallback_p must be in (0, 1).")
        if not _is_real_number(ui.chart_figsize_w) or float(ui.chart_figsize_w) <= 0.0:
            errors.append("reporting_ui.chart_figsize_w must be > 0.")
        if not _is_real_number(ui.chart_figsize_h) or float(ui.chart_figsize_h) <= 0.0:
            errors.append("reporting_ui.chart_figsize_h must be > 0.")
        if not isinstance(ui.enable_similarity_analysis, bool):
            errors.append("reporting_ui.enable_similarity_analysis must be a boolean.")

    return errors


def _read_json_dict(path: str | Path) -> dict[str, Any] | None:
    target = Path(path)
    if not target.exists():
        return None
    try:
        with target.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load JSON from %s (%s); using defaults.", target, exc)
        return None
    if not isinstance(data, dict):
        logger.warning("JSON root in %s is %s, expected dict; using defaults.", target, type(data).__name__)
        return None
    return data


def _coerce_field_value(default_val: Any, raw_val: Any) -> tuple[bool, Any]:
    if isinstance(default_val, bool):
        return (True, raw_val) if isinstance(raw_val, bool) else (False, default_val)
    if isinstance(default_val, int):
        return (True, int(raw_val)) if _is_int(raw_val) else (False, default_val)
    if isinstance(default_val, float):
        return (True, float(raw_val)) if _is_real_number(raw_val) else (False, default_val)
    if isinstance(default_val, str):
        return (True, raw_val) if isinstance(raw_val, str) else (False, default_val)
    if isinstance(default_val, list):
        if isinstance(raw_val, list) and all(_is_int(item) for item in raw_val):
            return True, [int(item) for item in raw_val]
        return False, list(default_val)
    if isinstance(default_val, tuple):
        if (
            isinstance(raw_val, (list, tuple))
            and len(raw_val) == 3
            and all(_is_int(item) for item in raw_val)
        ):
            return True, tuple(int(item) for item in raw_val)
        return False, default_val
    return True, raw_val


def _merge_dataclass(cls: type[Any], raw: Any) -> Any:
    instance = cls()
    if not isinstance(raw, dict):
        return instance
    for field_name in instance.__dataclass_fields__:
        if field_name in raw:
            default_val = getattr(instance, field_name)
            ok, coerced = _coerce_field_value(default_val, raw[field_name])
            if ok:
                setattr(instance, field_name, coerced)
            else:
                logger.warning(
                    "Invalid type for %s.%s (%r); using default.",
                    cls.__name__,
                    field_name,
                    raw[field_name],
                )
    return instance


def load_smtp_settings(path: str | Path) -> SmtpSettings:
    """Load SmtpSettings from *path*, falling back cleanly on missing/corrupt files."""
    raw = _read_json_dict(path)
    if raw is None:
        return SmtpSettings()
    return _merge_dataclass(SmtpSettings, raw)


def save_smtp_settings(
    path: str | Path,
    cfg: SmtpSettings,
    *,
    validate: bool = True,
) -> None:
    """Validate (unless *validate=False*) and atomically save *cfg* as UTF-8 JSON."""
    if validate:
        errors = validate_smtp_settings(cfg)
        if errors:
            raise ValueError("; ".join(errors))
    atomic_write_json(path, asdict(cfg))


def load_app_settings(path: str | Path) -> AppSettings:
    """Load AppSettings from *path*, merging partial sections and falling back per invalid field."""
    raw = _read_json_dict(path)
    if raw is None:
        return AppSettings()
    defaults = AppSettings()
    sections = {
        "recognition": _merge_dataclass(RecognitionSettings, raw.get("recognition")),
        "camera": _merge_dataclass(CameraSettings, raw.get("camera")),
        "schedule": _merge_dataclass(ScheduleSettings, raw.get("schedule")),
        "paths": _merge_dataclass(PathsSettings, raw.get("paths")),
        "reporting_ui": _merge_dataclass(ReportingUiSettings, raw.get("reporting_ui")),
    }
    for sec_name, sec_obj in sections.items():
        default_sec = getattr(defaults, sec_name)
        for field_name in sec_obj.__dataclass_fields__:
            candidate = getattr(sec_obj, field_name)
            default_val = getattr(default_sec, field_name)
            if candidate == default_val:
                continue
            probe = AppSettings()
            setattr(getattr(probe, sec_name), field_name, candidate)
            if validate_app_settings(probe):
                logger.warning(
                    "Invalid value for %s.%s (%r); falling back to default.",
                    sec_name,
                    field_name,
                    candidate,
                )
                setattr(sec_obj, field_name, default_val)

    merged = AppSettings(**sections)
    if validate_app_settings(merged):
        logger.warning("Merged AppSettings failed validation; using full defaults.")
        return AppSettings()
    return merged


def save_app_settings(
    path: str | Path,
    cfg: AppSettings,
    *,
    validate: bool = True,
) -> None:
    """Validate (unless *validate=False*) and atomically save *cfg* as UTF-8 JSON."""
    if validate:
        errors = validate_app_settings(cfg)
        if errors:
            raise ValueError("; ".join(errors))
    atomic_write_json(path, asdict(cfg))


def reset_smtp_settings(path: str | Path | None = None) -> SmtpSettings:
    """Return empty default SmtpSettings (zero credentials) and optionally persist."""
    cfg = SmtpSettings()
    if path is not None:
        atomic_write_json(path, asdict(cfg))
    return cfg


def reset_app_settings(path: str | Path | None = None) -> AppSettings:
    """Return default AppSettings and optionally persist to *path*."""
    cfg = AppSettings()
    if path is not None:
        save_app_settings(path, cfg)
    return cfg
