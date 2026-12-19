"""Modular core package for the student face-recognition attendance system."""

from __future__ import annotations

from attendance_app.config import (
    AppSettings,
    CameraSettings,
    PathsSettings,
    RecognitionSettings,
    ReportingUiSettings,
    ScheduleSettings,
    SmtpSettings,
    atomic_write_json,
    load_app_settings,
    load_smtp_settings,
    reset_app_settings,
    reset_smtp_settings,
    save_app_settings,
    save_smtp_settings,
    validate_app_settings,
    validate_smtp_settings,
)
from attendance_app.recognition import (
    DetectedFace,
    FaceEngine,
    MatchResult,
    SFACE_MODEL_FILENAME,
    YUNET_MODEL_FILENAME,
    ensure_models,
)
from attendance_app.storage import (
    ContactsStore,
    FaceDatabaseStore,
    LegacyDatabaseError,
    SFACE_MODEL_TYPE,
    ScheduleStore,
    WEEKDAYS,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "AppSettings",
    "CameraSettings",
    "ContactsStore",
    "DetectedFace",
    "FaceDatabaseStore",
    "FaceEngine",
    "LegacyDatabaseError",
    "MatchResult",
    "PathsSettings",
    "RecognitionSettings",
    "ReportingUiSettings",
    "SFACE_MODEL_FILENAME",
    "SFACE_MODEL_TYPE",
    "ScheduleSettings",
    "ScheduleStore",
    "SmtpSettings",
    "WEEKDAYS",
    "YUNET_MODEL_FILENAME",
    "atomic_write_json",
    "ensure_models",
    "load_app_settings",
    "load_smtp_settings",
    "reset_app_settings",
    "reset_smtp_settings",
    "save_app_settings",
    "save_smtp_settings",
    "validate_app_settings",
    "validate_smtp_settings",
]
