"""UTF-8 atomic storage helpers for contacts, weekly schedules, and face databases."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import numpy as np

from attendance_app.config import EMAIL_PATTERN, atomic_write_json

SFACE_MODEL_TYPE = "sface_2021dec"
WEEKDAYS: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
TIME_PATTERN = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class LegacyDatabaseError(ValueError):
    """Raised when a legacy dlib or raw-descriptor face database is encountered."""


def _parse_minutes(hh_mm: str) -> int:
    hours, minutes = hh_mm.split(":")
    return int(hours) * 60 + int(minutes)


class ContactsStore:
    """CRUD persistence for contacts JSON (`{name: {"email": ...}}`)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def validate_email(email: str) -> str:
        if not isinstance(email, str):
            raise ValueError("Email must be a string.")
        clean_email = email.strip()
        if not EMAIL_PATTERN.match(clean_email):
            raise ValueError(f"Invalid email address: {email!r}")
        return clean_email

    def _validate_contacts_dict(self, data: Any) -> dict[str, dict[str, str]]:
        if not isinstance(data, dict):
            raise ValueError("Contacts JSON root must be an object.")
        cleaned: dict[str, dict[str, str]] = {}
        for name, info in data.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Contact name must be a non-empty string.")
            clean_name = name.strip()
            if clean_name in cleaned:
                raise ValueError(
                    f"Duplicate contact name after whitespace normalization: {clean_name!r}."
                )
            if not isinstance(info, dict):
                raise ValueError(f"Contact entry for {name!r} must be a dict.")
            clean_email = self.validate_email(info.get("email", ""))
            cleaned[clean_name] = {"email": clean_email}
        return cleaned

    def load(self) -> dict[str, dict[str, str]]:
        if not self.path.exists():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read contacts JSON from {self.path}: {exc}") from exc
        return self._validate_contacts_dict(raw)

    def save(self, data: dict[str, dict[str, str]]) -> None:
        validated = self._validate_contacts_dict(data)
        atomic_write_json(self.path, validated)

    def add_or_update(self, name: str, email: str) -> dict[str, dict[str, str]]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Contact name must be a non-empty string.")
        clean_name = name.strip()
        clean_email = self.validate_email(email)
        data = self.load()
        data[clean_name] = {"email": clean_email}
        self.save(data)
        return data

    def delete(self, name: str) -> dict[str, dict[str, str]]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Contact name must be a non-empty string.")
        clean_name = name.strip()
        data = self.load()
        target_key = name if name in data else clean_name
        if target_key not in data:
            raise KeyError(clean_name)
        del data[target_key]
        self.save(data)
        return data


class ScheduleStore:
    """Validation and UTF-8 atomic persistence for weekly schedules (`s.json`)."""

    WEEKDAYS = WEEKDAYS

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def is_off_day(entry: dict[str, Any]) -> bool:
        return (
            isinstance(entry, dict)
            and entry.get("start") == "00:00"
            and entry.get("late") == "00:00"
            and entry.get("end") == "00:00"
        )

    @classmethod
    def validate_schedule(
        cls,
        data: object,
        *,
        require_all_weekdays: bool = True,
    ) -> list[str]:
        if not isinstance(data, dict) or not data:
            return ["Schedule must be a non-empty dictionary."]

        errors: list[str] = []
        if require_all_weekdays:
            missing_days = [day for day in cls.WEEKDAYS if day not in data]
            if missing_days:
                errors.append(f"Missing weekday keys: {', '.join(missing_days)}.")
        for day, entry in data.items():
            if day not in cls.WEEKDAYS:
                errors.append(f"Unknown weekday key: {day!r}.")
                continue
            if not isinstance(entry, dict):
                errors.append(f"Schedule entry for {day} must be a dictionary.")
                continue

            missing = [k for k in ("start", "late", "end") if k not in entry]
            if missing:
                errors.append(f"{day} is missing required keys: {', '.join(missing)}.")
                continue

            bad_times = False
            for field_name in ("start", "late", "end"):
                val = entry[field_name]
                if not isinstance(val, str) or not TIME_PATTERN.match(val):
                    errors.append(
                        f"{day}.{field_name} must be 'HH:MM' in 24-hour format (got {val!r})."
                    )
                    bad_times = True
            if bad_times:
                continue

            if cls.is_off_day(entry):
                continue

            start_m = _parse_minutes(entry["start"])
            late_m = _parse_minutes(entry["late"])
            end_m = _parse_minutes(entry["end"])
            if not (start_m <= late_m < end_m):
                errors.append(
                    f"{day} must satisfy start <= late < end (got "
                    f"{entry['start']} / {entry['late']} / {entry['end']})."
                )

        return errors

    def load(self) -> dict[str, dict[str, str]]:
        if not self.path.exists():
            raise FileNotFoundError(str(self.path))
        try:
            with self.path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid schedule JSON in {self.path}: {exc}") from exc
        errors = self.validate_schedule(raw)
        if errors:
            raise ValueError("; ".join(errors))
        return raw

    def save(self, data: dict[str, dict[str, str]]) -> None:
        errors = self.validate_schedule(data)
        if errors:
            raise ValueError("; ".join(errors))
        atomic_write_json(self.path, data)


class FaceDatabaseStore:
    """NumPy `.npy` storage for SFace `(128,)` `float32` face databases."""

    SFACE_MODEL_TYPE = SFACE_MODEL_TYPE

    @staticmethod
    def is_legacy_dlib_db(data: object) -> bool:
        if not isinstance(data, dict) or len(data) == 0:
            return False
        for record in data.values():
            if not isinstance(record, dict):
                return True
            if "descriptors" in record or "encodings" not in record:
                return True
            if record.get("model_type") != SFACE_MODEL_TYPE:
                return True
            encodings = record.get("encodings")
            if not isinstance(encodings, (list, tuple)):
                return True
            for enc in encodings:
                arr = np.asarray(enc)
                if arr.shape != (128,) or not np.issubdtype(arr.dtype, np.floating):
                    return True
        return False

    @staticmethod
    def make_student_key(
        database: dict[str, Any],
        name: str,
        surname: str = "",
        group: str = "",
    ) -> str:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Student name must not be empty.")
        if clean_name not in database:
            return clean_name

        parts = [clean_name]
        if surname.strip():
            parts.append(surname.strip())
        if group.strip():
            parts.append(f"({group.strip()})")
        candidate = " ".join(parts)
        if candidate not in database:
            return candidate

        suffix = 2
        while f"{candidate}_{suffix}" in database:
            suffix += 1
        return f"{candidate}_{suffix}"

    @classmethod
    def _normalize_record(cls, key: str, record: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Database student key must be a non-empty string.")
        if not isinstance(record, dict):
            raise ValueError(f"Record for {key!r} must be a dictionary.")

        name_val = record.get("name", key)
        if not isinstance(name_val, str) or not name_val.strip():
            raise ValueError(f"Record {key!r} must have a non-empty string 'name'.")

        normalized: dict[str, Any] = {"name": name_val.strip()}
        for meta_field in ("surname", "father_name", "faculty", "direction", "group"):
            val = record.get(meta_field, "")
            if not isinstance(val, str):
                raise ValueError(
                    f"Record {key!r} field {meta_field!r} must be a string."
                )
            normalized[meta_field] = val.strip()

        encodings = record.get("encodings")
        if not isinstance(encodings, (list, tuple)) or len(encodings) == 0:
            raise ValueError(
                f"Record {key!r} must contain a non-empty list of 'encodings'."
            )

        norm_encodings: list[np.ndarray] = []
        for idx, enc in enumerate(encodings):
            arr = np.asarray(enc, dtype=np.float32)
            if arr.shape != (128,) or not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"Record {key!r} encoding[{idx}] must be a finite (128,) vector."
                )
            norm_encodings.append(arr.copy())

        normalized["encodings"] = norm_encodings
        normalized["model_type"] = cls.SFACE_MODEL_TYPE
        return normalized

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        allow_legacy: bool = False,
    ) -> dict[str, dict[str, Any]]:
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(str(target))

        raw = np.load(target, allow_pickle=True)
        if isinstance(raw, np.ndarray) and raw.ndim == 0:
            data = raw.item()
        else:
            data = raw

        if not isinstance(data, dict):
            raise ValueError(f"Face database in {target} must deserialize to a dict.")

        if cls.is_legacy_dlib_db(data):
            if not allow_legacy:
                raise LegacyDatabaseError(
                    "Eski dlib/CUDA yuz bazasi aniqlandi (model_type='sface_2021dec' emas). "
                    "O'quvchilarni qayta ro'yxatdan o'tkazing."
                )
            return data

        return {k: cls._normalize_record(k, v) for k, v in data.items()}

    @classmethod
    def save(cls, path: str | Path, data: dict[str, dict[str, Any]]) -> None:
        if not isinstance(data, dict):
            raise ValueError("Face database payload must be a dict.")

        normalized = {
            key: cls._normalize_record(key, record) for key, record in data.items()
        }

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                delete=False,
                suffix=".npy",
            ) as tmp_file:
                tmp_path = tmp_file.name
                np.save(tmp_file, normalized, allow_pickle=True)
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
