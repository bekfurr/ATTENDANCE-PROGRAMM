"""CUDA (with automatic CPU fallback) entrypoint for the Student Attendance System."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from typing import Any

from attendance_app.config import BackendMode
from attendance_app.ui import AttendanceApp, ensure_tcl_tk_env

BACKEND_MODE: BackendMode = "cuda"


def create_app(
    root: tk.Tk | tk.Toplevel | None = None,
    settings_path: str | Path | None = None,
    smtp_settings_path: str | Path | None = None,
    **overrides: Any,
) -> AttendanceApp:
    """Create and configure the AttendanceApp in CUDA mode (falling back cleanly to CPU)."""
    if root is None:
        ensure_tcl_tk_env()
        target_root = tk.Tk()
    else:
        target_root = root
    app_settings_alias = overrides.pop("app_settings_path", None)
    resolved_settings = settings_path if settings_path is not None else app_settings_alias
    mode: BackendMode = overrides.pop("backend_mode", BACKEND_MODE)
    return AttendanceApp(
        target_root,
        backend_mode=mode,
        settings_path=resolved_settings,
        smtp_settings_path=smtp_settings_path,
        **overrides,
    )


def main() -> int:
    """Launch the Tkinter attendance application in CUDA mode."""
    ensure_tcl_tk_env()
    root = tk.Tk()
    create_app(root=root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
