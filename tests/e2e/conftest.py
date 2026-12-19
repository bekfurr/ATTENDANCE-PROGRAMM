"""Pytest configuration and shared fixtures for E2E tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, Iterator, Literal

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Configure non-interactive Matplotlib backend before any pyplot/Tk imports
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pytest  # noqa: E402

from tests.e2e.helpers import (  # noqa: E402
    FaceFixtureGenerator,
    HeadlessTkDriver,
    IsolatedWorkspace,
    LocalSmtpServer,
    MockVideoCaptureFactory,
    _ensure_tcl_tk_env,
)

_ensure_tcl_tk_env()


def pytest_configure(config: pytest.Config) -> None:
    """Register custom E2E tier markers to prevent PytestUnknownMarkWarning."""
    config.addinivalue_line(
        "markers", "tier1: Tier 1 E2E feature verification tests (category-partition)."
    )
    config.addinivalue_line(
        "markers", "tier2: Tier 2 E2E boundary and adversarial tests."
    )
    config.addinivalue_line(
        "markers", "tier3: Tier 3 E2E pairwise cross-feature interaction tests."
    )
    config.addinivalue_line(
        "markers", "tier4: Tier 4 E2E full real-world lifecycle scenario tests."
    )


@pytest.fixture
def face_fixtures() -> FaceFixtureGenerator:
    """Return offline face and negative fixture generator/locator."""
    return FaceFixtureGenerator()


@pytest.fixture
def mock_camera_factory(monkeypatch: pytest.MonkeyPatch) -> MockVideoCaptureFactory:
    """Provide a ``MockVideoCaptureFactory`` patched into ``cv2.VideoCapture``."""
    factory = MockVideoCaptureFactory()
    factory.patch_cv2(monkeypatch, patch_gui=True)
    return factory


@pytest.fixture
def smtp_server_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[..., LocalSmtpServer]]:
    """Factory fixture creating and cleaning up ``LocalSmtpServer`` instances."""
    servers: list[LocalSmtpServer] = []
    cert_counter = 0

    def _create(
        security_mode: Literal["none", "starttls", "ssl"] = "none",
        auth_mechanisms: tuple[str, ...] = ("PLAIN", "LOGIN"),
        expected_credentials: tuple[str, str] | None = None,
        reject_auth: bool = False,
        response_delay_sec: float = 0.0,
        fail_on_data: bool = False,
        set_ssl_cert_env: bool = True,
    ) -> LocalSmtpServer:
        nonlocal cert_counter
        cert_counter += 1
        cert_dir = tmp_path / f"smtp_certs_{cert_counter}"
        srv = LocalSmtpServer(
            security_mode=security_mode,
            cert_dir=cert_dir,
            auth_mechanisms=auth_mechanisms,
            expected_credentials=expected_credentials,
            reject_auth=reject_auth,
            response_delay_sec=response_delay_sec,
            fail_on_data=fail_on_data,
        ).start()
        if set_ssl_cert_env and srv.cert_path is not None:
            monkeypatch.setenv("SSL_CERT_FILE", str(srv.cert_path))
        servers.append(srv)
        return srv

    try:
        yield _create
    finally:
        for srv in servers:
            srv.close()


@pytest.fixture
def local_smtp_server(
    smtp_server_factory: Callable[..., LocalSmtpServer],
) -> LocalSmtpServer:
    """Start a plain local SMTP server ready to capture emails."""
    return smtp_server_factory(security_mode="none")


@pytest.fixture
def isolated_workspace(tmp_path: Path) -> IsolatedWorkspace:
    """Create an isolated ``tmp_path`` workspace with clean config/data files."""
    return IsolatedWorkspace(tmp_path)


@pytest.fixture
def tk_driver() -> Iterator[HeadlessTkDriver]:
    """Start a headless Tkinter driver and verify zero unhandled Tk callback exceptions."""
    driver = HeadlessTkDriver().start()
    try:
        yield driver
        driver.assert_no_errors()
    finally:
        driver.close()
