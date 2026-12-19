"""Reusable E2E test infrastructure helpers for the Student Attendance System.

All helpers are designed for opaque-box E2E testing under Python 3.14+ on Windows:
- Zero runtime dependency on sklearn, skimage, trustme, cryptography, or openssl.exe.
- All fixtures and mocks operate purely on standard library + project dependencies.
"""

from __future__ import annotations

import base64
import binascii
import datetime as dt
import email
import email.policy
import gc
import hashlib
import importlib
import json
import os
import secrets
import socket
import ssl
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Iterable, Literal, Sequence

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = E2E_DIR / "fixtures"
FACES_FIXTURES_DIR = FIXTURES_DIR / "faces"
NEGATIVE_FIXTURES_DIR = FIXTURES_DIR / "negative"

FACE_IDENTITIES: tuple[str, ...] = (
    "student_a",
    "student_b",
    "student_c",
    "unknown_person",
)


# ---------------------------------------------------------------------------
# 1. Face Fixtures & Frame Synthesis (zero sklearn/skimage dependency)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FaceFixtureSet:
    """Discovered static face and negative fixture paths under ``tests/e2e/fixtures/``."""

    faces_dir: Path = FACES_FIXTURES_DIR
    negative_dir: Path = NEGATIVE_FIXTURES_DIR
    identities: tuple[str, ...] = FACE_IDENTITIES

    def get_identity_paths(self, identity: str) -> list[Path]:
        if identity not in self.identities:
            raise KeyError(
                f"Unknown fixture identity {identity!r}. Expected one of {self.identities}"
            )
        identity_dir = self.faces_dir / identity
        if not identity_dir.is_dir():
            raise FileNotFoundError(f"Fixture directory missing: {identity_dir}")
        paths = sorted(
            p
            for p in identity_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        if not paths:
            raise FileNotFoundError(f"No image fixtures found in {identity_dir}")
        return paths

    def get_negative_path(self, filename: str) -> Path:
        path = self.negative_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Negative fixture missing: {path}")
        return path

    def list_negative_paths(self) -> list[Path]:
        if not self.negative_dir.is_dir():
            raise FileNotFoundError(f"Negative fixtures dir missing: {self.negative_dir}")
        return sorted(p for p in self.negative_dir.iterdir() if p.is_file())


class FaceFixtureGenerator:
    """Provides offline face fixture discovery and runtime OpenCV frame synthesis."""

    def __init__(self, fixture_set: FaceFixtureSet | None = None) -> None:
        self.fixture_set = fixture_set or FaceFixtureSet()

    @property
    def identities(self) -> tuple[str, ...]:
        return self.fixture_set.identities

    def get_identity_paths(self, identity: str) -> list[Path]:
        return self.fixture_set.get_identity_paths(identity)

    def get_negative_path(self, filename: str) -> Path:
        return self.fixture_set.get_negative_path(filename)

    def list_negative_paths(self) -> list[Path]:
        return self.fixture_set.list_negative_paths()

    @staticmethod
    def load_bgr(path: str | Path) -> np.ndarray | None:
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    def load_identity_bgrs(self, identity: str) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for path in self.get_identity_paths(identity):
            img = self.load_bgr(path)
            if img is None:
                raise ValueError(f"Failed to decode face fixture image: {path}")
            frames.append(img)
        return frames

    @staticmethod
    def make_transformed_frame(
        base_bgr: np.ndarray,
        size: tuple[int, int] = (640, 480),
        scale: float = 1.0,
        angle: float = 0.0,
        brightness: float = 1.0,
        aspect: float = 1.0,
        offset: tuple[int, int] = (0, 0),
        bg_color: tuple[int, int, int] = (140, 140, 140),
    ) -> np.ndarray:
        """Place ``base_bgr`` into a ``size`` (W, H) BGR frame with geometric/lighting transforms."""
        if base_bgr is None or base_bgr.size == 0:
            raise ValueError("base_bgr must be a non-empty image")
        out_w, out_h = int(size[0]), int(size[1])
        if out_w <= 0 or out_h <= 0:
            raise ValueError(f"Invalid target size: {size}")
        if scale <= 0 or aspect <= 0:
            raise ValueError(f"scale ({scale}) and aspect ({aspect}) must be > 0")

        src_h, src_w = base_bgr.shape[:2]
        patch_w = max(8, int(round(src_w * scale * aspect)))
        patch_h = max(8, int(round(src_h * scale)))
        resized = cv2.resize(base_bgr, (patch_w, patch_h), interpolation=cv2.INTER_CUBIC)

        if brightness != 1.0:
            resized = np.clip(resized.astype(np.float32) * float(brightness), 0, 255).astype(
                np.uint8
            )

        canvas = np.empty((out_h, out_w, 3), dtype=np.uint8)
        canvas[:, :] = bg_color

        cx = out_w // 2 + int(offset[0])
        cy = out_h // 2 + int(offset[1])
        dst_x0 = cx - patch_w // 2
        dst_y0 = cy - patch_h // 2
        dst_x1 = dst_x0 + patch_w
        dst_y1 = dst_y0 + patch_h

        clip_x0 = max(0, dst_x0)
        clip_y0 = max(0, dst_y0)
        clip_x1 = min(out_w, dst_x1)
        clip_y1 = min(out_h, dst_y1)

        if clip_x1 > clip_x0 and clip_y1 > clip_y0:
            src_x0 = clip_x0 - dst_x0
            src_y0 = clip_y0 - dst_y0
            src_x1 = src_x0 + (clip_x1 - clip_x0)
            src_y1 = src_y0 + (clip_y1 - clip_y0)
            canvas[clip_y0:clip_y1, clip_x0:clip_x1] = resized[
                src_y0:src_y1, src_x0:src_x1
            ]

        if angle != 0.0:
            rot_m = cv2.getRotationMatrix2D((out_w / 2.0, out_h / 2.0), float(angle), 1.0)
            canvas = cv2.warpAffine(
                canvas,
                rot_m,
                (out_w, out_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=bg_color,
            )
        return canvas

    @staticmethod
    def make_multi_face_frame(
        bgr_a: np.ndarray,
        bgr_b: np.ndarray,
        size: tuple[int, int] = (640, 480),
        bg_color: tuple[int, int, int] = (140, 140, 140),
    ) -> np.ndarray:
        """Compose two faces side-by-side inside one BGR frame."""
        if bgr_a is None or bgr_a.size == 0 or bgr_b is None or bgr_b.size == 0:
            raise ValueError("bgr_a and bgr_b must be non-empty images")
        out_w, out_h = int(size[0]), int(size[1])
        if out_w < 16 or out_h < 8:
            raise ValueError(
                f"Invalid target size for multi-face frame: {size} (minimum width=16, height=8)"
            )
        canvas = np.empty((out_h, out_w, 3), dtype=np.uint8)
        canvas[:, :] = bg_color

        slot_w = out_w // 2
        target_side = min(slot_w - 20, out_h - 20, 220)
        target_side = max(1, min(max(32, target_side), slot_w, out_h))

        for idx, src in enumerate((bgr_a, bgr_b)):
            patch = cv2.resize(
                src, (target_side, target_side), interpolation=cv2.INTER_CUBIC
            )
            cx = idx * slot_w + slot_w // 2
            cy = out_h // 2
            x0 = cx - target_side // 2
            y0 = cy - target_side // 2
            canvas[y0 : y0 + target_side, x0 : x0 + target_side] = patch

        return canvas

    @staticmethod
    def make_non_face_frame(
        kind: Literal["blank", "noise", "checkerboard"] = "blank",
        size: tuple[int, int] = (640, 480),
        seed: int = 42,
    ) -> np.ndarray:
        """Create a deterministic BGR frame guaranteed to contain no faces."""
        w, h = int(size[0]), int(size[1])
        if kind == "blank":
            return np.full((h, w, 3), 128, dtype=np.uint8)
        if kind == "noise":
            rng = np.random.default_rng(seed)
            return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        if kind == "checkerboard":
            tile = 32
            yy, xx = np.indices((h, w))
            board = (((yy // tile) + (xx // tile)) % 2) * 255
            gray = board.astype(np.uint8)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        raise ValueError(f"Unsupported non-face frame kind: {kind!r}")


# ---------------------------------------------------------------------------
# 2. MockVideoCapture & MockVideoCaptureFactory
# ---------------------------------------------------------------------------


class MockVideoCapture:
    """``cv2.VideoCapture``-compatible deterministic frame sequence provider."""

    def __init__(
        self,
        frames: Sequence[np.ndarray] | Iterable[np.ndarray] = (),
        opened: bool = True,
        loop: bool = False,
        props: dict[int, float] | None = None,
    ) -> None:
        self._frames: list[np.ndarray] = [np.asarray(f) for f in frames]
        self._opened: bool = bool(opened)
        self.loop: bool = bool(loop)
        self.released: bool = False
        self._pos: int = 0

        default_w = float(self._frames[0].shape[1]) if self._frames else 640.0
        default_h = float(self._frames[0].shape[0]) if self._frames else 480.0
        self._props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: default_w,
            cv2.CAP_PROP_FRAME_HEIGHT: default_h,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_POS_FRAMES: 0.0,
            cv2.CAP_PROP_FRAME_COUNT: float(len(self._frames)),
        }
        if props:
            self._props.update({int(k): float(v) for k, v in props.items()})

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened() or not self._frames:
            return False, None
        if self._pos >= len(self._frames):
            if not self.loop:
                return False, None
            self._pos = self._pos % len(self._frames)
        frame = self._frames[self._pos].copy()
        self._pos += 1
        self._props[cv2.CAP_PROP_POS_FRAMES] = float(self._pos)
        return True, frame

    def release(self) -> None:
        self.released = True
        self._opened = False

    def get(self, prop_id: int) -> float:
        pid = int(prop_id)
        if pid == cv2.CAP_PROP_POS_FRAMES:
            return float(self._pos)
        if pid == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._frames))
        return float(self._props.get(pid, 0.0))

    def set(self, prop_id: int, value: float) -> bool:
        if not self.isOpened():
            return False
        pid = int(prop_id)
        fval = float(value)
        if pid == cv2.CAP_PROP_POS_FRAMES:
            idx = int(fval)
            if idx < 0:
                idx = 0
            self._pos = idx
        self._props[pid] = fval
        return True


class MockVideoCaptureFactory:
    """Callable drop-in replacement for ``cv2.VideoCapture`` that records calls."""

    def __init__(
        self,
        sources: dict[Any, MockVideoCapture | Callable[[], MockVideoCapture]] | None = None,
        default_factory: Callable[[Any, Any], MockVideoCapture] | None = None,
    ) -> None:
        self._sources: dict[Any, MockVideoCapture | Callable[[], MockVideoCapture]] = (
            dict(sources) if sources else {}
        )
        self._default_factory = default_factory
        self.calls: list[tuple[Any, Any]] = []
        self.created_captures: list[MockVideoCapture] = []

    def register(
        self,
        source: Any,
        capture_or_factory: MockVideoCapture | Callable[[], MockVideoCapture],
    ) -> None:
        self._sources[source] = capture_or_factory

    def __call__(
        self, source: Any, apiPreference: Any = None, *args: Any, **kwargs: Any
    ) -> MockVideoCapture:
        self.calls.append((source, apiPreference))
        if source in self._sources:
            entry = self._sources[source]
            cap = entry() if callable(entry) else entry
        elif self._default_factory is not None:
            cap = self._default_factory(source, apiPreference)
        else:
            cap = MockVideoCapture(opened=False)
        self.created_captures.append(cap)
        return cap

    def patch_cv2(self, monkeypatch: Any, patch_gui: bool = True) -> None:
        """Monkeypatch ``cv2.VideoCapture`` (and optionally ``imshow``/``waitKey``/``destroyAllWindows``)."""
        monkeypatch.setattr(cv2, "VideoCapture", self)
        if patch_gui:
            monkeypatch.setattr(cv2, "imshow", lambda winname, mat: None)
            monkeypatch.setattr(cv2, "waitKey", lambda delay=1: -1)
            monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib ECDSA P-256 Self-Signed X.509 v3 Certificate Generator
# ---------------------------------------------------------------------------

_P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_P256_A = _P256_P - 3
_P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_P256_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_P256_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5


def _ec_point_add(
    p1: tuple[int, int] | None, p2: tuple[int, int] | None
) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _P256_P == 0:
            return None
        lam = ((3 * x1 * x1 + _P256_A) * pow((2 * y1) % _P256_P, -1, _P256_P)) % _P256_P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % _P256_P, -1, _P256_P)) % _P256_P
    x3 = (lam * lam - x1 - x2) % _P256_P
    y3 = (lam * (x1 - x3) - y1) % _P256_P
    return x3, y3


def _ec_scalar_mul(k: int, point: tuple[int, int]) -> tuple[int, int]:
    result: tuple[int, int] | None = None
    addend: tuple[int, int] | None = point
    while k:
        if k & 1:
            result = _ec_point_add(result, addend)
        addend = _ec_point_add(addend, addend)
        k >>= 1
    assert result is not None
    return result


def _der_len(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(raw)]) + raw


def _der_tlv(tag: int, value: bytes) -> bytes:
    return bytes([tag]) + _der_len(len(value)) + value


def _der_int(value: int) -> bytes:
    if value == 0:
        return _der_tlv(0x02, b"\x00")
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return _der_tlv(0x02, raw)


def _der_oid(oid: str) -> bytes:
    parts = [int(x) for x in oid.split(".")]
    out = bytearray([40 * parts[0] + parts[1]])
    for p in parts[2:]:
        if p == 0:
            out.append(0)
        else:
            chunks = []
            while p:
                chunks.append(p & 0x7F)
                p >>= 7
            chunks.reverse()
            for i, c in enumerate(chunks):
                out.append(c | (0x80 if i < len(chunks) - 1 else 0))
    return _der_tlv(0x06, bytes(out))


def _der_seq(*items: bytes) -> bytes:
    return _der_tlv(0x30, b"".join(items))


def _der_set(*items: bytes) -> bytes:
    return _der_tlv(0x31, b"".join(items))


def _der_octet(data: bytes) -> bytes:
    return _der_tlv(0x04, data)


def _der_bit_string(data: bytes, unused_bits: int = 0) -> bytes:
    return _der_tlv(0x03, bytes([unused_bits]) + data)


def _der_ctx(tag_num: int, data: bytes, constructed: bool = True) -> bytes:
    tag = (0xA0 if constructed else 0x80) | tag_num
    return _der_tlv(tag, data)


def _der_utctime(timestamp: dt.datetime) -> bytes:
    utc = timestamp.astimezone(dt.timezone.utc)
    return _der_tlv(0x17, utc.strftime("%y%m%d%H%M%SZ").encode("ascii"))


def _pem_wrap(label: str, der_bytes: bytes) -> str:
    b64 = base64.encodebytes(der_bytes).decode("ascii")
    return f"-----BEGIN {label}-----\n{b64}-----END {label}-----\n"


def generate_self_signed_localhost_cert(
    cert_path: Path, key_path: Path
) -> tuple[Path, Path]:
    """Generate an ECDSA P-256 self-signed X.509 v3 cert for localhost/127.0.0.1 using pure stdlib."""
    priv_d = secrets.randbelow(_P256_N - 1) + 1
    qx, qy = _ec_scalar_mul(priv_d, (_P256_GX, _P256_GY))
    pub_bytes = b"\x04" + qx.to_bytes(32, "big") + qy.to_bytes(32, "big")

    oid_prime256v1 = _der_oid("1.2.840.10045.3.1.7")
    oid_ec_pubkey = _der_oid("1.2.840.10045.2.1")
    oid_ecdsa_sha256 = _der_oid("1.2.840.10045.4.3.2")

    ec_priv_der = _der_seq(
        _der_int(1),
        _der_octet(priv_d.to_bytes(32, "big")),
        _der_ctx(0, oid_prime256v1, constructed=True),
        _der_ctx(1, _der_bit_string(pub_bytes), constructed=True),
    )

    now = dt.datetime.now(dt.timezone.utc)
    name_cn = _der_seq(
        _der_set(_der_seq(_der_oid("2.5.4.3"), _der_tlv(0x0C, b"localhost")))
    )
    serial = secrets.randbits(63) or 1

    # Extensions: BasicConstraints(CA:TRUE), KeyUsage, SAN(DNS:localhost, IP:127.0.0.1)
    ext_basic = _der_seq(
        _der_oid("2.5.29.19"),
        _der_tlv(0x01, b"\xff"),
        _der_octet(_der_seq(_der_tlv(0x01, b"\xff"))),
    )
    ext_key_usage = _der_seq(
        _der_oid("2.5.29.15"),
        _der_tlv(0x01, b"\xff"),
        _der_octet(_der_bit_string(b"\xa4", unused_bits=2)),
    )
    ext_san = _der_seq(
        _der_oid("2.5.29.17"),
        _der_octet(
            _der_seq(
                _der_ctx(2, b"localhost", constructed=False),
                _der_ctx(7, b"\x7f\x00\x00\x01", constructed=False),
            )
        ),
    )
    extensions = _der_ctx(3, _der_seq(ext_basic, ext_key_usage, ext_san), constructed=True)

    sig_alg = _der_seq(oid_ecdsa_sha256)
    spki = _der_seq(_der_seq(oid_ec_pubkey, oid_prime256v1), _der_bit_string(pub_bytes))
    validity = _der_seq(
        _der_utctime(now - dt.timedelta(days=1)),
        _der_utctime(now + dt.timedelta(days=365)),
    )
    tbs_cert = _der_seq(
        _der_ctx(0, _der_int(2), constructed=True),
        _der_int(serial),
        sig_alg,
        name_cn,
        validity,
        name_cn,
        spki,
        extensions,
    )

    digest = int.from_bytes(hashlib.sha256(tbs_cert).digest(), "big")
    while True:
        k = secrets.randbelow(_P256_N - 1) + 1
        rx, _ = _ec_scalar_mul(k, (_P256_GX, _P256_GY))
        r = rx % _P256_N
        if r == 0:
            continue
        s = (pow(k, -1, _P256_N) * (digest + r * priv_d)) % _P256_N
        if s == 0:
            continue
        if s > _P256_N // 2:
            s = _P256_N - s
        break

    sig_der = _der_seq(_der_int(r), _der_int(s))
    cert_der = _der_seq(tbs_cert, sig_alg, _der_bit_string(sig_der))

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.write_text(_pem_wrap("CERTIFICATE", cert_der), encoding="ascii")
    key_path.write_text(_pem_wrap("EC PRIVATE KEY", ec_priv_der), encoding="ascii")
    return cert_path, key_path


# ---------------------------------------------------------------------------
# 4. LocalSmtpServer (Pure-Stdlib Plain / STARTTLS / SSL + AUTH PLAIN/LOGIN)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapturedAttachment:
    filename: str
    content_type: str
    data: bytes


@dataclass
class CapturedEmail:
    mail_from: str
    rcpt_to: list[str]
    raw_bytes: bytes
    subject: str
    sender: str
    recipients: list[str]
    text_body: str
    html_body: str
    attachments: list[CapturedAttachment]
    tls_used: bool
    auth_mechanism: str | None
    auth_username: str | None
    auth_password: str | None


class _LineSocketReader:
    """Minimal CRLF line reader over raw or SSL-wrapped sockets without stale buffering."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._buf = bytearray()

    def readline(self, max_bytes: int = 1024 * 1024) -> bytes | None:
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line
            if len(self._buf) >= max_bytes:
                line = bytes(self._buf)
                self._buf.clear()
                return line
            chunk = self.sock.recv(4096)
            if not chunk:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line
                return None
            self._buf.extend(chunk)


class LocalSmtpServer:
    """Pure-stdlib local ESMTP server for testing Plain, STARTTLS, SSL, AUTH, attachments, and timeouts."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        security_mode: Literal["none", "starttls", "ssl"] = "none",
        cert_dir: Path | None = None,
        auth_mechanisms: tuple[str, ...] = ("PLAIN", "LOGIN"),
        expected_credentials: tuple[str, str] | None = None,
        reject_auth: bool = False,
        response_delay_sec: float = 0.0,
        fail_on_data: bool = False,
    ) -> None:
        if security_mode not in ("none", "starttls", "ssl"):
            raise ValueError(f"Invalid security_mode: {security_mode!r}")
        self.host = host
        self._requested_port = int(port)
        self.port: int = 0
        self.security_mode = security_mode
        self.cert_dir = cert_dir
        self.auth_mechanisms = tuple(m.upper() for m in auth_mechanisms)
        self.expected_credentials = expected_credentials
        self.reject_auth = reject_auth
        self.response_delay_sec = float(response_delay_sec)
        self.fail_on_data = fail_on_data

        self.cert_path: Path | None = None
        self.key_path: Path | None = None
        self.messages: list[CapturedEmail] = []

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._listen_sock: socket.socket | None = None
        self._client_socks: set[socket.socket] = set()
        self._accept_thread: threading.Thread | None = None
        self._ssl_ctx: ssl.SSLContext | None = None

    def start(self) -> LocalSmtpServer:
        if self._listen_sock is not None:
            return self

        if self.security_mode in ("starttls", "ssl"):
            if self.cert_dir is None:
                raise ValueError(
                    "cert_dir must be provided when security_mode is 'starttls' or 'ssl'"
                )
            cert_p = Path(self.cert_dir) / "smtp_cert.pem"
            key_p = Path(self.cert_dir) / "smtp_key.pem"
            generate_self_signed_localhost_cert(cert_p, key_p)
            self.cert_path = cert_p
            self.key_path = key_p
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(cert_p), keyfile=str(key_p))
            self._ssl_ctx = ctx

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self._requested_port))
        srv.listen(16)
        srv.settimeout(0.2)
        self._listen_sock = srv
        self.port = int(srv.getsockname()[1])

        self._stop_event.clear()
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name=f"LocalSmtpServer-{self.port}", daemon=True
        )
        self._accept_thread.start()
        return self

    def __enter__(self) -> LocalSmtpServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._stop_event.set()
        if self._listen_sock is not None:
            try:
                self._listen_sock.close()
            except OSError:
                pass
            self._listen_sock = None
        with self._lock:
            socks = list(self._client_socks)
        for sock in socks:
            try:
                sock.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None

    def _accept_loop(self) -> None:
        assert self._listen_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._listen_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(5.0)
            with self._lock:
                self._client_socks.add(conn)
            t = threading.Thread(
                target=self._handle_client, args=(conn,), daemon=True
            )
            t.start()

    def _maybe_delay(self) -> bool:
        if self.response_delay_sec > 0:
            if self._stop_event.wait(self.response_delay_sec):
                return False
        return not self._stop_event.is_set()

    @staticmethod
    def _send_line(sock: socket.socket, text: str) -> None:
        sock.sendall((text + "\r\n").encode("utf-8"))

    def _check_auth(self, username: str, password: str) -> bool:
        if self.reject_auth:
            return False
        if self.expected_credentials is not None:
            return (username, password) == self.expected_credentials
        return True

    def _handle_client(self, raw_sock: socket.socket) -> None:
        sock: socket.socket = raw_sock
        tls_active = False
        try:
            if self.security_mode == "ssl":
                assert self._ssl_ctx is not None
                sock = self._ssl_ctx.wrap_socket(raw_sock, server_side=True)
                with self._lock:
                    self._client_socks.add(sock)
                tls_active = True

            reader = _LineSocketReader(sock)
            if not self._maybe_delay():
                return
            self._send_line(sock, "220 localhost ESMTP LocalSmtpServer")

            mail_from = ""
            rcpt_to: list[str] = []
            auth_mechanism: str | None = None
            auth_username: str | None = None
            auth_password: str | None = None

            while not self._stop_event.is_set():
                try:
                    raw_line = reader.readline()
                except (socket.timeout, ssl.SSLError, OSError):
                    break
                if raw_line is None:
                    break

                line = raw_line.rstrip(b"\r\n").decode("utf-8", errors="replace")
                if not line:
                    continue
                upper = line.upper()

                if not self._maybe_delay():
                    break

                if upper.startswith("EHLO"):
                    caps = ["250-localhost", "250-SIZE 35882577", "250-8BITMIME"]
                    if self.auth_mechanisms:
                        caps.append("250-AUTH " + " ".join(self.auth_mechanisms))
                    if self.security_mode == "starttls" and not tls_active:
                        caps.append("250-STARTTLS")
                    caps[-1] = "250 " + caps[-1][4:]
                    for cap in caps:
                        self._send_line(sock, cap)
                elif upper.startswith("HELO"):
                    self._send_line(sock, "250 localhost")
                elif upper == "STARTTLS":
                    if self.security_mode != "starttls" or tls_active:
                        self._send_line(sock, "503 Bad sequence of commands")
                        continue
                    assert self._ssl_ctx is not None
                    self._send_line(sock, "220 Ready to start TLS")
                    sock = self._ssl_ctx.wrap_socket(sock, server_side=True)
                    with self._lock:
                        self._client_socks.add(sock)
                    reader = _LineSocketReader(sock)
                    tls_active = True
                    # Reset ESMTP session state per RFC 3207
                    mail_from = ""
                    rcpt_to = []
                    auth_mechanism = None
                    auth_username = None
                    auth_password = None
                elif upper.startswith("AUTH "):
                    parts = line.split(None, 2)
                    mech = parts[1].upper() if len(parts) >= 2 else ""
                    if mech not in self.auth_mechanisms:
                        self._send_line(sock, "504 Unrecognized authentication type")
                        continue
                    if mech == "PLAIN":
                        if len(parts) == 3:
                            b64_payload = parts[2].strip()
                        else:
                            self._send_line(sock, "334 ")
                            next_line = reader.readline()
                            if next_line is None:
                                break
                            b64_payload = next_line.rstrip(b"\r\n").decode("ascii", errors="replace")
                        try:
                            decoded = base64.b64decode(
                                b64_payload.encode("ascii"), validate=True
                            )
                        except (binascii.Error, ValueError):
                            self._send_line(sock, "501 5.5.2 Invalid base64")
                            continue
                        fields = decoded.split(b"\x00")
                        if len(fields) >= 3:
                            user = fields[1].decode("utf-8", errors="replace")
                            pwd = fields[2].decode("utf-8", errors="replace")
                        elif len(fields) == 2:
                            user = fields[0].decode("utf-8", errors="replace")
                            pwd = fields[1].decode("utf-8", errors="replace")
                        else:
                            self._send_line(sock, "535 5.7.8 Invalid AUTH PLAIN payload")
                            continue
                        if self._check_auth(user, pwd):
                            auth_mechanism = "PLAIN"
                            auth_username = user
                            auth_password = pwd
                            self._send_line(sock, "235 2.7.0 Authentication successful")
                        else:
                            self._send_line(sock, "535 5.7.8 Authentication credentials invalid")
                    elif mech == "LOGIN":
                        if len(parts) == 3:
                            user_b64 = parts[2].strip()
                        else:
                            self._send_line(sock, "334 VXNlcm5hbWU6")
                            u_line = reader.readline()
                            if u_line is None:
                                break
                            user_b64 = u_line.rstrip(b"\r\n").decode("ascii", errors="replace")
                        try:
                            user = base64.b64decode(
                                user_b64.encode("ascii"), validate=True
                            ).decode("utf-8", errors="replace")
                        except (binascii.Error, ValueError):
                            self._send_line(sock, "501 5.5.2 Invalid base64")
                            continue
                        self._send_line(sock, "334 UGFzc3dvcmQ6")
                        p_line = reader.readline()
                        if p_line is None:
                            break
                        pwd_b64 = p_line.rstrip(b"\r\n").decode("ascii", errors="replace")
                        try:
                            pwd = base64.b64decode(
                                pwd_b64.encode("ascii"), validate=True
                            ).decode("utf-8", errors="replace")
                        except (binascii.Error, ValueError):
                            self._send_line(sock, "501 5.5.2 Invalid base64")
                            continue
                        if self._check_auth(user, pwd):
                            auth_mechanism = "LOGIN"
                            auth_username = user
                            auth_password = pwd
                            self._send_line(sock, "235 2.7.0 Authentication successful")
                        else:
                            self._send_line(sock, "535 5.7.8 Authentication credentials invalid")
                elif upper.startswith("MAIL FROM:"):
                    addr = line[10:].strip()
                    if addr.startswith("<") and ">" in addr:
                        addr = addr[1 : addr.index(">")]
                    mail_from = addr
                    rcpt_to = []
                    self._send_line(sock, "250 2.1.0 Ok")
                elif upper.startswith("RCPT TO:"):
                    addr = line[8:].strip()
                    if addr.startswith("<") and ">" in addr:
                        addr = addr[1 : addr.index(">")]
                    rcpt_to.append(addr)
                    self._send_line(sock, "250 2.1.5 Ok")
                elif upper == "DATA":
                    if self.fail_on_data:
                        self._send_line(sock, "554 5.5.0 Simulated DATA failure")
                        continue
                    self._send_line(sock, "354 End data with <CR><LF>.<CR><LF>")
                    data_chunks: list[bytes] = []
                    data_terminated = False
                    while not self._stop_event.is_set():
                        dline = reader.readline()
                        if dline is None:
                            break
                        stripped = dline.rstrip(b"\r\n")
                        if dline.endswith(b"\n") and stripped == b".":
                            data_terminated = True
                            break
                        if dline.startswith(b".."):
                            dline = dline[1:]
                        data_chunks.append(dline)
                    if not data_terminated:
                        break
                    raw_bytes = b"".join(data_chunks)
                    captured = self._parse_message(
                        mail_from=mail_from,
                        rcpt_to=list(rcpt_to),
                        raw_bytes=raw_bytes,
                        tls_used=tls_active,
                        auth_mechanism=auth_mechanism,
                        auth_username=auth_username,
                        auth_password=auth_password,
                    )
                    with self._lock:
                        self.messages.append(captured)
                    self._send_line(sock, "250 2.0.0 Ok: queued")
                elif upper == "RSET":
                    mail_from = ""
                    rcpt_to = []
                    self._send_line(sock, "250 2.0.0 Ok")
                elif upper == "NOOP":
                    self._send_line(sock, "250 2.0.0 Ok")
                elif upper == "QUIT":
                    self._send_line(sock, "221 2.0.0 Bye")
                    break
                else:
                    self._send_line(sock, "502 Unimplemented")
        except (OSError, ssl.SSLError):
            pass
        finally:
            for s in (sock, raw_sock):
                with self._lock:
                    self._client_socks.discard(s)
                try:
                    s.close()
                except OSError:
                    pass

    @staticmethod
    def _parse_message(
        mail_from: str,
        rcpt_to: list[str],
        raw_bytes: bytes,
        tls_used: bool,
        auth_mechanism: str | None,
        auth_username: str | None,
        auth_password: str | None,
    ) -> CapturedEmail:
        msg = email.message_from_bytes(raw_bytes, policy=email.policy.default)
        subject = str(msg.get("Subject", ""))
        sender = str(msg.get("From", mail_from))
        to_hdr = msg.get_all("To", [])
        recipients = [str(v) for v in to_hdr] if to_hdr else list(rcpt_to)

        text_parts: list[str] = []
        html_parts: list[str] = []
        attachments: list[CapturedAttachment] = []

        for part in msg.walk():
            if part.is_multipart():
                continue
            disp = part.get_content_disposition()
            filename = part.get_filename()
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True)
            if payload is None:
                raw_p = part.get_payload()
                payload = raw_p.encode("utf-8") if isinstance(raw_p, str) else b""

            if filename or disp == "attachment":
                attachments.append(
                    CapturedAttachment(
                        filename=filename or "attachment.bin",
                        content_type=ctype,
                        data=payload,
                    )
                )
            elif ctype == "text/plain":
                charset = part.get_content_charset() or "utf-8"
                text_parts.append(payload.decode(charset, errors="replace"))
            elif ctype == "text/html":
                charset = part.get_content_charset() or "utf-8"
                html_parts.append(payload.decode(charset, errors="replace"))

        return CapturedEmail(
            mail_from=mail_from,
            rcpt_to=rcpt_to,
            raw_bytes=raw_bytes,
            subject=subject,
            sender=sender,
            recipients=recipients,
            text_body="".join(text_parts),
            html_body="".join(html_parts),
            attachments=attachments,
            tls_used=tls_used,
            auth_mechanism=auth_mechanism,
            auth_username=auth_username,
            auth_password=auth_password,
        )


# ---------------------------------------------------------------------------
# 5. IsolatedWorkspace
# ---------------------------------------------------------------------------


DEFAULT_SCHEDULE: dict[str, dict[str, str]] = {
    "Monday": {"start": "09:00", "late": "09:15", "end": "10:00"},
    "Tuesday": {"start": "09:00", "late": "09:15", "end": "10:00"},
    "Wednesday": {"start": "09:00", "late": "09:15", "end": "10:00"},
    "Thursday": {"start": "09:00", "late": "09:15", "end": "10:00"},
    "Friday": {"start": "09:00", "late": "09:15", "end": "10:00"},
    "Saturday": {"start": "09:00", "late": "09:15", "end": "10:00"},
    "Sunday": {"start": "00:00", "late": "00:00", "end": "00:00"},
}


class IsolatedWorkspace:
    """Isolated ``tmp_path``-backed runtime workspace preventing mutations to repo root."""

    def __init__(
        self,
        base_dir: Path,
        contacts: dict[str, dict[str, str]] | None = None,
        schedule: dict[str, dict[str, str]] | None = None,
        smtp_overrides: dict[str, Any] | None = None,
        app_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.root = Path(base_dir) / "workspace"
        self.root.mkdir(parents=True, exist_ok=True)
        self.reports_dir = self.root / "reports"
        self.charts_dir = self.root / "charts"
        self.reports_dir.mkdir(exist_ok=True)
        self.charts_dir.mkdir(exist_ok=True)

        self.repo_models_dir = REPO_ROOT / "models"
        self.contacts_path = self.root / "contacts.json"
        self.schedule_path = self.root / "s.json"
        self.smtp_settings_path = self.root / "smtp_settings.json"
        self.app_settings_path = self.root / "app_settings.json"
        self.database_path = self.root / "face_database.npy"

        contacts_data = (
            contacts
            if contacts is not None
            else {"Test Recipient": {"email": "recipient@example.test"}}
        )
        self.write_json(self.contacts_path, contacts_data)

        schedule_data = schedule if schedule is not None else DEFAULT_SCHEDULE
        self.write_json(self.schedule_path, schedule_data)

        smtp_data: dict[str, Any] = {
            "email": "attendance@example.test",
            "smtp_server": "127.0.0.1",
            "smtp_port": 2525,
            "password": "test-password",
            "security_mode": "none",
            "timeout_seconds": 5.0,
            "sender_name": "Attendance System",
            "subject_template": "Davomat Hisoboti",
            "body_template": "Ilova qilingan davomat hisoboti.",
            "auto_send_after_attendance": False,
        }
        if smtp_overrides:
            smtp_data.update(smtp_overrides)
        self.write_json(self.smtp_settings_path, smtp_data)

        app_data: dict[str, dict[str, Any]] = {
            "recognition": {
                "backend_mode": "cpu",
                "models_dir": str(self.repo_models_dir),
                "yunet_model_file": "face_detection_yunet_2023mar.onnx",
                "sface_model_file": "face_recognition_sface_2021dec.onnx",
                "detector_score_threshold": 0.6,
                "detector_nms_threshold": 0.3,
                "detector_top_k": 5000,
                "recognition_metric": "cosine",
                "cosine_threshold": 0.363,
                "l2_threshold": 1.128,
                "probability_threshold": 0.45,
                "min_enrollment_images": 5,
                "face_input_width": 320,
                "face_input_height": 320,
            },
            "camera": {
                "default_camera_source": "0",
                "max_camera_probe_index": 3,
                "camera_backend": "auto",
                "frame_width": 640,
                "frame_height": 480,
                "process_every_n_frames": 1,
                "frame_poll_ms": 15,
                "show_video_window": False,
                "attendance_window_title": "Davomat",
                "surveillance_window_title": "Kuzatuv",
                "show_overlay": True,
                "overlay_font_scale": 0.7,
                "overlay_thickness": 2,
                "color_ontime_bgr": [0, 255, 0],
                "color_late_bgr": [0, 255, 255],
                "color_unknown_bgr": [0, 0, 255],
            },
            "schedule": {
                "schedule_file": str(self.schedule_path),
                "timer_presets": [5, 10, 15, 30],
                "schedule_poll_interval_sec": 0.2,
                "countdown_refresh_ms": 200,
                "mark_absent_on_finish": True,
            },
            "paths": {
                "database_path": str(self.database_path),
                "contacts_path": str(self.contacts_path),
                "reports_dir": str(self.reports_dir),
                "charts_dir": str(self.charts_dir),
                "excel_prefix": "davomat",
                "chart_prefix": "chart",
                "cleanup_temp_charts": False,
            },
            "reporting_ui": {
                "window_geometry": "1024x768",
                "theme_bg": "#f5f5f5",
                "font_family": "Arial",
                "enable_binomial_analysis": True,
                "binomial_fallback_p": 0.8,
                "chart_figsize_w": 6.0,
                "chart_figsize_h": 4.0,
                "enable_similarity_analysis": True,
            },
        }
        if app_overrides:
            for section, values in app_overrides.items():
                if section in app_data and isinstance(values, dict):
                    app_data[section].update(values)
                else:
                    app_data[section] = values
        self.write_json(self.app_settings_path, app_data)

    @staticmethod
    def write_json(path: Path, data: Any) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return path

    @staticmethod
    def read_json(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def write_legacy_dlib_db(
        self, names: Sequence[str] = ("Legacy Student",)
    ) -> Path:
        """Write a synthetic legacy dlib ``face_database.npy`` (float64 128-D, no ``model_type``)."""
        rng = np.random.default_rng(12345)
        db: dict[str, dict[str, Any]] = {}
        for idx, name in enumerate(names):
            db[name] = {
                "surname": f"Familiya{idx}",
                "father_name": f"OtasiningIsmi{idx}",
                "faculty": "IT",
                "direction": "CS",
                "group": "101",
                "encodings": [rng.normal(size=(128,)).astype(np.float64)],
            }
        np.save(self.database_path, db, allow_pickle=True)
        return self.database_path

    def write_sface_db(self, entries: dict[str, dict[str, Any]]) -> Path:
        """Write an SFace-schema ``face_database.npy`` under this isolated workspace."""
        np.save(self.database_path, entries, allow_pickle=True)
        return self.database_path


# ---------------------------------------------------------------------------
# 6. HeadlessTkDriver
# ---------------------------------------------------------------------------


def _ensure_tcl_tk_env() -> None:
    """Populate TCL_LIBRARY/TK_LIBRARY on Windows if unset and standard/Anaconda dirs exist."""
    if sys.platform != "win32":
        return

    prefixes: list[Path] = []
    for raw_prefix in (sys.prefix, sys.base_prefix):
        if raw_prefix:
            p = Path(raw_prefix)
            if p not in prefixes:
                prefixes.append(p)

    if not os.environ.get("TCL_LIBRARY"):
        for prefix in prefixes:
            for candidate in (
                prefix / "Library" / "lib" / "tcl8.6",
                prefix / "tcl" / "tcl8.6",
            ):
                if (candidate / "init.tcl").is_file():
                    os.environ["TCL_LIBRARY"] = candidate.as_posix()
                    break
            if os.environ.get("TCL_LIBRARY"):
                break

    if not os.environ.get("TK_LIBRARY"):
        for prefix in prefixes:
            for candidate in (
                prefix / "Library" / "lib" / "tk8.6",
                prefix / "tcl" / "tk8.6",
            ):
                if (candidate / "tk.tcl").is_file():
                    os.environ["TK_LIBRARY"] = candidate.as_posix()
                    break
            if os.environ.get("TK_LIBRARY"):
                break


class HeadlessTkDriver:
    """Headless Tkinter UI test driver with callback exception trapping and dialog mocks."""

    def __init__(
        self,
        messagebox_answers: dict[str, Any] | None = None,
        filedialog_answers: dict[str, Any] | None = None,
    ) -> None:
        self.messagebox_answers = dict(messagebox_answers or {})
        self.filedialog_answers = dict(filedialog_answers or {})
        self.root: tk.Tk | None = None
        self.callback_errors: list[tuple[type[BaseException], BaseException, Any]] = []
        self.dialog_calls: list[dict[str, Any]] = []
        self._orig_messagebox: dict[str, Any] = {}
        self._orig_filedialog: dict[str, Any] = {}
        self._closed = False

    def start(self) -> HeadlessTkDriver:
        if self.root is not None:
            return self
        _ensure_tcl_tk_env()
        self._install_dialog_patches()
        gc.collect()
        try:
            self.root = tk.Tk()
        except tk.TclError:
            gc.collect()
            time.sleep(0.05)
            self.root = tk.Tk()
        self.root.withdraw()
        self.root.report_callback_exception = self._on_callback_exception
        return self

    def __enter__(self) -> HeadlessTkDriver:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self.assert_no_errors()
        finally:
            self.close()

    def _on_callback_exception(
        self, exc_type: type[BaseException], exc_val: BaseException, exc_tb: Any
    ) -> None:
        self.callback_errors.append((exc_type, exc_val, exc_tb))

    def _install_dialog_patches(self) -> None:
        mb_defaults: dict[str, Any] = {
            "showinfo": "ok",
            "showwarning": "ok",
            "showerror": "ok",
            "askyesno": True,
            "askokcancel": True,
            "askquestion": "yes",
            "askretrycancel": True,
        }
        for name, default_val in mb_defaults.items():
            self._orig_messagebox[name] = getattr(messagebox, name)

            def _make_mb(fn_name: str, fallback: Any) -> Callable[..., Any]:
                def _wrapper(title: Any = None, message: Any = None, **kwargs: Any) -> Any:
                    ans = self.messagebox_answers.get(fn_name, fallback)
                    self.dialog_calls.append(
                        {
                            "module": "messagebox",
                            "func": fn_name,
                            "title": title,
                            "message": message,
                            "kwargs": kwargs,
                            "returned": ans,
                        }
                    )
                    return ans

                return _wrapper

            setattr(messagebox, name, _make_mb(name, default_val))

        fd_defaults: dict[str, Any] = {
            "askopenfilename": "",
            "askopenfilenames": (),
            "asksaveasfilename": "",
            "askdirectory": "",
        }
        for name, default_val in fd_defaults.items():
            self._orig_filedialog[name] = getattr(filedialog, name)

            def _make_fd(fn_name: str, fallback: Any) -> Callable[..., Any]:
                def _wrapper(**kwargs: Any) -> Any:
                    ans = self.filedialog_answers.get(fn_name, fallback)
                    self.dialog_calls.append(
                        {
                            "module": "filedialog",
                            "func": fn_name,
                            "kwargs": kwargs,
                            "returned": ans,
                        }
                    )
                    return ans

                return _wrapper

            setattr(filedialog, name, _make_fd(name, default_val))

    def _restore_dialog_patches(self) -> None:
        for name, orig in self._orig_messagebox.items():
            setattr(messagebox, name, orig)
        self._orig_messagebox.clear()
        for name, orig in self._orig_filedialog.items():
            setattr(filedialog, name, orig)
        self._orig_filedialog.clear()

    def pump(self, ms: int = 20) -> None:
        if self.root is None:
            raise RuntimeError("HeadlessTkDriver has not been started")
        end = time.monotonic() + max(0.0, ms / 1000.0)
        while True:
            self.root.update_idletasks()
            self.root.update()
            if time.monotonic() >= end:
                break
            time.sleep(0.005)

    def pump_until(
        self, predicate: Callable[[], bool], timeout: float = 5.0, step_ms: int = 20
    ) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.pump(step_ms)
            if predicate():
                return True
        self.pump(step_ms)
        return bool(predicate())

    def walk_widgets(self, root_widget: tk.Misc | None = None) -> list[tk.Misc]:
        start = root_widget if root_widget is not None else self.root
        if start is None:
            return []
        result: list[tk.Misc] = []
        queue: list[tk.Misc] = [start]
        while queue:
            w = queue.pop(0)
            result.append(w)
            try:
                queue.extend(w.winfo_children())
            except tk.TclError:
                pass
        return result

    def find_button(
        self, text: str, exact: bool = False, root_widget: tk.Misc | None = None
    ) -> tk.Button | ttk.Button:
        for w in self.walk_widgets(root_widget):
            if isinstance(w, (tk.Button, ttk.Button)):
                try:
                    w_text = str(w.cget("text"))
                except tk.TclError:
                    continue
                if (exact and w_text == text) or (not exact and text in w_text):
                    return w
        raise LookupError(f"Button matching {text!r} (exact={exact}) not found")

    def click_button(
        self, text: str, exact: bool = False, root_widget: tk.Misc | None = None
    ) -> tk.Button | ttk.Button:
        btn = self.find_button(text, exact=exact, root_widget=root_widget)
        btn.invoke()
        self.pump(10)
        return btn

    def find_entries(
        self,
        root_widget: tk.Misc | None = None,
        include_combobox: bool = False,
    ) -> list[tk.Entry | ttk.Entry]:
        return [
            w
            for w in self.walk_widgets(root_widget)
            if isinstance(w, (tk.Entry, ttk.Entry))
            and (include_combobox or not isinstance(w, ttk.Combobox))
        ]

    def set_entry(self, entry: tk.Entry | ttk.Entry, value: str) -> None:
        entry.delete(0, tk.END)
        entry.insert(0, value)
        self.pump(5)

    def select_option_menu(
        self, option_menu: tk.OptionMenu | ttk.OptionMenu, label: str
    ) -> None:
        menu = option_menu["menu"]
        end_idx = menu.index("end")
        if end_idx is None:
            raise LookupError("OptionMenu has no entries")
        for idx in range(end_idx + 1):
            try:
                item_label = menu.entrycget(idx, "label")
            except tk.TclError:
                continue
            if str(item_label) == str(label):
                menu.invoke(idx)
                self.pump(10)
                return
        raise LookupError(f"OptionMenu item {label!r} not found")

    def select_combobox(self, combobox: ttk.Combobox, value: str) -> None:
        combobox.set(value)
        combobox.event_generate("<<ComboboxSelected>>")
        self.pump(10)

    def select_notebook_tab(self, notebook: ttk.Notebook, text: str) -> None:
        for tab_id in notebook.tabs():
            if text in str(notebook.tab(tab_id, "text")):
                notebook.select(tab_id)
                self.pump(10)
                return
        raise LookupError(f"Notebook tab matching {text!r} not found")

    def assert_no_errors(self) -> None:
        if self.callback_errors:
            formatted = "; ".join(
                f"{et.__name__}: {ev}" for et, ev, _ in self.callback_errors
            )
            raise AssertionError(
                f"Unhandled Tkinter callback exception(s): {formatted}"
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.root is not None:
                try:
                    if self.root.winfo_exists():
                        for after_id in self.root.tk.call("after", "info"):
                            try:
                                self.root.after_cancel(after_id)
                            except tk.TclError:
                                pass
                        self.root.destroy()
                except tk.TclError:
                    pass
                self.root = None
        finally:
            self._restore_dialog_patches()
            gc.collect()


# ---------------------------------------------------------------------------
# 7. Lazy Entrypoint Loader (`face.py` / `face_CUDA.py`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntrypointInfo:
    mode: Literal["cpu", "cuda"]
    module_name: str
    module: Any | None
    backend_mode: str | None
    create_app: Callable[..., Any] | None
    main: Callable[[], int] | None
    import_error: str | None

    @property
    def is_modernized(self) -> bool:
        return (
            self.import_error is None
            and self.module is not None
            and self.backend_mode == self.mode
            and callable(self.create_app)
            and callable(self.main)
        )


def load_entrypoint(
    mode: Literal["cpu", "cuda"], reload_module: bool = False
) -> EntrypointInfo:
    """Lazily import ``face`` (cpu) or ``face_CUDA`` (cuda) without creating a Tk window."""
    if mode == "cpu":
        mod_name = "face"
    elif mode == "cuda":
        mod_name = "face_CUDA"
    else:
        raise ValueError(f"Invalid mode {mode!r}; expected 'cpu' or 'cuda'")

    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    try:
        if reload_module and mod_name in sys.modules:
            mod = importlib.reload(sys.modules[mod_name])
        else:
            mod = importlib.import_module(mod_name)
    except Exception as exc:
        return EntrypointInfo(
            mode=mode,
            module_name=mod_name,
            module=None,
            backend_mode=None,
            create_app=None,
            main=None,
            import_error=f"{type(exc).__name__}: {exc}",
        )

    return EntrypointInfo(
        mode=mode,
        module_name=mod_name,
        module=mod,
        backend_mode=getattr(mod, "BACKEND_MODE", None),
        create_app=getattr(mod, "create_app", None),
        main=getattr(mod, "main", None),
        import_error=None,
    )
