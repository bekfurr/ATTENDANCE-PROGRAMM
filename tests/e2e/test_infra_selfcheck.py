"""Self-checks validating E2E test infrastructure, fixtures, mocks, and drivers."""

from __future__ import annotations

import email.message
import hashlib
import os
import smtplib
import socket
import ssl
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import pytest

from tests.e2e.helpers import (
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


def _resolve_onnx_models_dir() -> Path | None:
    candidates = []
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


# ---------------------------------------------------------------------------
# 1. Face & Negative Fixtures Self-Checks
# ---------------------------------------------------------------------------


def test_face_fixtures_exist_and_decode(face_fixtures: FaceFixtureGenerator) -> None:
    assert set(FACE_IDENTITIES) == {
        "student_a",
        "student_b",
        "student_c",
        "unknown_person",
    }
    for identity in FACE_IDENTITIES:
        paths = face_fixtures.get_identity_paths(identity)
        assert len(paths) >= 5, f"Expected >=5 images for {identity}, got {len(paths)}"
        imgs = face_fixtures.load_identity_bgrs(identity)
        assert len(imgs) == len(paths)
        for img in imgs:
            assert img.ndim == 3 and img.shape[2] == 3
            assert img.dtype == np.uint8
            assert img.shape[0] >= 120 and img.shape[1] >= 120


def test_negative_fixtures_behave_as_expected(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    neg_paths = {p.name: p for p in face_fixtures.list_negative_paths()}
    expected_names = {
        "non_face_cat.png",
        "non_face_checkerboard.png",
        "non_face_blank.png",
        "non_face_noise.png",
        "corrupted.jpg",
        "empty.jpg",
    }
    assert expected_names.issubset(neg_paths.keys())

    for readable in (
        "non_face_cat.png",
        "non_face_checkerboard.png",
        "non_face_blank.png",
        "non_face_noise.png",
    ):
        img = face_fixtures.load_bgr(neg_paths[readable])
        assert img is not None and img.size > 0

    assert neg_paths["empty.jpg"].stat().st_size == 0
    assert face_fixtures.load_bgr(neg_paths["empty.jpg"]) is None
    assert face_fixtures.load_bgr(neg_paths["corrupted.jpg"]) is None


def test_runtime_frame_synthesis_helpers(face_fixtures: FaceFixtureGenerator) -> None:
    a_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    b_bgr = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[0])
    assert a_bgr is not None and b_bgr is not None

    transformed = face_fixtures.make_transformed_frame(
        a_bgr,
        size=(640, 480),
        scale=1.1,
        angle=5.0,
        brightness=0.9,
        aspect=0.95,
        offset=(20, -15),
    )
    assert transformed.shape == (480, 640, 3)
    assert transformed.dtype == np.uint8

    multi = face_fixtures.make_multi_face_frame(a_bgr, b_bgr, size=(640, 480))
    assert multi.shape == (480, 640, 3)
    assert multi.dtype == np.uint8

    small_multi = face_fixtures.make_multi_face_frame(a_bgr, b_bgr, size=(80, 40))
    assert small_multi.shape == (40, 80, 3)
    assert small_multi.dtype == np.uint8

    with pytest.raises(ValueError):
        face_fixtures.make_multi_face_frame(a_bgr, b_bgr, size=(10, 4))

    for kind in ("blank", "noise", "checkerboard"):
        nf = face_fixtures.make_non_face_frame(kind=kind, size=(320, 240))
        assert nf.shape == (240, 320, 3)
        assert nf.dtype == np.uint8


def test_onnx_yunet_sface_detection_and_separation(
    face_fixtures: FaceFixtureGenerator,
) -> None:
    models_dir = _resolve_onnx_models_dir()
    if models_dir is None:
        pytest.skip(
            "ONNX models not present in models/ or E2E_ONNX_MODELS_DIR; skipping ONNX validation"
        )

    yunet_path = str(models_dir / "face_detection_yunet_2023mar.onnx")
    sface_path = str(models_dir / "face_recognition_sface_2021dec.onnx")

    detector = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

    embeddings: dict[str, list[np.ndarray]] = {}
    for identity in FACE_IDENTITIES:
        embeddings[identity] = []
        for path in face_fixtures.get_identity_paths(identity):
            bgr = face_fixtures.load_bgr(path)
            assert bgr is not None
            h, w = bgr.shape[:2]
            detector.setInputSize((w, h))
            _, faces = detector.detect(bgr)
            assert faces is not None and len(faces) >= 1, f"No face detected in {path}"
            conf = float(faces[0][-1])
            assert conf >= 0.60, f"Low YuNet confidence {conf:.3f} on {path}"
            aligned = recognizer.alignCrop(bgr, faces[0])
            feat = recognizer.feature(aligned)
            assert feat.shape == (1, 128)
            embeddings[identity].append(feat)

    # Multi-face composition & transformed frame checks
    a0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_a")[0])
    b0 = face_fixtures.load_bgr(face_fixtures.get_identity_paths("student_b")[0])
    assert a0 is not None and b0 is not None
    t_frame = face_fixtures.make_transformed_frame(
        a0, size=(640, 480), scale=1.0, angle=5.0, brightness=1.05
    )
    detector.setInputSize((640, 480))
    _, t_faces = detector.detect(t_frame)
    assert t_faces is not None and len(t_faces) == 1 and float(t_faces[0][-1]) >= 0.60

    multi = face_fixtures.make_multi_face_frame(a0, b0, size=(640, 480))
    _, multi_faces = detector.detect(multi)
    assert multi_faces is not None and len(multi_faces) >= 2

    # Non-face fixtures must detect 0 faces
    for name in (
        "non_face_cat.png",
        "non_face_checkerboard.png",
        "non_face_blank.png",
        "non_face_noise.png",
    ):
        nf = face_fixtures.load_bgr(face_fixtures.get_negative_path(name))
        assert nf is not None
        h, w = nf.shape[:2]
        detector.setInputSize((w, h))
        _, nf_faces = detector.detect(nf)
        assert nf_faces is None or len(nf_faces) == 0, f"False positive face in {name}"

    # Intra-identity vs cross-identity separation
    for id_a in FACE_IDENTITIES:
        feats_a = embeddings[id_a]
        intra_scores = [
            float(
                recognizer.match(
                    feats_a[i], feats_a[j], cv2.FaceRecognizerSF_FR_COSINE
                )
            )
            for i in range(len(feats_a))
            for j in range(i + 1, len(feats_a))
        ]
        assert min(intra_scores) >= 0.70, (
            f"{id_a} min intra cosine {min(intra_scores):.4f} < 0.70"
        )

        inter_scores = [
            float(recognizer.match(fa, fb, cv2.FaceRecognizerSF_FR_COSINE))
            for id_b in FACE_IDENTITIES
            if id_b != id_a
            for fa in feats_a
            for fb in embeddings[id_b]
        ]
        assert max(inter_scores) <= 0.25, (
            f"{id_a} max inter cosine {max(inter_scores):.4f} > 0.25"
        )


# ---------------------------------------------------------------------------
# 2. MockVideoCapture & MockVideoCaptureFactory Self-Checks
# ---------------------------------------------------------------------------


def test_mock_video_capture_sequence_loop_and_props() -> None:
    f1 = np.zeros((480, 640, 3), dtype=np.uint8)
    f2 = np.full((480, 640, 3), 255, dtype=np.uint8)

    cap = MockVideoCapture([f1, f2], opened=True, loop=False)
    assert cap.isOpened() is True
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 640.0
    assert cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == 480.0
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 2.0

    ok1, out1 = cap.read()
    assert ok1 is True and out1 is not None and out1[0, 0, 0] == 0
    ok2, out2 = cap.read()
    assert ok2 is True and out2 is not None and out2[0, 0, 0] == 255
    assert cap.get(cv2.CAP_PROP_POS_FRAMES) == 2.0

    # Exhausted non-looping stream returns (False, None)
    ok3, out3 = cap.read()
    assert ok3 is False and out3 is None

    # Seek back with set()
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, 0) is True
    ok_seek, out_seek = cap.read()
    assert ok_seek is True and out_seek is not None and out_seek[0, 0, 0] == 0

    cap.release()
    assert cap.released is True
    assert cap.isOpened() is False
    assert cap.read() == (False, None)
    assert cap.set(cv2.CAP_PROP_POS_FRAMES, 0) is False

    # Looping & unopened modes
    loop_cap = MockVideoCapture([f1, f2], loop=True)
    vals = [loop_cap.read()[1][0, 0, 0] for _ in range(5)]  # type: ignore[index]
    assert vals == [0, 255, 0, 255, 0]

    closed_cap = MockVideoCapture([f1], opened=False)
    assert closed_cap.isOpened() is False
    assert closed_cap.read() == (False, None)


def test_mock_video_capture_factory_records_api_preference(
    mock_camera_factory: MockVideoCaptureFactory,
) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    mock_camera_factory.register(0, lambda: MockVideoCapture([frame], opened=True))
    mock_camera_factory.register(
        "rtsp://127.0.0.1/stream", lambda: MockVideoCapture([frame], opened=True)
    )

    c0 = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    c1 = cv2.VideoCapture("rtsp://127.0.0.1/stream")
    c2 = cv2.VideoCapture(99)

    assert c0.isOpened() is True
    assert c1.isOpened() is True
    assert c2.isOpened() is False
    assert mock_camera_factory.calls == [
        (0, cv2.CAP_DSHOW),
        ("rtsp://127.0.0.1/stream", None),
        (99, None),
    ]


# ---------------------------------------------------------------------------
# 3. LocalSmtpServer Self-Checks
# ---------------------------------------------------------------------------


def _build_mime_email(
    sender: str,
    recipient: str,
    subject: str,
    body: str,
    attachment_name: str | None = None,
    attachment_bytes: bytes | None = None,
) -> email.message.EmailMessage:
    msg = email.message.EmailMessage()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(body)
    if attachment_name and attachment_bytes is not None:
        msg.add_attachment(
            attachment_bytes,
            maintype="application",
            subtype="octet-stream",
            filename=attachment_name,
        )
    return msg


@pytest.mark.parametrize("mode", ["none", "starttls", "ssl"])
def test_local_smtp_server_security_modes_and_attachments(
    smtp_server_factory, mode: str
) -> None:
    srv: LocalSmtpServer = smtp_server_factory(
        security_mode=mode,
        expected_credentials=("user@example.test", "s3cr3t"),
    )
    payload_bytes = b"PK\x03\x04\x00\x01\xffbinary-xlsx-mock"
    msg = _build_mime_email(
        sender="user@example.test",
        recipient="dean@example.test",
        subject=f"Report ({mode})",
        body="Salom, davomat ilova qilindi.",
        attachment_name="davomat.xlsx",
        attachment_bytes=payload_bytes,
    )

    if mode == "ssl":
        ctx = ssl.create_default_context(cafile=str(srv.cert_path))
        with smtplib.SMTP_SSL("127.0.0.1", srv.port, timeout=5.0, context=ctx) as cli:
            cli.login("user@example.test", "s3cr3t")
            cli.send_message(msg)
    elif mode == "starttls":
        ctx = ssl.create_default_context(cafile=str(srv.cert_path))
        with smtplib.SMTP("127.0.0.1", srv.port, timeout=5.0) as cli:
            cli.ehlo()
            assert cli.has_extn("starttls")
            cli.starttls(context=ctx)
            cli.ehlo()
            assert not cli.has_extn("starttls")
            cli.login("user@example.test", "s3cr3t")
            cli.send_message(msg)
    else:
        with smtplib.SMTP("127.0.0.1", srv.port, timeout=5.0) as cli:
            cli.ehlo()
            assert not cli.has_extn("starttls")
            cli.login("user@example.test", "s3cr3t")
            cli.send_message(msg)

    assert len(srv.messages) == 1
    cap = srv.messages[0]
    assert cap.mail_from == "user@example.test"
    assert cap.rcpt_to == ["dean@example.test"]
    assert cap.subject == f"Report ({mode})"
    assert "davomat ilova qilindi." in cap.text_body
    assert cap.tls_used is (mode in ("starttls", "ssl"))
    assert cap.auth_username == "user@example.test"
    assert cap.auth_password == "s3cr3t"
    assert len(cap.attachments) == 1
    assert cap.attachments[0].filename == "davomat.xlsx"
    assert cap.attachments[0].data == payload_bytes


@pytest.mark.parametrize("mech", ["PLAIN", "LOGIN"])
def test_local_smtp_server_auth_mechanisms_and_failures(
    smtp_server_factory, mech: str
) -> None:
    srv: LocalSmtpServer = smtp_server_factory(
        security_mode="none",
        auth_mechanisms=(mech,),
        expected_credentials=("alice", "wonderland"),
    )
    msg = _build_mime_email("alice@test", "bob@test", "Auth check", "ok")
    with smtplib.SMTP("127.0.0.1", srv.port, timeout=5.0) as cli:
        cli.login("alice", "wonderland")
        cli.send_message(msg)

    assert len(srv.messages) == 1
    assert srv.messages[0].auth_mechanism == mech

    # Wrong password must raise SMTPAuthenticationError
    with smtplib.SMTP("127.0.0.1", srv.port, timeout=5.0) as cli:
        with pytest.raises(smtplib.SMTPAuthenticationError):
            cli.login("alice", "wrong-pass")

    # Explicit reject_auth must raise SMTPAuthenticationError
    srv_rej: LocalSmtpServer = smtp_server_factory(
        security_mode="none", reject_auth=True
    )
    with smtplib.SMTP("127.0.0.1", srv_rej.port, timeout=5.0) as cli:
        with pytest.raises(smtplib.SMTPAuthenticationError):
            cli.login("alice", "wonderland")


def test_local_smtp_server_timeout_and_data_failure(smtp_server_factory) -> None:
    slow_srv: LocalSmtpServer = smtp_server_factory(
        security_mode="none", response_delay_sec=0.8
    )
    with pytest.raises((TimeoutError, OSError)):
        smtplib.SMTP("127.0.0.1", slow_srv.port, timeout=0.15)

    fail_srv: LocalSmtpServer = smtp_server_factory(
        security_mode="none", fail_on_data=True
    )
    msg = _build_mime_email("a@test", "b@test", "Subj", "Body")
    with smtplib.SMTP("127.0.0.1", fail_srv.port, timeout=5.0) as cli:
        with pytest.raises(smtplib.SMTPDataError):
            cli.send_message(msg)
    assert fail_srv.messages == []


def _recv_smtp_reply(sock: socket.socket) -> list[str]:
    """Read a complete single- or multi-line SMTP response from a raw socket."""
    lines: list[str] = []
    buf = bytearray()
    while True:
        while b"\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                return lines
            buf.extend(chunk)
        nl = buf.find(b"\n")
        raw_line = bytes(buf[: nl + 1])
        del buf[: nl + 1]
        line = raw_line.rstrip(b"\r\n").decode("utf-8", errors="replace")
        lines.append(line)
        if len(line) >= 4 and line[:3].isdigit() and line[3] == " ":
            return lines


def test_local_smtp_server_mid_data_abrupt_disconnect_aborts_message(
    smtp_server_factory,
) -> None:
    srv: LocalSmtpServer = smtp_server_factory(security_mode="none")

    for partial_payload in (
        b"Subject: incomplete\r\n\r\npartial body without terminator",
        b"Subject: bare-dot\r\n\r\n.",
    ):
        with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
            greeting = _recv_smtp_reply(sock)
            assert greeting and greeting[-1].startswith("220 ")

            sock.sendall(b"EHLO localhost\r\n")
            ehlo = _recv_smtp_reply(sock)
            assert ehlo and ehlo[-1].startswith("250 ")

            sock.sendall(b"MAIL FROM:<a@test>\r\n")
            assert _recv_smtp_reply(sock)[-1].startswith("250 ")

            sock.sendall(b"RCPT TO:<b@test>\r\n")
            assert _recv_smtp_reply(sock)[-1].startswith("250 ")

            sock.sendall(b"DATA\r\n")
            assert _recv_smtp_reply(sock)[-1].startswith("354 ")

            sock.sendall(partial_payload)
        # Allow daemon handler thread to observe EOF and exit cleanly
        time.sleep(0.1)

    assert srv.messages == []

    # Subsequent valid delivery still succeeds cleanly
    valid_msg = _build_mime_email("a@test", "b@test", "Valid", "complete body")
    with smtplib.SMTP("127.0.0.1", srv.port, timeout=5.0) as cli:
        cli.send_message(valid_msg)
    assert len(srv.messages) == 1
    assert srv.messages[0].subject == "Valid"


def test_local_smtp_server_malformed_auth_base64_returns_501_and_recovers(
    smtp_server_factory,
) -> None:
    srv: LocalSmtpServer = smtp_server_factory(
        security_mode="none",
        auth_mechanisms=("PLAIN", "LOGIN"),
        expected_credentials=("alice", "wonderland"),
    )

    def _run_session(steps: list[tuple[bytes, str]]) -> None:
        with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
            assert _recv_smtp_reply(sock)[-1].startswith("220 ")
            sock.sendall(b"EHLO localhost\r\n")
            assert _recv_smtp_reply(sock)[-1].startswith("250 ")
            for cmd, expected_code in steps:
                sock.sendall(cmd)
                reply = _recv_smtp_reply(sock)
                assert reply, f"Unexpected EOF after {cmd!r}"
                assert reply[-1].startswith(expected_code + " "), (
                    f"Expected {expected_code} after {cmd!r}, got {reply!r}"
                )

    # 1-step AUTH PLAIN with malformed base64
    _run_session([(b"AUTH PLAIN !!!not_base64!!!\r\n", "501"), (b"QUIT\r\n", "221")])
    # 2-step AUTH PLAIN with malformed base64
    _run_session(
        [
            (b"AUTH PLAIN\r\n", "334"),
            (b"!!!not_base64!!!\r\n", "501"),
            (b"QUIT\r\n", "221"),
        ]
    )
    # 1-step AUTH LOGIN with malformed base64 username
    _run_session([(b"AUTH LOGIN !!!not_base64!!!\r\n", "501"), (b"QUIT\r\n", "221")])
    # 2-step AUTH LOGIN with malformed base64 username
    _run_session(
        [
            (b"AUTH LOGIN\r\n", "334"),
            (b"!!!not_base64!!!\r\n", "501"),
            (b"QUIT\r\n", "221"),
        ]
    )
    # 2-step AUTH LOGIN with valid base64 username ("alice") and malformed password
    _run_session(
        [
            (b"AUTH LOGIN\r\n", "334"),
            (b"YWxpY2U=\r\n", "334"),
            (b"!!!not_base64!!!\r\n", "501"),
            (b"QUIT\r\n", "221"),
        ]
    )

    # Server remains healthy for valid authenticated delivery afterwards
    msg = _build_mime_email("alice@test", "bob@test", "After bad b64", "ok")
    with smtplib.SMTP("127.0.0.1", srv.port, timeout=5.0) as cli:
        cli.login("alice", "wonderland")
        cli.send_message(msg)
    assert len(srv.messages) == 1
    assert srv.messages[0].subject == "After bad b64"


# ---------------------------------------------------------------------------
# 4. IsolatedWorkspace Self-Checks
# ---------------------------------------------------------------------------


def test_isolated_workspace_and_repo_immutability(
    isolated_workspace: IsolatedWorkspace, tmp_path: Path
) -> None:
    ws = isolated_workspace
    assert ws.root.parent == tmp_path
    assert ws.contacts_path.is_file()
    assert ws.schedule_path.is_file()
    assert ws.smtp_settings_path.is_file()
    assert ws.app_settings_path.is_file()
    assert ws.reports_dir.is_dir()
    assert ws.charts_dir.is_dir()

    smtp_cfg = ws.read_json(ws.smtp_settings_path)
    assert smtp_cfg["smtp_server"] == "127.0.0.1"
    assert smtp_cfg["email"] == "attendance@example.test"
    assert smtp_cfg["security_mode"] == "none"

    # Legacy dlib .npy helper
    legacy_path = ws.write_legacy_dlib_db(("Test Legacy",))
    loaded = np.load(legacy_path, allow_pickle=True).item()
    assert "Test Legacy" in loaded
    assert "model_type" not in loaded["Test Legacy"]
    enc0 = loaded["Test Legacy"]["encodings"][0]
    assert enc0.shape == (128,) and enc0.dtype == np.float64

    # Verify root smtp_settings.json & contacts.json were not touched (hash check)
    root_smtp = REPO_ROOT / "smtp_settings.json"
    if root_smtp.is_file():
        digest_before = hashlib.sha256(root_smtp.read_bytes()).hexdigest()
        ws.write_json(ws.smtp_settings_path, {"mutated": True})
        digest_after = hashlib.sha256(root_smtp.read_bytes()).hexdigest()
        assert digest_before == digest_after


# ---------------------------------------------------------------------------
# 5. HeadlessTkDriver Self-Checks
# ---------------------------------------------------------------------------


def test_headless_tk_driver_widget_driving_and_dialogs(
    tk_driver: HeadlessTkDriver,
) -> None:
    root = tk_driver.root
    assert root is not None

    tk_driver.messagebox_answers["askyesno"] = False
    tk_driver.messagebox_answers["askquestion"] = "no"
    tk_driver.messagebox_answers["askretrycancel"] = False
    tk_driver.filedialog_answers["askopenfilename"] = "/fake/selected.png"

    clicked_values: list[str] = []
    entry = ttk.Entry(root)
    entry.pack()

    om_var = tk.StringVar(value="5")
    om = ttk.OptionMenu(root, om_var, "5", "5", "10", "15", "30")
    om.pack()

    cb = ttk.Combobox(root, values=["cosine", "l2"])
    cb.set("cosine")
    cb.pack()

    nb = ttk.Notebook(root)
    tab1 = ttk.Frame(nb)
    tab2 = ttk.Frame(nb)
    nb.add(tab1, text="Umumiy")
    nb.add(tab2, text="Sozlamalar")
    nb.pack()

    def _on_save() -> None:
        ans = messagebox.askyesno("Confirm", "Save?")
        q_ans = messagebox.askquestion("Question", "Proceed?")
        r_ans = messagebox.askretrycancel("Retry", "Retry?")
        fpath = filedialog.askopenfilename()
        clicked_values.append(
            f"{entry.get()}|{om_var.get()}|{cb.get()}|{ans}|{q_ans}|{r_ans}|{fpath}"
        )

    btn = ttk.Button(tab2, text="Saqlash", command=_on_save)
    btn.pack()

    tk_driver.set_entry(entry, "BEKFURR")
    tk_driver.select_option_menu(om, "15")
    tk_driver.select_combobox(cb, "l2")
    tk_driver.select_notebook_tab(nb, "Sozlamalar")
    tk_driver.click_button("Saqlash")

    assert clicked_values == [
        "BEKFURR|15|l2|False|no|False|/fake/selected.png"
    ]
    assert len(tk_driver.dialog_calls) == 4
    assert len(tk_driver.find_entries()) == 1
    assert len(tk_driver.find_entries(include_combobox=True)) == 2

    done_flag = [False]
    root.after(25, lambda: done_flag.__setitem__(0, True))
    assert tk_driver.pump_until(lambda: done_flag[0], timeout=2.0) is True


def test_headless_tk_driver_traps_callback_exceptions() -> None:
    orig_showinfo = messagebox.showinfo
    orig_askquestion = messagebox.askquestion
    orig_askretrycancel = messagebox.askretrycancel
    with HeadlessTkDriver() as drv:
        assert drv.root is not None

        def _boom() -> None:
            raise RuntimeError("boom inside tk callback")

        btn = ttk.Button(drv.root, text="Crash", command=_boom)
        btn.pack()
        drv.click_button("Crash")

        assert len(drv.callback_errors) == 1
        assert drv.callback_errors[0][0] is RuntimeError
        with pytest.raises(AssertionError, match="boom inside tk callback"):
            drv.assert_no_errors()

        # Clear trapped error so context manager exit verifies normal close
        drv.callback_errors.clear()

    assert messagebox.showinfo is orig_showinfo
    assert messagebox.askquestion is orig_askquestion
    assert messagebox.askretrycancel is orig_askretrycancel


# ---------------------------------------------------------------------------
# 6. Lazy Entrypoint Loader Self-Check
# ---------------------------------------------------------------------------


def test_load_entrypoint_lazy_inspection() -> None:
    for mode in ("cpu", "cuda"):
        info = load_entrypoint(mode)  # type: ignore[arg-type]
        assert info.mode == mode
        assert info.module_name == ("face" if mode == "cpu" else "face_CUDA")
        # Either modernized cleanly or reported import_error without crashing collection
        assert info.import_error is None or isinstance(info.import_error, str)

    with pytest.raises(ValueError):
        load_entrypoint("invalid")  # type: ignore[arg-type]
