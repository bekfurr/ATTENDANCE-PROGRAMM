"""Unit and integration tests for Milestone 1: config, storage, and recognition."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import warnings
import zlib

import cv2
import numpy as np
import pytest

from attendance_app import (
    AppSettings,
    ContactsStore,
    DetectedFace,
    FaceDatabaseStore,
    FaceEngine,
    LegacyDatabaseError,
    RecognitionSettings,
    SFACE_MODEL_FILENAME,
    SFACE_MODEL_TYPE,
    ScheduleStore,
    SmtpSettings,
    YUNET_MODEL_FILENAME,
    atomic_write_json,
    ensure_models,
    load_app_settings,
    load_smtp_settings,
    reset_app_settings,
    reset_smtp_settings,
    save_app_settings,
    save_smtp_settings,
    validate_app_settings,
    validate_smtp_settings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Offline deterministic 8-image (8, 64, 64) uint8 face fixture (Olivetti subjects 0, 1, 2:
# indices [0, 1, 2, 10, 11, 12, 20, 21]), zlib-compressed & base64-encoded so pytest
# needs zero runtime sklearn import and zero network access.
_OLIVETTI_FACES_B64 = (
    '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'
    'zcu3/j9bwriT'
)


def _load_face_fixture_images() -> list[np.ndarray]:
    raw = zlib.decompress(base64.b64decode(_OLIVETTI_FACES_B64))
    arr = np.frombuffer(raw, dtype=np.uint8).reshape((8, 64, 64))
    canvases: list[np.ndarray] = []
    for gray in arr:
        resized = cv2.resize(gray, (192, 192), interpolation=cv2.INTER_CUBIC)
        canvas = np.full((256, 256, 3), 128, dtype=np.uint8)
        bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        canvas[32:224, 32:224] = bgr
        canvases.append(canvas)
    return canvases


def _write_png_unicode(path: Path, bgr_img: np.ndarray) -> Path:
    ok, buf = cv2.imencode(".png", bgr_img)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return path


# ---------------------------------------------------------------------------
# Config & SMTP Tests
# ---------------------------------------------------------------------------


def test_default_smtp_settings_no_real_secrets() -> None:
    cfg = SmtpSettings()
    assert cfg.email == ""
    assert cfg.smtp_server == ""
    assert cfg.password == ""
    assert cfg.smtp_port == 587
    assert cfg.security_mode == "starttls"
    assert cfg.timeout_seconds == 15.0
    serialized = json.dumps(cfg.__dict__).lower()
    assert "shamsiddin" not in serialized
    assert "isff ilfm" not in serialized


def test_validate_smtp_settings_valid_and_errors() -> None:
    valid_tls = SmtpSettings(
        email="bot@school.uz",
        smtp_server="smtp.gmail.com",
        smtp_port=587,
        password="app-password",
        security_mode="starttls",
        timeout_seconds=10.0,
    )
    assert validate_smtp_settings(valid_tls) == []

    valid_ssl = replace(valid_tls, smtp_port=465, security_mode="ssl")
    assert validate_smtp_settings(valid_ssl) == []

    valid_none_local = SmtpSettings(
        email="bot@localhost.localdomain",
        smtp_server="127.0.0.1",
        smtp_port=1025,
        password="",
        security_mode="none",
        timeout_seconds=5.0,
    )
    assert validate_smtp_settings(valid_none_local) == []

    # Invalid cases
    assert validate_smtp_settings(SmtpSettings())  # empty defaults fail validation
    assert validate_smtp_settings(replace(valid_tls, email="bad-email"))
    assert validate_smtp_settings(replace(valid_tls, smtp_server="bad host"))
    assert validate_smtp_settings(replace(valid_tls, smtp_port=0))
    assert validate_smtp_settings(replace(valid_tls, smtp_port=65536))
    assert validate_smtp_settings(replace(valid_tls, smtp_port=True))  # type: ignore[arg-type]
    assert validate_smtp_settings(replace(valid_tls, security_mode="ssh"))  # type: ignore[arg-type]
    assert validate_smtp_settings(replace(valid_tls, password=""))
    assert validate_smtp_settings(replace(valid_tls, timeout_seconds=0.0))
    assert validate_smtp_settings(replace(valid_tls, timeout_seconds=float("nan")))
    assert validate_smtp_settings(replace(valid_tls, subject_template="   "))


def test_smtp_settings_roundtrip_partial_and_corrupt(tmp_path: Path) -> None:
    cfg_path = tmp_path / "smtp.json"
    assert load_smtp_settings(cfg_path) == SmtpSettings()

    cfg = SmtpSettings(
        email="admin@uni.uz",
        smtp_server="smtp.uni.uz",
        smtp_port=465,
        password="secret",
        security_mode="ssl",
        timeout_seconds=20.0,
        sender_name="Davomat Tizimi",
        auto_send_after_attendance=True,
    )
    save_smtp_settings(cfg_path, cfg)
    loaded = load_smtp_settings(cfg_path)
    assert loaded == cfg

    with pytest.raises(ValueError):
        save_smtp_settings(cfg_path, replace(cfg, smtp_port=99999))

    # Partial 4-key legacy JSON merges defaults
    partial_path = tmp_path / "partial_smtp.json"
    partial_path.write_text(
        json.dumps(
            {
                "email": "legacy@uni.uz",
                "smtp_server": "smtp.uni.uz",
                "smtp_port": 587,
                "password": "pw",
                "unknown_legacy_field": 123,
            }
        ),
        encoding="utf-8",
    )
    merged = load_smtp_settings(partial_path)
    assert merged.email == "legacy@uni.uz"
    assert merged.security_mode == "starttls"
    assert merged.timeout_seconds == 15.0

    # Corrupt JSON falls back cleanly
    corrupt_path = tmp_path / "corrupt_smtp.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    assert load_smtp_settings(corrupt_path) == SmtpSettings()

    # Reset clears secrets
    reset_cfg = reset_smtp_settings(cfg_path)
    assert reset_cfg == SmtpSettings()
    assert load_smtp_settings(cfg_path) == SmtpSettings()


def test_app_settings_defaults_validation_and_roundtrip(tmp_path: Path) -> None:
    defaults = AppSettings()
    assert validate_app_settings(defaults) == []
    assert defaults.camera.color_late_bgr == (0, 165, 255)  # fixed orange BGR

    # Validation checks across sections
    bad_backend = AppSettings(recognition=replace(defaults.recognition, backend_mode="tpu"))  # type: ignore[arg-type]
    assert validate_app_settings(bad_backend)

    bad_thresh = AppSettings(
        recognition=replace(defaults.recognition, cosine_threshold=1.5, min_enrollment_images=0)
    )
    assert len(validate_app_settings(bad_thresh)) >= 2

    bad_cam = AppSettings(camera=replace(defaults.camera, color_late_bgr=(256, 0, 0)))
    assert validate_app_settings(bad_cam)

    bad_presets = AppSettings(schedule=replace(defaults.schedule, timer_presets=[]))
    assert validate_app_settings(bad_presets)

    bad_bool_preset = AppSettings(schedule=replace(defaults.schedule, timer_presets=[True]))  # type: ignore[list-item]
    assert validate_app_settings(bad_bool_preset)

    bad_ui = AppSettings(
        reporting_ui=replace(
            defaults.reporting_ui,
            window_geometry="100x100",
            theme_bg="red",
            binomial_fallback_p=1.2,
        )
    )
    assert len(validate_app_settings(bad_ui)) == 3

    # Roundtrip preserves BGR tuples & custom stock values
    settings_path = tmp_path / "app_settings.json"
    custom = AppSettings(
        recognition=replace(defaults.recognition, cosine_threshold=0.42, min_enrollment_images=5),
        camera=replace(defaults.camera, color_ontime_bgr=(10, 200, 30)),
        schedule=replace(defaults.schedule, timer_presets=[5, 20, 45]),
    )
    save_app_settings(settings_path, custom)
    loaded = load_app_settings(settings_path)
    assert loaded == custom
    assert isinstance(loaded.camera.color_ontime_bgr, tuple)
    assert isinstance(loaded.camera.color_late_bgr, tuple)
    assert isinstance(loaded.camera.color_unknown_bgr, tuple)

    # Corrupt JSON falls back cleanly
    corrupt = tmp_path / "corrupt_app.json"
    corrupt.write_text("[]", encoding="utf-8")
    assert load_app_settings(corrupt) == AppSettings()

    # Reset restores defaults
    assert reset_app_settings(settings_path) == AppSettings()
    assert load_app_settings(settings_path) == AppSettings()


# ---------------------------------------------------------------------------
# Storage Tests
# ---------------------------------------------------------------------------


def test_contacts_store_utf8_validation_and_colon_safe_delete(tmp_path: Path) -> None:
    store = ContactsStore(tmp_path / "contacts.json")
    assert store.load() == {}

    store.add_or_update("O'g'iloy Qo'chqorova", "ogiloy@uni.uz")
    store.add_or_update("Lab: 101", "lab101@uni.uz")
    loaded = store.load()
    assert loaded["O'g'iloy Qo'chqorova"]["email"] == "ogiloy@uni.uz"
    assert loaded["Lab: 101"]["email"] == "lab101@uni.uz"

    # Update existing
    store.add_or_update("Lab: 101", "updated_lab@uni.uz")
    assert store.load()["Lab: 101"]["email"] == "updated_lab@uni.uz"

    # Exact colon-safe delete
    remaining = store.delete("Lab: 101")
    assert "Lab: 101" not in remaining
    assert "O'g'iloy Qo'chqorova" in store.load()

    with pytest.raises(KeyError):
        store.delete("Nonexistent")

    with pytest.raises(ValueError):
        store.add_or_update("   ", "valid@uni.uz")
    with pytest.raises(ValueError):
        store.add_or_update("Valid Name", "not-an-email")

    bad_json = tmp_path / "bad_contacts.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        ContactsStore(bad_json).load()


def test_schedule_store_valid_off_day_and_validation(tmp_path: Path) -> None:
    sched_path = tmp_path / "s.json"
    store = ScheduleStore(sched_path)
    with pytest.raises(FileNotFoundError):
        store.load()

    valid_schedule = {
        "Monday": {"start": "09:00", "late": "09:15", "end": "10:00"},
        "Tuesday": {"start": "09:00", "late": "09:00", "end": "10:00"},
        "Wednesday": {"start": "09:00", "late": "09:15", "end": "10:00"},
        "Thursday": {"start": "09:28", "late": "09:40", "end": "10:00"},
        "Friday": {"start": "09:00", "late": "09:15", "end": "10:00"},
        "Saturday": {"start": "09:00", "late": "09:15", "end": "10:00"},
        "Sunday": {"start": "00:00", "late": "00:00", "end": "00:00"},
    }
    assert ScheduleStore.validate_schedule(valid_schedule) == []
    assert ScheduleStore.is_off_day(valid_schedule["Sunday"])
    assert not ScheduleStore.is_off_day(valid_schedule["Monday"])

    store.save(valid_schedule)
    assert store.load() == valid_schedule

    missing_sunday = {k: v for k, v in valid_schedule.items() if k != "Sunday"}
    missing_sunday_errors = ScheduleStore.validate_schedule(missing_sunday)
    assert any("Sunday" in err for err in missing_sunday_errors)
    assert ScheduleStore.validate_schedule(missing_sunday, require_all_weekdays=False) == []

    # Invalid schedules
    for bad in (
        {},
        missing_sunday,
        {"Monday": {"start": "09:00", "late": "09:15", "end": "10:00"}},
        {"Funday": {"start": "09:00", "late": "09:15", "end": "10:00"}},
        {"Monday": {"start": "09:30", "late": "09:15", "end": "10:00"}},  # late < start
        {"Monday": {"start": "09:00", "late": "10:00", "end": "10:00"}},  # end <= late
        {"Monday": {"start": "09:00", "late": "09:00", "end": "09:00"}},  # zero-length non-off
        {"Monday": {"start": "9:00", "late": "09:15", "end": "10:00"}},   # missing leading 0
        {"Monday": {"start": "25:00", "late": "25:15", "end": "25:30"}},
        {"Monday": {"start": "09:00", "late": "09:15"}},                  # partial
    ):
        assert ScheduleStore.validate_schedule(bad)
        with pytest.raises(ValueError):
            store.save(bad)  # type: ignore[arg-type]


def test_face_database_store_sface_roundtrip_and_uniqueness(tmp_path: Path) -> None:
    db: dict = {}
    k1 = FaceDatabaseStore.make_student_key(db, "Ali", "Valiyev", "CS-101")
    assert k1 == "Ali"
    vec = (np.ones(128, dtype=np.float32) / np.float32(np.sqrt(128.0))).astype(np.float32)
    db[k1] = {
        "name": "Ali",
        "surname": "Valiyev",
        "father_name": "Karimovich",
        "faculty": "IT",
        "direction": "SE",
        "group": "CS-101",
        "encodings": [vec],
        "model_type": SFACE_MODEL_TYPE,
    }

    k2 = FaceDatabaseStore.make_student_key(db, "Ali", "Valiyev", "CS-101")
    assert k2 == "Ali Valiyev (CS-101)"
    db[k2] = {**db[k1], "encodings": [vec.copy()]}

    k3 = FaceDatabaseStore.make_student_key(db, "Ali", "Valiyev", "CS-101")
    assert k3 == "Ali Valiyev (CS-101)_2"

    db_path = tmp_path / "sface_db.npy"
    FaceDatabaseStore.save(db_path, db)
    assert not FaceDatabaseStore.is_legacy_dlib_db(db)

    reloaded = FaceDatabaseStore.load(db_path)
    assert not FaceDatabaseStore.is_legacy_dlib_db(reloaded)
    assert set(reloaded.keys()) == {"Ali", "Ali Valiyev (CS-101)"}
    assert reloaded["Ali"]["model_type"] == SFACE_MODEL_TYPE
    assert reloaded["Ali"]["encodings"][0].dtype == np.float32
    assert reloaded["Ali"]["encodings"][0].shape == (128,)


def test_face_database_store_detects_legacy_dlib_and_cuda_dbs(tmp_path: Path) -> None:
    legacy_path = REPO_ROOT / "face_database.npy"
    assert legacy_path.exists(), "Workspace legacy face_database.npy expected for read-only check."

    raw_legacy = FaceDatabaseStore.load(legacy_path, allow_legacy=True)
    assert FaceDatabaseStore.is_legacy_dlib_db(raw_legacy) is True
    with pytest.raises(LegacyDatabaseError):
        FaceDatabaseStore.load(legacy_path)

    # Legacy CUDA raw-pixel descriptors format
    cuda_legacy_path = tmp_path / "cuda_legacy.npy"
    np.save(
        cuda_legacy_path,
        {
            "Ali": {
                "surname": "V",
                "descriptors": [np.zeros((128, 128, 3), dtype=np.float32)],
            }
        },
        allow_pickle=True,
    )
    assert FaceDatabaseStore.is_legacy_dlib_db(
        FaceDatabaseStore.load(cuda_legacy_path, allow_legacy=True)
    )
    with pytest.raises(LegacyDatabaseError):
        FaceDatabaseStore.load(cuda_legacy_path)


# ---------------------------------------------------------------------------
# Package Import & Model Helper Tests
# ---------------------------------------------------------------------------


def test_package_import_has_no_gui_or_network_side_effects() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, attendance_app; assert 'tkinter' not in sys.modules; print(attendance_app.__version__)",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "2.0.0"


def test_ensure_models_local_models_exist_and_skip_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_dir = REPO_ROOT / "models"
    yunet_file = models_dir / YUNET_MODEL_FILENAME
    sface_file = models_dir / SFACE_MODEL_FILENAME
    assert yunet_file.is_file() and yunet_file.stat().st_size == 232_589
    assert sface_file.is_file() and sface_file.stat().st_size == 38_696_353

    def _fail_network(*args, **kwargs):
        raise AssertionError("Network must not be called when valid local models exist.")

    monkeypatch.setattr("urllib.request.urlopen", _fail_network)
    settings = RecognitionSettings(models_dir=str(models_dir))
    y_path, s_path = ensure_models(settings)
    assert y_path == yunet_file
    assert s_path == sface_file


def test_ensure_models_custom_dir_download_corruption_recovery_and_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_models = REPO_ROOT / "models"
    yunet_bytes = (source_models / YUNET_MODEL_FILENAME).read_bytes()
    sface_bytes = (source_models / SFACE_MODEL_FILENAME).read_bytes()

    def _fake_urlopen(req, timeout=30.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        payload = yunet_bytes if YUNET_MODEL_FILENAME in url else sface_bytes
        return io.BytesIO(payload)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    custom_dir = tmp_path / "custom_models"
    settings = RecognitionSettings(models_dir=str(custom_dir))

    y_path, s_path = ensure_models(settings, timeout_sec=5.0, retries=1)
    assert y_path.read_bytes() == yunet_bytes
    assert s_path.read_bytes() == sface_bytes

    # Corrupt YuNet file and verify automatic recovery
    y_path.write_bytes(b"corrupted-onnx-data")
    y_recovered, _ = ensure_models(settings, timeout_sec=5.0, retries=1)
    assert hashlib.sha256(y_recovered.read_bytes()).hexdigest() == hashlib.sha256(
        yunet_bytes
    ).hexdigest()

    # Failure case: bad payload / network failure leaves zero partial files
    fail_dir = tmp_path / "fail_models"
    fail_settings = RecognitionSettings(models_dir=str(fail_dir))

    def _always_fail(req, timeout=30.0):
        raise urllib.error.URLError("simulated offline failure")

    monkeypatch.setattr("urllib.request.urlopen", _always_fail)
    with pytest.raises(RuntimeError):
        ensure_models(fail_settings, timeout_sec=1.0, retries=1)
    assert list(fail_dir.glob("*.part")) == []
    assert not (fail_dir / YUNET_MODEL_FILENAME).exists()


# ---------------------------------------------------------------------------
# Recognition Engine Tests (Real Offline Face Fixtures)
# ---------------------------------------------------------------------------


def test_face_engine_backend_cpu_and_cuda_fallback() -> None:
    models_dir = str(REPO_ROOT / "models")
    cpu_engine = FaceEngine(
        RecognitionSettings(models_dir=models_dir, backend_mode="cpu"),
        requested_backend="cpu",
    )
    assert cpu_engine.requested_backend == "cpu"
    assert cpu_engine.active_backend == "cpu"
    assert cpu_engine.fallback_reason is None

    cuda_engine = FaceEngine(
        RecognitionSettings(models_dir=models_dir, backend_mode="cuda"),
    )
    assert cuda_engine.requested_backend == "cuda"
    if cuda_engine.cuda_available:
        assert cuda_engine.active_backend == "cuda"
        assert cuda_engine.fallback_reason is None
    else:
        assert cuda_engine.active_backend == "cpu"
        assert cuda_engine.fallback_reason
        assert "CPU" in cuda_engine.fallback_reason

    with pytest.raises(ValueError):
        FaceEngine(RecognitionSettings(models_dir=models_dir), requested_backend="npu")


def test_face_engine_ort_vs_opencv_sface_numerical_equivalence() -> None:
    faces = _load_face_fixture_images()
    engine = FaceEngine(RecognitionSettings(models_dir=str(REPO_ROOT / "models")))
    assert engine._ort_session is not None

    detected = engine.detect_faces(faces[0])
    assert len(detected) == 1
    assert detected[0].score > 0.8

    ort_emb = engine.extract_embedding(faces[0], detected[0])
    assert ort_emb.shape == (128,)
    assert ort_emb.dtype == np.float32
    assert np.linalg.norm(ort_emb) == pytest.approx(1.0, abs=1e-5)

    # Compare directly against OpenCV FaceRecognizerSF.feature(alignCrop(...))
    aligned = engine._recognizer.alignCrop(faces[0], detected[0].raw_row)
    cv_raw = engine._recognizer.feature(aligned).reshape(-1).astype(np.float32)
    cv_emb = cv_raw / np.linalg.norm(cv_raw)
    assert float(np.max(np.abs(ort_emb - cv_emb))) < 1e-5


def test_face_engine_detect_faces_shapes_bounds_and_sorting() -> None:
    faces = _load_face_fixture_images()
    engine = FaceEngine(RecognitionSettings(models_dir=str(REPO_ROOT / "models")))

    # Side-by-side two faces on a larger canvas -> dynamic setInputSize & sorting
    pair = np.hstack([faces[0], faces[3]])  # 256x512
    dets = engine.detect_faces(pair)
    assert len(dets) == 2
    assert dets[0].score >= dets[1].score
    for det in dets:
        x1, y1, x2, y2 = det.bbox
        assert 0 <= x1 < x2 <= pair.shape[1]
        assert 0 <= y1 < y2 <= pair.shape[0]
        assert len(det.landmarks) == 5

    # Grayscale 2D, BGRA 4-channel, and non-contiguous flipped image
    gray = cv2.cvtColor(faces[0], cv2.COLOR_BGR2GRAY)
    bgra = cv2.cvtColor(faces[0], cv2.COLOR_BGR2BGRA)
    non_contig = faces[0][:, ::-1, :]
    assert len(engine.detect_faces(gray)) == 1
    assert len(engine.detect_faces(bgra)) == 1
    assert len(engine.detect_faces(non_contig)) == 1

    # Blank image -> empty list; extract_embedding raises ValueError
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert engine.detect_faces(blank) == []
    with pytest.raises(ValueError):
        engine.extract_embedding(blank)


def test_face_engine_enroll_images_unicode_and_skips(tmp_path: Path) -> None:
    faces = _load_face_fixture_images()
    engine = FaceEngine(RecognitionSettings(models_dir=str(REPO_ROOT / "models")))

    p1 = _write_png_unicode(tmp_path / "O'zbek_Shamsiddin_ғқҳ.png", faces[0])
    p2 = _write_png_unicode(tmp_path / "pose_2.png", faces[1])
    p_blank = _write_png_unicode(
        tmp_path / "blank_no_face.png", np.full((128, 128, 3), 200, dtype=np.uint8)
    )
    p_corrupt = tmp_path / "corrupt.png"
    p_corrupt.write_bytes(b"not-a-png")
    p_missing = tmp_path / "does_not_exist.png"

    embeddings, skipped = engine.enroll_images([p1, p2, p_blank, p_corrupt, p_missing])
    assert len(embeddings) == 2
    assert all(e.shape == (128,) and e.dtype == np.float32 for e in embeddings)
    assert set(skipped) == {str(p_blank), str(p_corrupt), str(p_missing)}


def test_face_engine_matching_cosine_l2_and_calibrated_probability(tmp_path: Path) -> None:
    faces = _load_face_fixture_images()
    models_dir = str(REPO_ROOT / "models")
    cos_engine = FaceEngine(
        RecognitionSettings(models_dir=models_dir, recognition_metric="cosine")
    )

    # Indices: [0,1,2]=Subject A, [3,4,5]=Subject B, [6,7]=Subject C
    emb_a, skipped_a = cos_engine.enroll_images(
        [
            _write_png_unicode(tmp_path / "a0.png", faces[0]),
            _write_png_unicode(tmp_path / "a1.png", faces[1]),
        ]
    )
    emb_b, skipped_b = cos_engine.enroll_images(
        [
            _write_png_unicode(tmp_path / "b0.png", faces[3]),
            _write_png_unicode(tmp_path / "b1.png", faces[4]),
        ]
    )
    assert not skipped_a and not skipped_b

    db_path = tmp_path / "face_db_sface.npy"
    db = {
        "SubjectA": {
            "name": "SubjectA",
            "surname": "One",
            "father_name": "",
            "faculty": "IT",
            "direction": "SE",
            "group": "G1",
            "encodings": emb_a,
            "model_type": SFACE_MODEL_TYPE,
        },
        "SubjectB": {
            "name": "SubjectB",
            "surname": "Two",
            "father_name": "",
            "faculty": "IT",
            "direction": "SE",
            "group": "G2",
            "encodings": emb_b,
            "model_type": SFACE_MODEL_TYPE,
        },
    }
    FaceDatabaseStore.save(db_path, db)
    loaded_db = FaceDatabaseStore.load(db_path)

    # Empty DB
    q_a2 = cos_engine.extract_embedding(faces[2])
    empty_res = cos_engine.match_embedding(q_a2, {})
    assert empty_res.is_match is False
    assert empty_res.matched_key is None
    assert empty_res.display_name == "Nomalum"

    # Same-person match (cosine)
    res_a = cos_engine.match_embedding(q_a2, loaded_db)
    assert res_a.is_match is True
    assert res_a.matched_key == "SubjectA"
    assert res_a.display_name == "SubjectA One"
    assert res_a.raw_score >= 0.363
    assert 0.5 <= res_a.probability <= 1.0

    # Unseen stranger (Subject C)
    q_c0 = cos_engine.extract_embedding(faces[6])
    res_c = cos_engine.match_embedding(q_c0, loaded_db)
    assert res_c.is_match is False
    assert res_c.matched_key is None
    assert res_c.display_name == "Nomalum"
    assert res_c.raw_score < 0.363
    assert 0.0 <= res_c.probability < 0.5

    # L2 metric matching
    l2_engine = FaceEngine(
        RecognitionSettings(models_dir=models_dir, recognition_metric="l2")
    )
    res_a_l2 = l2_engine.match_embedding(q_a2, loaded_db)
    assert res_a_l2.is_match is True
    assert res_a_l2.matched_key == "SubjectA"
    assert res_a_l2.distance <= 1.128
    assert 0.5 <= res_a_l2.probability <= 1.0

    res_c_l2 = l2_engine.match_embedding(q_c0, loaded_db)
    assert res_c_l2.is_match is False
    assert 0.0 <= res_c_l2.probability < 0.5

    # Probability threshold controls is_match cleanly
    strict_engine = FaceEngine(
        RecognitionSettings(
            models_dir=models_dir,
            recognition_metric="cosine",
            probability_threshold=0.999,
        )
    )
    res_strict = strict_engine.match_embedding(q_a2, loaded_db)
    assert res_strict.is_match is False

    # Legacy DB raises LegacyDatabaseError in match_embedding too
    legacy_db = FaceDatabaseStore.load(REPO_ROOT / "face_database.npy", allow_legacy=True)
    with pytest.raises(LegacyDatabaseError):
        cos_engine.match_embedding(q_a2, legacy_db)


# ---------------------------------------------------------------------------
# Iteration 2 Regression Tests (Challenger & Reviewer Findings)
# ---------------------------------------------------------------------------


def test_face_engine_ensure_bgr_non_uint8_grayscale_bgra_and_non_finite() -> None:
    faces = _load_face_fixture_images()
    engine = FaceEngine(RecognitionSettings(models_dir=str(REPO_ROOT / "models")))

    gray_u8 = cv2.cvtColor(faces[0], cv2.COLOR_BGR2GRAY)
    bgra_u8 = cv2.cvtColor(faces[0], cv2.COLOR_BGR2BGRA)

    for dtype in (np.float64, np.float32, np.int32, np.uint16):
        assert len(engine.detect_faces(gray_u8.astype(dtype))) == 1
        assert len(engine.detect_faces(bgra_u8.astype(dtype))) == 1

    nan_gray = gray_u8.astype(np.float64)
    nan_gray[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        engine.detect_faces(nan_gray)

    inf_bgra = bgra_u8.astype(np.float32)
    inf_bgra[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        engine.detect_faces(inf_bgra)


def test_threshold_and_probability_calibration_boundaries() -> None:
    models_dir = str(REPO_ROOT / "models")
    v = np.eye(1, 128, dtype=np.float32).ravel()
    db = {"A": {"name": "A", "encodings": [v], "model_type": SFACE_MODEL_TYPE}}

    cos1_engine = FaceEngine(
        RecognitionSettings(
            models_dir=models_dir,
            recognition_metric="cosine",
            cosine_threshold=1.0,
            probability_threshold=0.99,
        )
    )
    exact_res = cos1_engine.match_embedding(v, db)
    assert exact_res.is_match is True
    assert exact_res.probability == pytest.approx(1.0)

    # l2_threshold must be strictly in (0, 2) for unit-normalized SFace embeddings
    defaults = AppSettings()
    for bad_l2 in (0.0, -0.5, 2.0, 3.0):
        bad_cfg = AppSettings(
            recognition=replace(defaults.recognition, l2_threshold=bad_l2)
        )
        assert validate_app_settings(bad_cfg)

    valid_cfg = AppSettings(
        recognition=replace(defaults.recognition, l2_threshold=1.99)
    )
    assert validate_app_settings(valid_cfg) == []


def test_face_engine_rejects_non_finite_query_and_invalid_raw_row() -> None:
    faces = _load_face_fixture_images()
    engine = FaceEngine(RecognitionSettings(models_dir=str(REPO_ROOT / "models")))
    v = np.eye(1, 128, dtype=np.float32).ravel()
    db = {"A": {"name": "A", "encodings": [v], "model_type": SFACE_MODEL_TYPE}}

    for bad_val in (np.nan, np.inf, -np.inf):
        q = v.copy()
        q[0] = bad_val
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="NaN or Inf"):
                engine.match_embedding(q, db)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    bad_shape_face = DetectedFace(
        bbox=(0, 0, 10, 10),
        landmarks=((1.0, 1.0),) * 5,
        score=0.9,
        raw_row=np.zeros((5,), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="shape \\(15,\\)"):
        engine.extract_embedding(faces[0], face=bad_shape_face)

    bad_2d_face = DetectedFace(
        bbox=(0, 0, 10, 10),
        landmarks=((1.0, 1.0),) * 5,
        score=0.9,
        raw_row=np.zeros((1, 15), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="shape \\(15,\\)"):
        engine.extract_embedding(faces[0], face=bad_2d_face)

    nan_row = np.zeros((15,), dtype=np.float32)
    nan_row[0] = np.nan
    nan_face = DetectedFace(
        bbox=(0, 0, 10, 10),
        landmarks=((1.0, 1.0),) * 5,
        score=0.9,
        raw_row=nan_row,
    )
    with pytest.raises(ValueError, match="shape \\(15,\\)"):
        engine.extract_embedding(faces[0], face=nan_face)


def test_face_engine_thread_safe_concurrent_detection_and_extraction() -> None:
    faces = _load_face_fixture_images()
    engine = FaceEngine(RecognitionSettings(models_dir=str(REPO_ROOT / "models")))

    img_small = faces[0]  # 256x256
    img_wide = np.hstack([faces[0], faces[3]])  # 256x512
    img_tall = np.vstack([faces[1], faces[4]])  # 512x256

    def _worker(idx: int) -> tuple[int, tuple[int, ...]]:
        img = (img_small, img_wide, img_tall)[idx % 3]
        dets = engine.detect_faces(img)
        emb = engine.extract_embedding(img, dets[0])
        return len(dets), emb.shape

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(12)))

    for idx, (det_count, emb_shape) in enumerate(results):
        expected_dets = 1 if idx % 3 == 0 else 2
        assert det_count == expected_dets
        assert emb_shape == (128,)


def test_contacts_delete_strip_and_unified_email_validation(tmp_path: Path) -> None:
    store = ContactsStore(tmp_path / "contacts.json")
    store.add_or_update("  Prof: Space  ", "space@univ.uz")
    assert "Prof: Space" in store.load()

    remaining = store.delete("  Prof: Space  ")
    assert remaining == {}

    with pytest.raises(ValueError):
        store.delete("   ")
    with pytest.raises(KeyError):
        store.delete("  Prof: Space  ")

    # Unified email validation across SmtpSettings and ContactsStore
    for bad_email in ("a@b.c", "bad-email", "user@domain"):
        smtp_errs = validate_smtp_settings(
            SmtpSettings(
                email=bad_email,
                smtp_server="smtp.univ.uz",
                password="pw",
            )
        )
        assert smtp_errs
        with pytest.raises(ValueError):
            ContactsStore.validate_email(bad_email)

    for good_email in ("a@b.cd", "bot@localhost.localdomain", "prof.x+1@univ.uz"):
        assert (
            validate_smtp_settings(
                SmtpSettings(
                    email=good_email,
                    smtp_server="smtp.univ.uz",
                    password="pw",
                )
            )
            == []
        )
        assert ContactsStore.validate_email(good_email) == good_email


def test_face_database_tuple_encodings_and_strict_atomic_json(tmp_path: Path) -> None:
    v = np.ones(128, dtype=np.float32) / np.float32(np.sqrt(128.0))
    tuple_db = {
        "A": {
            "name": "A",
            "encodings": (v,),
            "model_type": SFACE_MODEL_TYPE,
        }
    }
    assert FaceDatabaseStore.is_legacy_dlib_db(tuple_db) is False

    db_path = tmp_path / "tuple_db.npy"
    FaceDatabaseStore.save(db_path, tuple_db)
    loaded = FaceDatabaseStore.load(db_path)
    assert loaded["A"]["encodings"][0].shape == (128,)

    json_path = tmp_path / "strict.json"
    with pytest.raises(ValueError):
        atomic_write_json(json_path, {"bad": float("nan")})
    with pytest.raises(ValueError):
        save_smtp_settings(
            json_path,
            SmtpSettings(timeout_seconds=float("nan")),
            validate=False,
        )
    assert not json_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# Iteration 3 Regression Tests (Challenger r2 Findings)
# ---------------------------------------------------------------------------


def test_contacts_store_save_load_strip_collision_and_delete(tmp_path: Path) -> None:
    contacts_path = tmp_path / "contacts.json"
    store = ContactsStore(contacts_path)

    # save() normalizes whitespace-padded keys so load() and delete() stay consistent
    store.save({"  Spaced Key  ": {"email": "s@u.uz"}})
    loaded = store.load()
    assert loaded == {"Spaced Key": {"email": "s@u.uz"}}
    assert store.delete("  Spaced Key  ") == {}
    assert store.load() == {}

    # Hand-edited JSON on disk with whitespace-padded keys is also normalized & deletable
    contacts_path.write_text(
        json.dumps({"  Hand Edited  ": {"email": "h@u.uz"}}),
        encoding="utf-8",
    )
    assert store.load() == {"Hand Edited": {"email": "h@u.uz"}}
    assert store.delete("Hand Edited") == {}

    # Colliding keys after strip must fail explicitly rather than silently overwrite
    with pytest.raises(ValueError, match="Duplicate contact name"):
        store.save(
            {
                "Alice": {"email": "a1@u.uz"},
                "  Alice  ": {"email": "a2@u.uz"},
            }
        )

    contacts_path.write_text(
        json.dumps(
            {
                "Alice": {"email": "a1@u.uz"},
                "Alice ": {"email": "a2@u.uz"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate contact name"):
        store.load()


def test_face_engine_cosine_threshold_one_float32_self_matches() -> None:
    engine = FaceEngine(
        RecognitionSettings(
            models_dir=str(REPO_ROOT / "models"),
            recognition_metric="cosine",
            cosine_threshold=1.0,
            probability_threshold=0.5,
        )
    )
    rng = np.random.default_rng(123)
    for _ in range(1000):
        raw = rng.normal(size=128).astype(np.float32)
        normed = (raw / np.linalg.norm(raw)).astype(np.float32)
        db = {"A": {"name": "A", "encodings": [normed], "model_type": SFACE_MODEL_TYPE}}
        res = engine.match_embedding(raw, db)
        assert res.is_match is True
        assert res.matched_key == "A"
        assert res.probability == pytest.approx(1.0)

    # Distinct vector still fails at cosine_threshold=1.0
    v1 = np.eye(1, 128, dtype=np.float32).ravel()
    v2 = np.roll(v1, 1)
    mismatch = engine.match_embedding(
        v2, {"A": {"name": "A", "encodings": [v1], "model_type": SFACE_MODEL_TYPE}}
    )
    assert mismatch.is_match is False
    assert mismatch.matched_key is None


def test_face_engine_ensure_bgr_rejects_complex_dtypes_without_warnings() -> None:
    engine = FaceEngine(RecognitionSettings(models_dir=str(REPO_ROOT / "models")))
    for dtype in (np.complex64, np.complex128):
        for fill_val in (np.nan + 0j, 1.0 + 2.0j):
            arr = np.full((32, 32, 3), fill_val, dtype=dtype)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with pytest.raises(ValueError, match="Unsupported image dtype"):
                    FaceEngine._ensure_bgr(arr)
                with pytest.raises(ValueError, match="Unsupported image dtype"):
                    engine.detect_faces(arr)
            assert caught == []
