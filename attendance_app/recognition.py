"""YuNet face detection and SFace ONNX/OpenCV face recognition engine."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
import math
import os
from pathlib import Path
import threading
from typing import Any
import urllib.error
import urllib.request

import cv2
import numpy as np

from attendance_app.config import RecognitionSettings
from attendance_app.storage import FaceDatabaseStore, LegacyDatabaseError

logger = logging.getLogger(__name__)

YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"

KNOWN_MODELS: dict[str, dict[str, Any]] = {
    YUNET_MODEL_FILENAME: {
        "urls": (
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ),
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "kind": "detector",
    },
    SFACE_MODEL_FILENAME: {
        "urls": (
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        ),
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "kind": "recognizer",
    },
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _verify_opencv_model(path: Path, kind: str, settings: RecognitionSettings) -> None:
    if kind == "detector":
        cv2.FaceDetectorYN.create(
            str(path),
            "",
            (settings.face_input_width, settings.face_input_height),
            settings.detector_score_threshold,
            settings.detector_nms_threshold,
            settings.detector_top_k,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )
    elif kind == "recognizer":
        cv2.FaceRecognizerSF.create(
            str(path),
            "",
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind!r}")


def _is_valid_model_file(
    path: Path,
    expected_sha256: str | None,
    kind: str,
    settings: RecognitionSettings,
) -> bool:
    if not path.is_file():
        return False
    try:
        if path.stat().st_size <= 0:
            return False
        if expected_sha256 is not None and _sha256_file(path) != expected_sha256:
            return False
        _verify_opencv_model(path, kind, settings)
        return True
    except Exception:
        return False


def _download_with_retries(
    target: Path,
    urls: tuple[str, ...],
    expected_sha256: str | None,
    kind: str,
    settings: RecognitionSettings,
    timeout_sec: float,
    retries: int,
) -> None:
    part_path = target.with_name(target.name + ".part")
    last_exc: Exception | None = None

    for url in urls:
        for attempt in range(max(0, retries) + 1):
            try:
                if part_path.exists():
                    part_path.unlink()
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "AttendanceApp/2.0"},
                )
                digest = hashlib.sha256()
                total_bytes = 0
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    with part_path.open("wb") as out_fh:
                        while True:
                            chunk = resp.read(65536)
                            if not chunk:
                                break
                            out_fh.write(chunk)
                            digest.update(chunk)
                            total_bytes += len(chunk)
                        out_fh.flush()
                        os.fsync(out_fh.fileno())

                if total_bytes <= 0:
                    raise RuntimeError(f"Downloaded empty file from {url}.")
                if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                    raise RuntimeError(
                        f"SHA-256 mismatch for {target.name} from {url}: "
                        f"expected {expected_sha256}, got {digest.hexdigest()}."
                    )

                os.replace(part_path, target)
                try:
                    _verify_opencv_model(target, kind, settings)
                except Exception as exc:
                    if target.exists():
                        try:
                            target.unlink()
                        except OSError:
                            pass
                    raise RuntimeError(
                        f"Downloaded model {target.name} failed OpenCV verification: {exc}"
                    ) from exc
                return
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Model download attempt %d failed for %s (%s): %s",
                    attempt + 1,
                    target.name,
                    url,
                    exc,
                )
            finally:
                if part_path.exists():
                    try:
                        part_path.unlink()
                    except OSError:
                        pass

    raise RuntimeError(
        f"Failed to obtain valid model {target.name} after retries: {last_exc}"
    )


def ensure_models(
    settings: RecognitionSettings,
    timeout_sec: float = 30.0,
    retries: int = 2,
) -> tuple[Path, Path]:
    """Ensure YuNet and SFace ONNX models exist locally and pass verification."""
    models_dir = Path(settings.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    resolved: list[Path] = []
    for filename, kind in (
        (settings.yunet_model_file, "detector"),
        (settings.sface_model_file, "recognizer"),
    ):
        target = models_dir / filename
        spec = KNOWN_MODELS.get(filename)
        expected_sha256 = spec["sha256"] if spec is not None else None

        if _is_valid_model_file(target, expected_sha256, kind, settings):
            resolved.append(target)
            continue

        if spec is None:
            raise RuntimeError(
                f"Custom model {target} is missing or failed OpenCV load validation."
            )

        _download_with_retries(
            target=target,
            urls=spec["urls"],
            expected_sha256=expected_sha256,
            kind=kind,
            settings=settings,
            timeout_sec=timeout_sec,
            retries=retries,
        )
        resolved.append(target)

    return resolved[0], resolved[1]


@dataclass(frozen=True)
class DetectedFace:
    """Detected face bounding box, 5 landmarks, confidence score, and raw YuNet row."""

    bbox: tuple[int, int, int, int]
    landmarks: tuple[tuple[float, float], ...]
    score: float
    raw_row: np.ndarray


@dataclass(frozen=True)
class MatchResult:
    """Result of matching a query face embedding against a student database."""

    matched_key: str | None
    display_name: str
    is_match: bool
    probability: float
    distance: float
    raw_score: float


def _probe_ort_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return []


def _probe_cv_cuda_devices() -> int:
    try:
        if hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
            return int(cv2.cuda.getCudaEnabledDeviceCount())
    except Exception:
        return 0
    return 0


class FaceEngine:
    """YuNet + SFace face detection, alignment, embedding extraction, and matching."""

    def __init__(
        self,
        settings: RecognitionSettings | None = None,
        requested_backend: str | None = None,
    ) -> None:
        self.settings = settings or RecognitionSettings()
        req = self.settings.backend_mode if requested_backend is None else requested_backend
        if req not in ("cpu", "cuda"):
            raise ValueError(
                f"requested_backend must be 'cpu' or 'cuda', got {req!r}."
            )
        self.requested_backend: str = req

        yunet_path, sface_path = ensure_models(self.settings)
        self.yunet_model_path = yunet_path
        self.sface_model_path = sface_path

        self._input_size: tuple[int, int] = (
            int(self.settings.face_input_width),
            int(self.settings.face_input_height),
        )
        self._detector = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            self._input_size,
            float(self.settings.detector_score_threshold),
            float(self.settings.detector_nms_threshold),
            int(self.settings.detector_top_k),
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(
            str(sface_path),
            "",
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

        ort_providers = _probe_ort_providers()
        cv_cuda_count = _probe_cv_cuda_devices()
        self.cuda_available: bool = ("CUDAExecutionProvider" in ort_providers) or (
            cv_cuda_count > 0
        )

        self._ort_session: Any = None
        self._ort_input_name: str | None = None
        self.active_backend: str = "cpu"
        self.fallback_reason: str | None = None
        self._lock = threading.RLock()

        self._init_ort_session(sface_path, ort_providers)

    def _init_ort_session(self, sface_path: Path, ort_providers: list[str]) -> None:
        try:
            import onnxruntime as ort
        except Exception as exc:
            if self.requested_backend == "cuda":
                self.fallback_reason = (
                    f"onnxruntime unavailable ({exc}); using OpenCV CPU fallback."
                )
            return

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3

        if self.requested_backend == "cuda":
            if "CUDAExecutionProvider" in ort_providers:
                try:
                    sess = ort.InferenceSession(
                        str(sface_path),
                        sess_options=sess_options,
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    self._ort_session = sess
                    self._ort_input_name = sess.get_inputs()[0].name
                    if "CUDAExecutionProvider" in sess.get_providers():
                        self.active_backend = "cuda"
                        self.fallback_reason = None
                    else:
                        self.active_backend = "cpu"
                        self.fallback_reason = (
                            "CUDAExecutionProvider was not activated; fell back to CPUExecutionProvider."
                        )
                    return
                except Exception as exc:
                    self.active_backend = "cpu"
                    self.fallback_reason = (
                        f"Failed to initialize CUDAExecutionProvider ({exc}); "
                        "fell back to CPUExecutionProvider."
                    )
            else:
                self.active_backend = "cpu"
                self.fallback_reason = (
                    "CUDAExecutionProvider unavailable; fell back to CPUExecutionProvider."
                )

        try:
            sess = ort.InferenceSession(
                str(sface_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
            self._ort_session = sess
            self._ort_input_name = sess.get_inputs()[0].name
        except Exception as exc:
            logger.warning(
                "ORT CPU session initialization failed (%s); using OpenCV FaceRecognizerSF.",
                exc,
            )
            self._ort_session = None
            self._ort_input_name = None

    @staticmethod
    def _ensure_bgr(bgr_image: np.ndarray) -> np.ndarray:
        if bgr_image is None or not isinstance(bgr_image, np.ndarray):
            raise ValueError("Input image must be a non-empty numpy.ndarray.")
        if bgr_image.size == 0:
            raise ValueError("Input image must not be empty.")
        if bgr_image.ndim not in (2, 3):
            raise ValueError(
                f"Unsupported image shape {bgr_image.shape}; expected (H,W), (H,W,3), or (H,W,4)."
            )
        if bgr_image.ndim == 3 and bgr_image.shape[2] not in (3, 4):
            raise ValueError(
                f"Unsupported image shape {bgr_image.shape}; expected (H,W), (H,W,3), or (H,W,4)."
            )

        h, w = bgr_image.shape[:2]
        if h < 2 or w < 2:
            raise ValueError(f"Input image dimensions too small: {w}x{h}.")

        dt = bgr_image.dtype
        if not (
            np.issubdtype(dt, np.integer)
            or np.issubdtype(dt, np.floating)
            or dt == np.bool_
        ):
            raise ValueError(f"Unsupported image dtype: {bgr_image.dtype}.")
        if np.issubdtype(dt, np.floating) and not np.all(np.isfinite(bgr_image)):
            raise ValueError("Input image contains NaN or Inf values.")

        img = bgr_image
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        return np.ascontiguousarray(img, dtype=np.uint8)

    def detect_faces(self, bgr_image: np.ndarray) -> list[DetectedFace]:
        """Detect faces sorted by descending confidence score."""
        img = self._ensure_bgr(bgr_image)
        h, w = img.shape[:2]
        with self._lock:
            if (w, h) != self._input_size:
                self._detector.setInputSize((w, h))
                self._input_size = (w, h)

            _, raw_faces = self._detector.detect(img)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        rows = sorted(raw_faces, key=lambda r: float(r[14]), reverse=True)
        detected: list[DetectedFace] = []
        for row in rows:
            row_arr = np.asarray(row, dtype=np.float32).reshape(15)
            x, y, bw, bh = (
                float(row_arr[0]),
                float(row_arr[1]),
                float(row_arr[2]),
                float(row_arr[3]),
            )
            x1 = max(0, min(w, int(round(x))))
            y1 = max(0, min(h, int(round(y))))
            x2 = max(x1, min(w, int(round(x + bw))))
            y2 = max(y1, min(h, int(round(y + bh))))
            landmarks = tuple(
                (float(row_arr[idx]), float(row_arr[idx + 1]))
                for idx in range(4, 14, 2)
            )
            detected.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    landmarks=landmarks,
                    score=float(row_arr[14]),
                    raw_row=row_arr,
                )
            )
        return detected

    def extract_embedding(
        self,
        bgr_image: np.ndarray,
        face: DetectedFace | None = None,
    ) -> np.ndarray:
        """Return an L2-normalized (128,) float32 SFace embedding for *face*."""
        img = self._ensure_bgr(bgr_image)
        validated_row: np.ndarray | None = None
        if face is not None:
            if not isinstance(face, DetectedFace):
                raise ValueError("face must be a DetectedFace instance or None.")
            try:
                raw_row = np.asarray(face.raw_row, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"face.raw_row must be a finite 1D array of shape (15,): {exc}"
                ) from exc
            if (
                raw_row.ndim != 1
                or raw_row.shape != (15,)
                or not np.all(np.isfinite(raw_row))
            ):
                raise ValueError(
                    f"face.raw_row must be a finite 1D array of shape (15,), got shape {raw_row.shape}."
                )
            validated_row = raw_row

        with self._lock:
            if validated_row is None:
                faces = self.detect_faces(img)
                if not faces:
                    raise ValueError("No face detected in image.")
                validated_row = np.asarray(faces[0].raw_row, dtype=np.float32)

            aligned = self._recognizer.alignCrop(img, validated_row)

            if self._ort_session is not None and self._ort_input_name is not None:
                blob = np.transpose(aligned[:, :, ::-1].astype(np.float32), (2, 0, 1))[
                    None, ...
                ]
                raw_feat = self._ort_session.run(None, {self._ort_input_name: blob})[0]
            else:
                raw_feat = self._recognizer.feature(aligned)

        vec = np.asarray(raw_feat, dtype=np.float32).reshape(-1)
        if vec.shape != (128,):
            raise ValueError(f"Expected (128,) SFace feature vector, got {vec.shape}.")
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            raise ValueError("Extracted face embedding has zero norm.")
        return (vec / norm).astype(np.float32)

    def enroll_images(
        self,
        image_paths: list[str | Path],
    ) -> tuple[list[np.ndarray], list[str]]:
        """Load images (Windows Unicode-safe) and extract embeddings, returning skipped paths."""
        embeddings: list[np.ndarray] = []
        skipped: list[str] = []

        for item in image_paths:
            path_str = str(item)
            try:
                buf = np.fromfile(path_str, dtype=np.uint8)
                if buf.size == 0:
                    skipped.append(path_str)
                    continue
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is None:
                    skipped.append(path_str)
                    continue
                emb = self.extract_embedding(img)
                embeddings.append(emb)
            except Exception:
                skipped.append(path_str)

        return embeddings, skipped

    def _calibrate_probability(self, cos_score: float, l2_dist: float) -> float:
        if self.settings.recognition_metric == "cosine":
            t = float(self.settings.cosine_threshold)
            if cos_score <= 0.0:
                return 0.0
            if t >= 1.0 - 1e-9 and cos_score >= t - 1e-6:
                return 1.0
            if cos_score < t:
                prob = 0.5 * (cos_score / max(1e-6, t))
            else:
                prob = 0.5 + 0.5 * ((cos_score - t) / max(1e-6, 1.0 - t))
            return float(max(0.0, min(1.0, prob)))

        t = float(self.settings.l2_threshold)
        if l2_dist <= t:
            prob = 1.0 - 0.5 * (max(0.0, l2_dist) / max(1e-6, t))
        else:
            prob = 0.5 * max(0.0, (2.0 - l2_dist) / max(1e-6, 2.0 - t))
        return float(max(0.0, min(1.0, prob)))

    def match_embedding(
        self,
        embedding: np.ndarray,
        database: dict[str, Any],
    ) -> MatchResult:
        """Match an L2-normalized embedding against *database* using calibrated thresholds."""
        if FaceDatabaseStore.is_legacy_dlib_db(database):
            raise LegacyDatabaseError(
                "Eski dlib/CUDA yuz bazasi aniqlandi (model_type='sface_2021dec' emas). "
                "O'quvchilarni qayta ro'yxatdan o'tkazing."
            )

        try:
            q = np.asarray(embedding, dtype=np.float32).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Query embedding must be a numeric (128,) array: {exc}"
            ) from exc
        if q.shape != (128,):
            raise ValueError(f"Query embedding must have shape (128,), got {q.shape}.")
        if not np.all(np.isfinite(q)):
            raise ValueError("Query embedding contains NaN or Inf.")
        q_norm_val = float(np.linalg.norm(q))
        if not math.isfinite(q_norm_val) or q_norm_val <= 1e-12:
            raise ValueError("Query embedding has zero norm.")
        q_norm = q / q_norm_val

        if not database:
            return MatchResult(
                matched_key=None,
                display_name="Nomalum",
                is_match=False,
                probability=0.0,
                distance=float("inf"),
                raw_score=0.0,
            )

        metric = self.settings.recognition_metric
        best_key: str | None = None
        best_record: dict[str, Any] | None = None
        best_cos = -1.0
        best_l2 = float("inf")

        for key, record in database.items():
            if not isinstance(record, dict):
                continue
            encodings = record.get("encodings")
            if not encodings:
                continue

            student_best_cos = -1.0
            student_best_l2 = float("inf")
            has_valid_enc = False

            for enc in encodings:
                arr = np.asarray(enc, dtype=np.float32).reshape(-1)
                if arr.shape != (128,) or not np.all(np.isfinite(arr)):
                    continue
                e_norm_val = float(np.linalg.norm(arr))
                if not math.isfinite(e_norm_val) or e_norm_val <= 1e-12:
                    continue
                e_norm = arr / e_norm_val
                cos = float(np.clip(float(np.dot(q_norm, e_norm)), -1.0, 1.0))
                l2 = float(np.linalg.norm(q_norm - e_norm))
                has_valid_enc = True

                if metric == "cosine":
                    if cos > student_best_cos:
                        student_best_cos = cos
                        student_best_l2 = l2
                else:
                    if l2 < student_best_l2:
                        student_best_l2 = l2
                        student_best_cos = cos

            if not has_valid_enc:
                continue

            is_better = (
                student_best_cos > best_cos
                if metric == "cosine"
                else student_best_l2 < best_l2
            )
            if best_key is None or is_better:
                best_key = key
                best_record = record
                best_cos = student_best_cos
                best_l2 = student_best_l2

        if best_key is None or best_record is None:
            return MatchResult(
                matched_key=None,
                display_name="Nomalum",
                is_match=False,
                probability=0.0,
                distance=float("inf"),
                raw_score=0.0,
            )

        probability = self._calibrate_probability(best_cos, best_l2)
        if metric == "cosine":
            t = float(self.settings.cosine_threshold)
            threshold_ok = best_cos >= (t - 1e-6 if t >= 1.0 - 1e-9 else t)
        else:
            threshold_ok = best_l2 <= float(self.settings.l2_threshold)
        is_match = threshold_ok and (
            probability >= float(self.settings.probability_threshold)
        )

        if not is_match:
            return MatchResult(
                matched_key=None,
                display_name="Nomalum",
                is_match=False,
                probability=probability,
                distance=best_l2,
                raw_score=best_cos,
            )

        name = str(best_record.get("name", best_key)).strip()
        surname = str(best_record.get("surname", "")).strip()
        display_name = f"{name} {surname}".strip() if surname else name
        return MatchResult(
            matched_key=best_key,
            display_name=display_name or str(best_key),
            is_match=True,
            probability=probability,
            distance=best_l2,
            raw_score=best_cos,
        )
