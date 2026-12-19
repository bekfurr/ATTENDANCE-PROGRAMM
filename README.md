# ATTENDANCE-PROGRAMM

**Student Face-Recognition Attendance System (YuNet + SFace ONNX)**

A modernized Uzbek-language Tkinter desktop application for student attendance tracking using OpenCV YuNet face detection and SFace 128-D face recognition (`onnxruntime` CPU or CUDA with automatic CPU fallback), Excel + Binomial statistical reporting, pairwise similarity analysis, and in-app SMTP & system configuration.

## Key Features

* **Zero-Compiler Python 3.14+ Stack**: Uses `opencv-python`, `onnxruntime`, `numpy`, `pandas`, `openpyxl`, `matplotlib`, and `scipy` with locally cached YuNet & SFace ONNX models (`models/`).
* **Dual Entrypoints**:
  * `face.py` — CPU execution mode (`BACKEND_MODE = "cpu"`).
  * `face_CUDA.py` — CUDA execution mode (`BACKEND_MODE = "cuda"`) with clean automatic fallback to CPU when CUDA hardware/providers are unavailable.
* **Thread-Safe Tkinter UI (`attendance_app/ui.py`)**: Background camera, schedule polling, and SMTP workers marshal all updates onto the main Tk thread via `queue.Queue` and `root.after()`.
* **In-App SMTP Configuration (`SMTP Sozlamalari`)**: Edit, validate, test connection, and persist SMTP host, port, email, masked password (with show/hide toggle), security mode (`starttls`, `ssl`, `none`), timeout, templates, and auto-send toggle without manual JSON edits.
* **In-App Stock Parameters (`Tizim Sozlamalari`)**: Categorized 5-tab configuration UI (`Recognition`, `Camera`, `Schedule`, `Paths`, `Reporting/UI`) with strict validation, live runtime application, persistence (`app_settings.json`), reload, and reset-to-defaults.
* **Automated Attendance, Reporting & Contacts**:
  * Manual (time or timer presets) and 7-day scrollable schedule modes with interruptible waits and off-day (`00:00`) support.
  * 3-sheet `.xlsx` reports (`Davomat`, `Ehtimollik Tahlili` with embedded `LineChart`, and `ChartData`) plus OO Matplotlib distribution charts.
  * Pairwise student similarity analysis (`O'xshashlik Tahlili`) across both CPU and CUDA entrypoints.
  * Colon-safe UTF-8 contact management (`contacts.json`).

> **Note on Legacy Databases**: Existing `dlib` `face_database.npy` files (without `model_type="sface_2021dec"`) are detected safely with a warning; re-enroll students using **Ro'yxatdan o'tkazish (Baza)** to generate SFace embeddings.

## Installation (Python 3.14+)

1. Clone the repository:

   ```bash
   git clone https://github.com/bekfurr/ATTENDANCE-PROGRAMM.git
   cd ATTENDANCE-PROGRAMM
   ```

2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

* Run in CPU mode:

  ```bash
  python face.py
  ```

* Run in CUDA mode (automatically falls back to CPU if CUDA is unavailable):

  ```bash
  python face_CUDA.py
  ```

## Project Structure

* `face.py` — CPU entrypoint (`BACKEND_MODE = "cpu"`, `create_app()`, `main()`).
* `face_CUDA.py` — CUDA entrypoint (`BACKEND_MODE = "cuda"`, `create_app()`, `main()`).
* `attendance_app/` — Modular core package:
  * `config.py` — `AppSettings` & `SmtpSettings` dataclasses, validation, atomic JSON persistence.
  * `storage.py` — UTF-8 `ContactsStore`, `ScheduleStore`, and `FaceDatabaseStore`.
  * `recognition.py` — YuNet + SFace `FaceEngine` (CPU & CUDA-with-fallback).
  * `attendance.py` — `AttendanceSession`, `ScheduleEvaluator`, and `CameraSessionController`.
  * `reporting.py` — 3-sheet Excel + `LineChart`, Binomial PMF, OO Matplotlib figures, pairwise similarity.
  * `mailer.py` — Validated SMTP delivery (`starttls`, `ssl`, `none`, async).
  * `ui.py` — Thread-safe `AttendanceApp` Tkinter UI.
* `models/` — Locally cached ONNX models (`face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`).
* `smtp_settings.json` — Sanitized default SMTP configuration (configure credentials in-app via **SMTP Sozlamalari**).
* `contacts.json` — Saved email contacts.
* `s.json` — Weekly class schedule.
* `requirements.txt` — Python dependency manifest.

## Testing

Run unit & integration tests:

```bash
python -m pytest -v tests/unit
```

Run end-to-end tests:

```bash
python -m pytest -v tests/e2e
```

## License

This project is licensed under the [Apache-2.0 License](https://github.com/bekfurr/ATTENDANCE-PROGRAMM/blob/main/LICENSE).
