# Architecture Overview

`glasses-csi-reader` is the hardware capture, parsing, preprocessing, and dataset-export pipeline for the **silkroad** Wi-Fi CSI fall-detection system.

## End-to-End Data Flow

```text
+-----------------------------------------------------------------------------+
|  1. Hardware Capture (ESP32-S3 DevKit N16R8, Espressif esp-csi)             |
|     Board A (csi_send) ~~~ Wi-Fi ~~~> Board B (csi_recv, LLTF only, WARN)   |
|     UART0 @ 921600 baud -> CSI_DATA lines (24 fields + 64 LLTF I/Q tones)   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  2. esp32_stream/  (Capture, Parsing, Viewing, Dataset Export)              |
|     - reader.py : CSIReader (serial) / CSIReplay (log replay) + stats       |
|     - parser.py : parse_csi_line, subcarrier_mask (52 active / 12 null)     |
|     - viewer.py : live/replay heatmap, amplitude, RSSI, motion energy       |
|     - record.py : writes raw HDF5 -> CSI_amps (52, T), timestamps (us)      |
|     - export.py : resamples to 100 Hz, pads 12 nulls -> (64, 500, 1) clips  |
|                   in CSI-Bench layout + metadata/ + splits/                 |
+--------------------+---------------------------------+----------------------+
                     |                                 |
         Preview /   |                                 |  Live stream /
         offline H5  |                                 |  exported clips
                     v                                 v
+-----------------------------------+   +-------------------------------------+
|  3. preprocessing/                |   |  4. inference/ (feature/ml-integ.)  |
|     - io.py (load_csi_amplitudes) |   |     - Rolling/progressive z-score   |
|     - resample.py (uniform grid)  |   |     - Windows (1, 64, 30), stride 5 |
|     - median_filter.py (time med) |   |     - FallDetector &                |
|     - transforms.py (dB, traces)  |   |       StreamingFallTracker          |
|     - plotting.py (before/after)  |   +------------------+------------------+
|     Entry point: main.py          |                      |
+-----------------------------------+                      v JSONL events
                                        +-------------------------------------+
                                        |  5. alerts/ (if present)            |
                                        |     - AlertDispatcher (console,     |
                                        |       sound, JSONL, webhook, TG)    |
                                        |     - Cooldown & offline watchdog   |
                                        +-------------------------------------+

Cross-cutting: tools/
  - capture_log.py : raw UART log capture helper
  - repo_guard.py / repo_guard_allow.txt / install_hooks.{ps1,sh} : leak guard
```

## Module Descriptions

### `esp32_stream/`
- **`parser.py`**: Parses Espressif `CSI_DATA` lines (24 metadata fields plus `(imag, real)` pairs) into complex CSI and amplitudes, and exposes `subcarrier_mask` and null-tone indices (`0-5`, `32`, `59-63` for 64-tone LLTF).
- **`reader.py`**: Provides threaded `CSIReader` (live `pyserial` input with large Windows RX buffer) and `CSIReplay` (paced log replay), tracking packet rate, estimated missing sequence IDs, queue drops, and malformed/unsupported lines.
- **`record.py`**: Incrementally writes valid frames to HDF5 with `CSI_amps` `(52, T)`, relative `timestamps` (microseconds), `rssi`, `channel`, `sequence_id`, and `noise_floor` without altering original timestamps.
- **`viewer.py`**: Real-time or headless-snapshot visualization of the CSI heatmap (20 ms bins), single-subcarrier amplitude trace, RSSI, and rolling motion energy.
- **`export.py`**: Converts raw recordings into the 64-channel, 100 Hz, 500-frame CSI-Bench HDF5 clip layout (`(64, 500, 1)` float32, zeros at null tones), writing `manifest.json`, `metadata/sample_metadata.csv`, and `splits/{train,val,test}_id.json`.

### `preprocessing/`
- **`io.py`**: Discovers HDF5 recordings (`find_recording`) and loads validated non-negative `CSI_amps` arrays (`load_csi_amplitudes`).
- **`resample.py`**: Linearly interpolates irregular CSI amplitude timestamps onto a uniform grid (`resample_csi_amplitudes`).
- **`median_filter.py`**: Applies temporal median filtering (`apply_median_filter`) along the time axis without mixing channels.
- **`transforms.py` & `plotting.py`**: Extracts single-subcarrier traces, converts amplitudes to decibels, and plots before/after filter comparisons for `main.py`.

### `inference/` *(integrated on `feature/ml-integration`)*
- Loads the PyTorch fall-detection model (`FallDetector`) and tracks consecutive positive windows (`StreamingFallTracker`) over `(1, 64, 30)` normalized windows at stride 5. Live detection wires `esp32_stream` + `preprocessing` into `inference` and emits structured alert events.

### `alerts/` *(if present; introduced on `feature/t11-alerts`)*
- Consumes JSON-line events (`fall_alert`, `alert_cleared`, `heartbeat`) via `AlertDispatcher`, handles cooldown suppression and an offline watchdog, and dispatches across console, sound, local JSONL log, webhook, and optional Telegram channels using environment-variable secrets.

### `tools/`
- **`capture_log.py`**: Minimal serial capture script writing raw receiver lines to `esp32s3_raw.log`.
- **`repo_guard.py` & `repo_guard_allow.txt`**: Standard-library safety scanner that blocks datasets, checkpoints, archives, large files (>5 MB, or `.csv` >1 MB), restricted folder names, and secret patterns across staged files, full trees, or pushed commits.
- **`install_hooks.ps1` & `install_hooks.sh`**: Installs `pre-commit` and `pre-push` git hooks wired to `tools/repo_guard.py`.
