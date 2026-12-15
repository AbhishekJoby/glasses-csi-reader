# Fall Detection WiFi CSI

CSI (Channel State Information) file parsing and preprocessing tools for a Wi-Fi fall-detection workflow.

## Project Role

The intended data path is:

```text
Wi-Fi hardware capture -> CSI parser -> preprocessing/features -> fall-detection ML model
```

`csiread` provides parsers for several CSI capture formats. This project uses those parsed CSI arrays as the hardware-facing translation layer, then prepares signal data for downstream analysis. The runnable project pipeline includes a median-filtering preview for HDF5 recordings and ESP32-S3 CSI capture/recording; a fall-detection model and model training are not included.

The preview expects an HDF5 file with a root-level `CSI_amps` dataset shaped `(channels, time)` or `(channels, time, antennas)`. It filters along time and plots one subcarrier before and after filtering. The `csiread` parser examples are separate: they read hardware-specific capture files into CSI arrays, and do not automatically convert those arrays into the preview pipeline's HDF5 format.

## Alert Dispatch

The `alerts` package is a research-prototype notifier for fall events, alert clearing,
watchdog/offline state, webhook delivery, Telegram delivery, console output, sound,
and local JSONL logging. It is not a certified medical or emergency device and must
not be relied on for safety. See [docs/alerts.md](docs/alerts.md).

## Attribution And Forking

This repository contains code and examples based on [citysu/csiread](https://github.com/citysu/csiread). Some parser functions and examples have been modified locally for this project's needs; those changes are not changes to the upstream `csiread` package. The upstream project is MIT-licensed; see its [license](https://github.com/citysu/csiread/blob/master/LICENSE.md). The origins of other bundled material are recorded in [material/README.md](material/README.md).

You do not need to fork `csiread` to use this project.

## Setup

Python 3.10 or newer is required by the current project code. From the repository root, create and activate a virtual environment in PowerShell, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib h5py csiread pyserial
```

If PowerShell blocks activation, allow scripts for this terminal session and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Run The HDF5 Preview

To process the first `.h5` or `.hdf5` file found under `FallDetection_DATA`:

```powershell
python main.py --input-dir .\FallDetection_DATA
```

To select a recording and output location explicitly:

```powershell
python main.py --file .\FallDetection_DATA\session01.h5 --output-image .\session01_preview.png --subcarrier 0 --window-size 5
```

The filter window must be a positive odd number. `--subcarrier` is zero-based. The input file must contain the `CSI_amps` dataset described above; the bundled `.mat` sample is not automatically converted to that format.

## Record ESP32-S3 CSI

The receiver should be running Espressif's `csi_recv` example and emitting `CSI_DATA` lines over serial. With the stock example at 921600 baud, the serial link is saturated: about 18% of packets are lost, and output lags by a couple of seconds. Apply the LLTF-only receiver change in [docs/esp32-firmware.md](docs/esp32-firmware.md) before collecting data. Record from a live serial port or replay a saved raw log:

```powershell
python -m esp32_stream.record --port COM5 --baud 921600 --seconds 30 --out .\capture.h5 --segment lltf --label "living room"
python -m esp32_stream.record --replay .\samples\esp32s3_raw.log --out .\replay.h5 --segment lltf
```

`--seconds` is optional; omit it to record until Ctrl+C. `--segment` selects `lltf` or `htltf` and defaults to `lltf`. The output contains root-level `CSI_amps` shaped `(channels, time)`, plus `timestamps` (microseconds relative to the first recorded packet), `rssi`, `channel`, `sequence_id`, and `noise_floor` datasets. Recording preserves the original irregular timestamps and packet loss; it does not interpolate, resample, or fill missing packet IDs. Unsupported formats and packets without the selected segment are skipped and counted in the HDF5 attributes.

Resampling is available only as an explicit preprocessing step. `preprocessing.resample.resample_csi_amplitudes` linearly interpolates amplitude arrays onto a uniform time grid (using the median interval by default); it does not alter the raw recording:

```python
import h5py
from preprocessing import resample_csi_amplitudes

with h5py.File("capture.h5", "r") as recording:
    uniform_amps, uniform_timestamps = resample_csi_amplitudes(
        recording["CSI_amps"][...],
        recording["timestamps"][...],
        sample_period_us=10_000,
    )
```

## Export ESP32 Recordings To CSI-Bench

Convert a recording into the 64-channel, 100 Hz CSI-Bench HDF5 layout. Output clips
contain 500 frames by default; timestamps are read from `local_timestamp` when
present, or from the `timestamps` dataset written by `esp32_stream.record`.
`--env` must be an environment ID such as `E01`; describe the room and device
positions in `--notes`. Specify the destination split for each export run:

```powershell
python -m esp32_stream.export .\capture.h5 --out .\csi_bench --class Fall --env E01 --split train --person P01 --notes "Sender by the sofa; receiver on the shelf"
```

Only complete clips without gaps longer than 100 ms are exported. Adjust the output
rate, clip length, gap limit, first session ID, participant code, and lock wait with
`--rate`, `--clip-frames`, `--max-gap-ms`, `--start-id`, `--person`, and `--lock-timeout`.
Without `--start-id`, IDs continue after the highest one already in the output root.
IDs are unique across classes, and existing files are never replaced. An exclusive
`.export.lock` file serializes concurrent exports into the same output root, and files
are staged and replaced atomically with `.export_journal.json` recovery and partial-run
detection.

Pass `--person CODE` (for example `P01`, never a real name) or place a sidecar
`<recording>.session.json` next to the recording; the participant code is recorded in
`manifest.json` and the exporter refuses to place the same recording or person into
more than one split (older manifests without `"person"` remain readable). Each
environment folder gets an appended `manifest.json`. The exporter also appends
`metadata/sample_metadata.csv` and creates or appends `splits/train_id.json`,
`splits/val_id.json`, and `splits/test_id.json`. Keep the same recording and person in
only one split. Warnings call out empty train/validation indexes, because the
collaborator's loader may fall back to a random split if either is empty.

An optional `--events` JSON file labels clips by the intervals they fit wholly
within. With events, omit `--class`; each event interval needs a class, and clips
start at the first grid frame at or after the interval start:

```json
[
  {"start_s": 0, "end_s": 10, "class": "Nonfall"},
  {"start_s": 10, "end_s": 15, "class": "Fall"}
]
```

For example:

```powershell
python -m esp32_stream.export .\long_capture.h5 --out .\csi_bench --env E01 --split train --events .\events.json --notes "Sender by sofa; receiver on shelf"
```

The output folder contains generated dataset data and indexes, is ignored by git,
and must not be committed.

## View Live Or Replayed CSI

Open the live viewer from a serial port or replay a saved receiver log:

```powershell
python -m esp32_stream.viewer --port COM5 --baud 921600 --segment lltf --window 10
python -m esp32_stream.viewer --replay .\samples\esp32s3_raw.log --speed 5 --segment lltf
```

Replay uses `local_timestamp` pacing by default; `--speed` multiplies the recorded rate. Use `--segment lltf|htltf`, `--window` seconds, and `--subcarrier` to select the displayed data. The amplitude trace defaults to the middle subcarrier. `--vmin` and `--vmax` together fix the heatmap color limits; otherwise its recent 5th/95th percentiles are smoothed over time.

The single window shows the selected segment's amplitude heatmap, one-subcarrier amplitude, RSSI, and a motion-energy trace. Motion energy is the mean across subcarriers of their amplitude standard deviation in 0.5-second windows; it is only a rough activity indicator, not a fall detector. Traces use packet timestamps. The heatmap bins packets into fixed 20 ms time columns using their real timestamps, averages packets sharing a bin, and leaves empty bins blank; it does not interpolate between packets. A visible warning appears when the chosen segment is absent. Press Space to pause/resume the display while acquisition continues, `s` to save a PNG, or `q` to quit. The status line reports rolling packet rate, serial throughput (and, for a live port, its share of the baud rate's capacity), estimated missing-ID percentage, queue drops, malformed/unsupported counts, and source. A warning appears when a live link is above 90% of capacity, because the receiver then drops and delays packets.

For unattended replay and a headless snapshot:

```powershell
python -m esp32_stream.viewer --replay .\samples\esp32s3_raw.log --speed 100 --snapshot .\docs\esp32-csi-replay.png
```

The viewer does not currently offer `--record`: the reader queue is single-consumer, so simultaneous viewing and recording would need a separate fan-out rather than competing consumers.

## Parse A Hardware Capture

Run the bundled parser demo from the repository root to read the included Intel 5300, Atheros, Nexmon, ESP32, and PicoScenes sample captures:

```powershell
python readdemo.py
```

Or parse one Atheros capture and convert its complex CSI to amplitude/dB features:

```python
from pathlib import Path

import csiread
import numpy as np

capture = Path("material/atheros/dataset/ath_csi_1.dat")
reader = csiread.Atheros(
    str(capture), nrxnum=3, ntxnum=2, pl_size=10, tones=56
)
reader.read(endian="little")

csi_complex = reader.csi
csi_amplitude = np.abs(csi_complex)
features_db = 20 * np.log10(np.maximum(csi_amplitude, 1e-12))

print("Complex CSI shape:", csi_complex.shape)
print("Amplitude feature shape:", features_db.shape)
# Pass features_db to your trained model after applying its expected
# channel selection, normalization, windowing, and input-shape rules.
```

The returned shape is packet/time by subcarrier by receive antenna by transmit antenna. A real model must use the same preprocessing and feature layout used during training; this repository does not currently define that model contract.

## Main Files

- `main.py`: HDF5 median-filter preview command-line entry point.
- `esp32_stream/`: ESP32 serial/replay reading, HDF5 recording, and live/replay visualization.
- `preprocessing/`: HDF5 loading, median filtering, amplitude transforms, and opt-in resampling.
- `readdemo.py`: example parsers for the bundled hardware capture formats.
- `examples/`: CSI parsing and analysis examples, including locally modified code.
- `material/`: sample captures and supporting materials; see its README for provenance.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before making changes and [docs/architecture.md](docs/architecture.md) for how the modules and data pipeline fit together. Never commit recordings, dataset files, model checkpoints, or secrets to this public repository.

Install the local git `pre-commit` and `pre-push` safety hooks (`tools/install_hooks.ps1` on Windows or `tools/install_hooks.sh` on POSIX shells), and run the guard and tests manually with:

```powershell
python tools/repo_guard.py --all
python -m pytest
```

