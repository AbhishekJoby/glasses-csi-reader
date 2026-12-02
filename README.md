# Fall Detection WiFi CSI

CSI (Channel State Information) file parsing and preprocessing tools for a Wi-Fi fall-detection workflow.

## Project Role

The intended data path is:

```text
Wi-Fi hardware capture -> CSI parser -> preprocessing/features -> fall-detection ML model
```

`csiread` provides parsers for several CSI capture formats. This project uses those parsed CSI arrays as the hardware-facing translation layer, then prepares signal data for downstream analysis. The runnable project pipeline includes a median-filtering preview for HDF5 recordings and ESP32-S3 CSI capture/recording; a fall-detection model and model training are not included.

The preview expects an HDF5 file with a root-level `CSI_amps` dataset shaped `(channels, time)` or `(channels, time, antennas)`. It filters along time and plots one subcarrier before and after filtering. The `csiread` parser examples are separate: they read hardware-specific capture files into CSI arrays, and do not automatically convert those arrays into the preview pipeline's HDF5 format.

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

The receiver should be running Espressif's `csi_recv` example and emitting `CSI_DATA` lines over serial. Record from a live serial port or replay a saved raw log:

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
- `esp32_stream/`: ESP32 serial/replay reading and HDF5 recording.
- `preprocessing/`: HDF5 loading, median filtering, amplitude transforms, and opt-in resampling.
- `readdemo.py`: example parsers for the bundled hardware capture formats.
- `examples/`: CSI parsing and analysis examples, including locally modified code.
- `material/`: sample captures and supporting materials; see its README for provenance.
