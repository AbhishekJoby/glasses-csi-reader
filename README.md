# Fall Detection WiFi CSI

CSI (Channel State Information) file parsing and preprocessing tools for a Wi-Fi fall-detection workflow.

## Project Role

The intended data path is:

```text
Wi-Fi hardware capture -> CSI parser -> preprocessing/features -> fall-detection ML model
```

`csiread` provides parsers for several CSI capture formats. This project uses those parsed CSI arrays as the hardware-facing translation layer, then prepares signal data for downstream analysis. The current runnable project pipeline is a median-filtering preview for HDF5 recordings; a fall-detection model, model training, and live hardware capture are not included yet.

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
- `preprocessing/`: HDF5 loading, median filtering, and amplitude transforms.
- `readdemo.py`: example parsers for the bundled hardware capture formats.
- `examples/`: CSI parsing and analysis examples, including locally modified code.
- `material/`: sample captures and supporting materials; see its README for provenance.
