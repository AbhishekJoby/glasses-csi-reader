"""End-to-end tests for the HDF5 median-filter preview."""

import h5py
import matplotlib.image as mpimg
import numpy as np

import main
from preprocessing import apply_median_filter, load_csi_amplitudes


def test_main_creates_preview_from_hdf5(tmp_path, monkeypatch, capsys):
    amplitudes = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 8.0, 4.0, 6.0, 10.0],
            [3.0, 4.0, 5.0, 6.0, 7.0],
        ]
    )
    recording_path = tmp_path / "synthetic.h5"
    output_path = tmp_path / "preview.png"
    with h5py.File(recording_path, "w") as recording:
        recording.create_dataset("CSI_amps", data=amplitudes)

    loaded = load_csi_amplitudes(recording_path)
    filtered = apply_median_filter(loaded, window_size=3)
    assert loaded.shape == (3, 5)
    assert filtered.shape == loaded.shape

    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--file",
            str(recording_path),
            "--output-image",
            str(output_path),
            "--subcarrier",
            "1",
            "--window-size",
            "3",
        ],
    )
    main.main()

    output = capsys.readouterr().out
    assert f"Recording: {recording_path.resolve()}" in output
    assert f"Chart: {output_path.resolve()}" in output
    assert output_path.is_file()
    image = mpimg.imread(output_path)
    assert image.ndim == 3
    assert image.shape[0] > 0 and image.shape[1] > 0
