"""Parser tests using the captured ESP32-S3 serial log."""

import json
from pathlib import Path

import numpy as np
import pytest

from esp32_stream.parser import IMAG_FIRST, parse_csi_line, subcarrier_mask

SAMPLE_LOG = Path(__file__).resolve().parents[1] / "samples" / "esp32s3_raw.log"


@pytest.fixture(scope="module")
def sample_lines():
    lines = SAMPLE_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    csi_line = next(line for line in lines if line.startswith("CSI_DATA,"))
    non_csi_line = next(line for line in lines if line.startswith("I ("))
    gain_scaled_line = next(
        line
        for line in lines
        if line.startswith("CSI_DATA,")
        and any(
            value < -128 or value > 127
            for value in json.loads(json.loads(line.split(",", 24)[24]))
        )
    )
    return csi_line, non_csi_line, gain_scaled_line


def _make_line(values, *, sig_mode=1, bandwidth=1):
    fields = [
        "CSI_DATA",
        "123",
        "1a:00:00:00:00:00",
        "-50",
        "11",
        str(sig_mode),
        "0",
        str(bandwidth),
        "1",
        "1",
        "0",
        "0",
        "0",
        "0",
        "-97",
        "0",
        "11",
        "2",
        "723360213",
        "0",
        "47",
        "1",
        str(len(values)),
        "0",
    ]
    return ",".join(fields) + "," + json.dumps(json.dumps(values, separators=(",", ":")))


def test_parse_sample_line_and_split_ltf_segments(sample_lines):
    line, _, _ = sample_lines

    parsed = parse_csi_line(line)

    assert parsed is not None
    assert parsed["len"] == 384
    assert parsed["sig_mode"] == 1
    assert parsed["bandwidth"] == 1
    assert parsed["raw_values"].shape == (384,)
    assert parsed["csi"].shape == (192,)
    assert parsed["lltf"].shape == (64,)
    assert parsed["htltf"].shape == (128,)
    assert parsed["csi"][6] == complex(
        parsed["raw_values"][13], parsed["raw_values"][12]
    )


def test_preserve_gain_scaled_values_outside_int8(sample_lines):
    _, _, line = sample_lines

    parsed = parse_csi_line(line)

    assert parsed is not None
    assert parsed["raw_values"].dtype == np.int16
    assert np.any((parsed["raw_values"] < -128) | (parsed["raw_values"] > 127))


def test_parse_variable_csi_lengths():
    for data_length, expected_htltf in ((128, 0), (256, 64), (384, 128)):
        line = _make_line(list(range(data_length)))

        parsed = parse_csi_line(line)

        assert parsed is not None
        assert parsed["raw_values"].shape == (data_length,)
        assert parsed["csi"].shape == (data_length // 2,)
        assert parsed["lltf"].shape == (64,)
        if expected_htltf:
            assert parsed["htltf"].shape == (expected_htltf,)
        else:
            assert parsed["htltf"] is None


def test_ignore_non_csi_and_reject_truncated_sample_line(sample_lines):
    csi_line, non_csi_line, _ = sample_lines

    assert parse_csi_line(non_csi_line) is None
    assert parse_csi_line(csi_line[:-10]) is None


def test_reject_declared_length_mismatch():
    line = _make_line([1, 2, 3, 4]).replace(",4,0,", ",6,0,")

    assert parse_csi_line(line) is None


def test_fixed_masks_remove_null_subcarriers():
    lltf_mask = subcarrier_mask("lltf", 64)
    htltf20_mask = subcarrier_mask("htltf", 64)
    htltf40_mask = subcarrier_mask("htltf", 128)

    assert lltf_mask.dtype == np.bool_
    assert np.count_nonzero(lltf_mask) == 52
    assert np.count_nonzero(htltf20_mask) == 56
    assert np.count_nonzero(htltf40_mask) == 114
    assert IMAG_FIRST is True


def test_mask_rejects_unknown_segment_width():
    with pytest.raises(ValueError, match="Unsupported"):
        subcarrier_mask("htltf", 192)
