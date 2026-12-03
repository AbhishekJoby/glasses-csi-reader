"""Parsing and subcarrier selection for Espressif CSI_DATA records."""

import json

import numpy as np

IMAG_FIRST = True
PARSER_VERSION = "1.1.0"
# Espressif stores imaginary before real; swapping them changes phase, not amplitude.

_FIELD_NAMES = (
    "type",
    "id",
    "mac",
    "rssi",
    "rate",
    "sig_mode",
    "mcs",
    "bandwidth",
    "smoothing",
    "not_sounding",
    "aggregation",
    "stbc",
    "fec_coding",
    "sgi",
    "noise_floor",
    "ampdu_cnt",
    "channel",
    "secondary_channel",
    "local_timestamp",
    "ant",
    "sig_len",
    "rx_state",
    "len",
    "first_word",
)
_INTEGER_FIELD_INDICES = tuple(index for index in range(1, 24) if index != 2)

# CSI_DATA.len is the number of scalar I/Q values, not the number of complex tones.
# The (1, x, 128) entries are HT packets from firmware with htltf_en = false (see
# docs/esp32-firmware.md): the buffer then holds only the LLTF block, whose layout
# matches the first 128 values of the full HT20/HT40 formats.
_SUPPORTED_FORMATS = {
    (0, 0, 128): {"lltf": 64},
    (1, 0, 128): {"lltf": 64},
    (1, 1, 128): {"lltf": 64},
    (1, 0, 256): {"lltf": 64, "htltf": 64},
    (1, 1, 384): {"lltf": 64, "htltf": 128},
}

_NULL_SUBCARRIER_INDICES = {
    ("lltf", 64): tuple(range(0, 6)) + (32,) + tuple(range(59, 64)),
    ("htltf", 64): tuple(range(0, 4)) + (32,) + tuple(range(61, 64)),
    ("htltf", 128): (
        (0, 1)
        + tuple(range(59, 70))
        + (127,)
    ),
}


def parse_csi_line(line: str) -> dict | None:
    """Parse one quoted Espressif CSI_DATA line, or return None if malformed."""
    if not isinstance(line, str):
        return None

    fields = line.strip().split(",", 24)
    if len(fields) != 25 or fields[0] != "CSI_DATA":
        return None

    try:
        metadata = {
            name: (
                int(fields[index])
                if index in _INTEGER_FIELD_INDICES
                else fields[index]
            )
            for index, name in enumerate(_FIELD_NAMES)
        }
        quoted_array = json.loads(fields[24])
        if not isinstance(quoted_array, str):
            return None
        values = json.loads(quoted_array)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None

    declared_length = int(fields[22])
    if (
        not isinstance(values, list)
        or len(values) != declared_length
        or declared_length % 2 != 0
        or any(type(value) is not int for value in values)
        or any(value < -32768 or value > 32767 for value in values)
    ):
        return None

    raw_values = np.asarray(values, dtype=np.int16)
    pairs = raw_values.reshape(-1, 2)
    if IMAG_FIRST:
        csi = pairs[:, 1].astype(np.float64) + 1j * pairs[:, 0]
    else:
        csi = pairs[:, 0].astype(np.float64) + 1j * pairs[:, 1]

    format_key = (
        int(metadata["sig_mode"]),
        int(metadata["bandwidth"]),
        declared_length,
    )
    segment_lengths = _SUPPORTED_FORMATS.get(format_key)
    lltf = None
    htltf = None
    if segment_lengths is not None:
        lltf_length = segment_lengths["lltf"]
        lltf = csi[:lltf_length]
        htltf_length = segment_lengths.get("htltf", 0)
        if htltf_length:
            htltf = csi[lltf_length : lltf_length + htltf_length]

    return {
        **metadata,
        "raw_values": raw_values,
        "csi": csi,
        "lltf": lltf,
        "htltf": htltf,
    }


def is_supported_format(packet: dict) -> bool:
    """Return whether a packet's metadata tuple has a known CSI segment layout."""
    try:
        format_key = (
            packet["sig_mode"],
            packet["bandwidth"],
            packet["len"],
        )
    except KeyError:
        return False
    return format_key in _SUPPORTED_FORMATS


def subcarrier_mask(packet: dict, segment: str) -> np.ndarray | None:
    """Return the fixed non-null mask for a known format and segment."""
    if segment not in {"lltf", "htltf"}:
        raise ValueError(f"Unsupported CSI segment: {segment!r}")

    try:
        format_key = (
            packet["sig_mode"],
            packet["bandwidth"],
            packet["len"],
        )
        subcarrier_count = _SUPPORTED_FORMATS[format_key].get(segment)
    except KeyError:
        return None
    if subcarrier_count is None:
        return None

    null_indices = _NULL_SUBCARRIER_INDICES[(segment, subcarrier_count)]

    mask = np.ones(subcarrier_count, dtype=bool)
    mask[list(null_indices)] = False
    return mask
