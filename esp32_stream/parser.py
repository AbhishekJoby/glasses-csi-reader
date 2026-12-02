"""Parsing and subcarrier selection for Espressif CSI_DATA records."""

import json

import numpy as np

IMAG_FIRST = True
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
_SEGMENT_LENGTHS = {
    128: (64, 0),
    256: (64, 64),
    384: (64, 128),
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

    lltf = None
    htltf = None
    segment_lengths = _SEGMENT_LENGTHS.get(declared_length)
    if segment_lengths is not None:
        lltf_length, htltf_length = segment_lengths
        lltf = csi[:lltf_length]
        if htltf_length:
            htltf = csi[lltf_length : lltf_length + htltf_length]

    return {
        **metadata,
        "raw_values": raw_values,
        "csi": csi,
        "lltf": lltf,
        "htltf": htltf,
    }


def subcarrier_mask(segment: str, subcarrier_count: int) -> np.ndarray:
    """Return a fixed boolean mask that is true for non-null subcarriers."""
    try:
        null_indices = _NULL_SUBCARRIER_INDICES[(segment, subcarrier_count)]
    except KeyError as error:
        raise ValueError(
            f"Unsupported {segment!r} segment width: {subcarrier_count}"
        ) from error

    mask = np.ones(subcarrier_count, dtype=bool)
    mask[list(null_indices)] = False
    return mask
