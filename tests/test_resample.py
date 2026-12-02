"""Tests for explicitly resampling irregular CSI amplitude samples."""

import numpy as np
import pytest

from preprocessing.resample import resample_csi_amplitudes


def test_resamples_irregular_2d_amplitudes_linearly():
    amplitudes = np.array([[0, 2, 6], [10, 14, 22]], dtype=np.float32)
    timestamps = np.array([0, 1, 3], dtype=np.int64)

    result, grid = resample_csi_amplitudes(
        amplitudes,
        timestamps,
        sample_period_us=1,
    )

    np.testing.assert_array_equal(grid, [0, 1, 2, 3])
    np.testing.assert_allclose(
        result,
        [[0, 2, 4, 6], [10, 14, 18, 22]],
    )


def test_uses_median_interval_when_period_is_omitted():
    amplitudes = np.array([[0, 2, 6]], dtype=np.float32)

    result, grid = resample_csi_amplitudes(
        amplitudes,
        np.array([0, 1, 3]),
    )

    np.testing.assert_array_equal(grid, [0, 1.5, 3])
    np.testing.assert_allclose(result, [[0, 3, 6]])


def test_resamples_each_antenna_without_mixing_axes():
    amplitudes = np.array([[[0, 10], [2, 14], [6, 22]]], dtype=np.float32)

    result, grid = resample_csi_amplitudes(
        amplitudes,
        np.array([0, 1, 3]),
        sample_period_us=1,
    )

    assert result.shape == (1, 4, 2)
    np.testing.assert_array_equal(grid, [0, 1, 2, 3])
    np.testing.assert_allclose(result[0, :, 0], [0, 2, 4, 6])
    np.testing.assert_allclose(result[0, :, 1], [10, 14, 18, 22])


@pytest.mark.parametrize(
    ("timestamps", "period", "message"),
    [
        ([0, 1, 1], None, "strictly increasing"),
        ([0, 1, 3], 0, "finite and positive"),
        ([0, 1], None, "match the time dimension"),
    ],
)
def test_rejects_invalid_time_axis(timestamps, period, message):
    with pytest.raises(ValueError, match=message):
        resample_csi_amplitudes(
            np.ones((1, 3)),
            np.asarray(timestamps),
            sample_period_us=period,
        )
