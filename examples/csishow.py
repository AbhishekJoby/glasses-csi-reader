
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Plot csi of Linux 802.11n CSI Tool, observe csi quickly

Usage:
    python3 csishow.py ../material/5300/dataset/sample_0x1_ap.dat -t 1
"""
import pyqtgraph.graphicsItems.GraphicsWidgetAnchor
import pyqtgraph.graphicsItems.GraphicsWidgetAnchor
import argparse

import csiread
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from utils import scidx, calib, phy_ifft


def get_csi(csidata):
    """Return scaled CSI array regardless of device type."""
    if hasattr(csidata, 'get_scaled_csi_sm'):
        # Intel: Built-in scaling for absolute power
        return csidata.get_scaled_csi_sm()
    
    # Atheros / Nexmon: Raw CSI requires AGC normalization
    csi = csidata.csi
    
    # Calculate the mean amplitude per packet across all subcarriers and antennas
    amplitude = np.abs(csi)
    packet_means = np.mean(amplitude, axis=(1, 2, 3), keepdims=True)
    
    # Prevent division by zero for empty packets
    packet_means[packet_means == 0] = 1 
    
    # Normalize the complex CSI array
    scaled_csi = csi / packet_means
    
    return scaled_csi


def get_timestamp(csidata):
    """Return timestamps in microseconds regardless of device type.

    - Intel:   .timestamp_low (already in µs)
    - Atheros: .timestamp (already in µs)
    - Nexmon:  no timestamp field, returns a sequential index array
    """
    if hasattr(csidata, 'timestamp_low'):
        return csidata.timestamp_low.astype(np.float64)
    if hasattr(csidata, 'timestamp'):
        return csidata.timestamp.astype(np.float64)
    # Nexmon has no timestamp; fall back to packet index (each step = 1 µs proxy)
    return np.arange(len(csidata.csi), dtype=np.float64)

def get_s_index(csidata):
    """
    Dynamically maps physical subcarrier indices based on the chipset's exported subcarrier count.
    - Intel 5300 (20/40MHz): 30 subcarriers (grouped by 2)
    - Atheros 20MHz: 56 subcarriers
    - Atheros 40MHz: 114 subcarriers
    """
    csi = get_csi(csidata)
    n_sub = csi.shape[1]
    
    if n_sub == 30:
        return scidx(20, 2)
    elif n_sub == 56:
        return scidx(20, 1)
    elif n_sub == 114:
        return scidx(40, 1)
    else:
        # Fallback for Nexmon 80MHz (256 tones), ESP32 (64 tones), etc.
        return np.arange(-n_sub // 2, n_sub // 2)


def func_1(csidata):
    """CSI: time-amplitude"""
    csi = get_csi(csidata)
    mid_idx = csi.shape[1] // 2  # dynamically pick the middle subcarrier
    ts = get_timestamp(csidata)
    t = ts/1000000 - ts[0]/1000000

    amplitude = np.abs(csi[:, mid_idx])

    plt.figure()
    plt.plot(t, amplitude[:, 0, 0], linewidth=0.3, label=f'subcarrier_{mid_idx}_0_0')
    plt.plot(t, amplitude[:, 1, 0], linewidth=0.3, label=f'subcarrier_{mid_idx}_1_0')
    plt.plot(t, amplitude[:, 2, 0], linewidth=0.3, label=f'subcarrier_{mid_idx}_2_0')
    plt.legend()

    plt.title('csi-amplitude')
    plt.xlabel('time(s)')
    plt.ylabel('amplitude')
    plt.show()


def func_2(csidata):
    """CSI: subcarrier-amplitude(CFR)"""
    csi = get_csi(csidata)
    amplitude = np.abs(csi)
    s_index = get_s_index(csidata)  # Fetch correct mapping

    plt.figure()
    plt.plot(s_index, amplitude[:100, :, 0, 0].T, 'r-', linewidth=0.3)
    plt.plot(s_index, amplitude[:100, :, 1, 0].T, 'g-', linewidth=0.3)
    plt.plot(s_index, amplitude[:100, :, 2, 0].T, 'y-', linewidth=0.3)

    patch_1 = mpatches.Patch(color='red', label=':100_r0t0')
    patch_2 = mpatches.Patch(color='green', label=':100_r1t0')
    patch_3 = mpatches.Patch(color='yellow', label=':100_r2t0')
    plt.legend(handles=[patch_1, patch_2, patch_3])

    plt.title('csi-amplitude')
    plt.xlabel('subcarriers')
    plt.ylabel('amplitude')
    plt.show()


def func_3(csidata):
    """CSI: time-phase"""
    csi = get_csi(csidata)
    mid_idx = csi.shape[1] // 2
    s_index = get_s_index(csidata)
    
    ts = get_timestamp(csidata)
    t = ts/1000000 - ts[0]/1000000
    
    phase = np.unwrap(np.angle(csi), axis=1)
    phase = calib(phase, s_index)  # Calibrate phase using correct physical indices

    plt.figure()
    plt.plot(t, phase[:, mid_idx, 0, 0], linewidth=0.3, label=f'subcarrier_{mid_idx}_0_0')
    plt.plot(t, phase[:, mid_idx, 1, 0], linewidth=0.3, label=f'subcarrier_{mid_idx}_1_0')
    plt.plot(t, phase[:, mid_idx, 2, 0], linewidth=0.3, label=f'subcarrier_{mid_idx}_2_0')
    plt.legend()
    plt.title('csi-phase')
    plt.xlabel('time(s)')
    plt.ylabel('phase')
    plt.show()


def func_4(csidata):
    """CSI: subcarrier-phase"""
    csi = get_csi(csidata)
    s_index = get_s_index(csidata)
    
    phase = np.unwrap(np.angle(csi), axis=1)
    phase = calib(phase, s_index)

    plt.figure(4)
    plt.plot(s_index, phase[:100, :, 0, 0].T, 'r-', linewidth=0.3)
    plt.plot(s_index, phase[:100, :, 1, 0].T, 'g-', linewidth=0.3)
    plt.plot(s_index, phase[:100, :, 2, 0].T, 'y-', linewidth=0.3)

    patch_1 = mpatches.Patch(color='red', label=':100_r0t0')
    patch_2 = mpatches.Patch(color='green', label=':100_r1t0')
    patch_3 = mpatches.Patch(color='yellow', label=':100_r2t0')
    plt.legend(handles=[patch_1, patch_2, patch_3])

    plt.title('csi-phase')
    plt.xlabel('subcarriers')
    plt.ylabel('phase')
    plt.show()


def func_5(csidata):
    """Packet time difference between consecutive packets.

    Timestamp source per device (via get_timestamp()):
        - Intel:   .timestamp_low (µs, np.uint32)
        - Atheros: .timestamp     (µs)
        - Nexmon:  no timestamp field; falls back to packet index

    Tips (Intel / Nexmon uint32 overflow):
        Timestamps wrap around at 2**32 µs (~71 minutes). When stored as
        ``np.uint32`` we can recover the correct diff via::

            np.diff(ts).view(np.int32)

        If the dtype is ``np.int64`` instead, wrapping produces large negative
        values; correct them with::

            time_diff[time_diff < 0] += 2**32
    """
    time_diff = np.diff(get_timestamp(csidata))
    plt.figure(5)
    plt.plot(time_diff, linewidth=0.3, label='time diff')
    plt.legend()
    plt.title('time-diff')
    plt.xlabel('packets')
    plt.ylabel('time(us)')
    plt.show()


def func_6(csidata):
    """CSI: time-amplitude(CIR: OFDM symbol view)"""
    csi = get_csi(csidata)
    s_index = get_s_index(csidata)

    amplitude1 = np.abs(phy_ifft(csi[:100, :, 0, 0], s_index, axis=1)).T
    amplitude2 = np.abs(phy_ifft(csi[:100, :, 1, 0], s_index, axis=1)).T
    amplitude3 = np.abs(phy_ifft(csi[:100, :, 2, 0], s_index, axis=1)).T
    
    # Dynamically define time axis based on the physical IFFT size returned (64, 128, or 256)
    n_fft = amplitude1.shape[0]
    t = np.linspace(0, n_fft, n_fft)

    plt.figure(6)
    plt.plot(t, amplitude1, 'r-', linewidth=0.3)
    plt.plot(t, amplitude2, 'g-', linewidth=0.3)
    plt.plot(t, amplitude3, 'y-', linewidth=0.3)

    patch_1 = mpatches.Patch(color='red', label=':100_r0t0')
    patch_2 = mpatches.Patch(color='green', label=':100_r1t0')
    patch_3 = mpatches.Patch(color='yellow', label=':100_r2t0')
    plt.legend(handles=[patch_1, patch_2, patch_3])

    plt.title('csi-CIR')
    plt.xlabel('time(50ns)')
    plt.ylabel('amplitude')
    plt.show()


def func_8(csidata):
    """CSI: time-amplitude(butterworth filter)"""
    print("Warning: Please set parameters(butterworth) first")

    csi = get_csi(csidata)[:1000]
    mid_idx = csi.shape[1] // 2
    amplitude = np.abs(csi)
    ts = get_timestamp(csidata)
    t = (ts/1000000 - ts[0]/1000000)[:1000]

    sos = signal.butter(4, 100.0, 'lowpass', fs=900, output='sos')
    sfiltered = signal.sosfiltfilt(sos, amplitude, axis=0)

    plt.figure(9)
    plt.plot(t, amplitude[:, mid_idx, 0, 0], '-', linewidth=1.5, alpha=0.25, label=f'origin_:1000s{mid_idx}r0t0')
    plt.plot(t, amplitude[:, mid_idx, 1, 0], '-', linewidth=1.5, alpha=0.25, label=f'origin_:1000s{mid_idx}r1t0')
    plt.plot(t, amplitude[:, mid_idx, 2, 0], '-', linewidth=1.5, alpha=0.25, label=f'origin_:1000s{mid_idx}r2t0')

    plt.plot(t, sfiltered[:, mid_idx, 0, 0], '-', linewidth=1, label=f'buffer_:1000s{mid_idx}r0t0')
    plt.plot(t, sfiltered[:, mid_idx, 1, 0], '-', linewidth=1, label=f'buffer_:1000s{mid_idx}r1t0')
    plt.plot(t, sfiltered[:, mid_idx, 2, 0], '-', linewidth=1, label=f'buffer_:1000s{mid_idx}r2t0')

    plt.legend()
    plt.title("butterworth - lowpass")
    plt.xlabel('time(s)')
    plt.ylabel('amplitude')
    plt.show()


def func_9(csidata):
    """CSI: time-amplitude(Convolve)"""
    csi = get_csi(csidata)
    mid_idx = csi.shape[1] // 2
    amplitude = np.abs(csi)
    ts = get_timestamp(csidata)
    t = (ts/1000000 - ts[0]/1000000)[:1000]

    kernel = np.array([[1], [2], [3], [2], [1]]) / 9
    amplitude1 = signal.convolve(amplitude[:1000, mid_idx:mid_idx+1, 0, 0], kernel, mode='same')
    amplitude2 = signal.convolve(amplitude[:1000, mid_idx:mid_idx+1, 1, 0], kernel, mode='same')
    amplitude3 = signal.convolve(amplitude[:1000, mid_idx:mid_idx+1, 2, 0], kernel, mode='same')

    plt.figure()
    plt.plot(t, amplitude1, 'r-', linewidth=0.3, label=f':_s{mid_idx}r0t0')
    plt.plot(t, amplitude2, 'g-', linewidth=0.3, label=f':_s{mid_idx}r1t0')
    plt.plot(t, amplitude3, 'y-', linewidth=0.3, label=f':_s{mid_idx}r2t0')

    plt.legend()
    plt.title('csi amplitude conv smooth')
    plt.xlabel('time(s)')
    plt.ylabel('amplitude')
    plt.show()


helpinfo = r"""Plot Type

1   CSI-time-amplitude
2   CSI-subcarrier-amplitude
3   CSI-time-phase
4   CSI-subcarrier-phase
5   timestamp-packet-timediff
6   CSI-time-amplitude(CIR: OFDM symbol view)
8   CSI-time-amplitude(butterworth filter)
9   CSI-time-amplitude(Convolve)
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('device', type=str, help='ATH: Atheros, INT: Intel, NEX: Nexmon')
    parser.add_argument('file', type=str, help='data file')
    parser.add_argument('-t', type=int, default=1, help=helpinfo)
    p = parser.parse_args()

    match p.device:
        case "ATH":
            csidata = csiread.Atheros(p.file, nrxnum=3, ntxnum=2)
        case "INT":
            csidata = csiread.Intel(p.file, nrxnum=3, ntxnum=2)
        case "NEX":
            csidata = csiread.Nexmon(p.file, '4358', 80)
    csidata.read()
    if p.t > 10:
        raise ValueError('the value of `t` can be 1 - 10')
    func = eval('func_' + str(p.t))
    func(csidata)