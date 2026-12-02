import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import medfilt
from scipy.ndimage import uniform_filter1d
import csiread

# 1. Load the REAL data
csifile = "material/atheros/dataset/ath_csi_1.dat"
csidata = csiread.Atheros(csifile, nrxnum=3, ntxnum=2, pl_size=10, tones=56)
csidata.read(endian='little')

# Extract the full raw complex CSI matrix
csi_complex = csidata.csi

# Extract the real Amplitude matrix (Shape: Count, 56, 3, 2)
csi_amp_raw = np.abs(csi_complex)

print(f"Original Raw Shape: {csi_complex.shape}")
print(f"Amplitude Shape:    {csi_amp_raw.shape}")

# =====================================================================
# 2. Apply Preprocessing Stages (Applied along axis=0, the time axis)
# =====================================================================

# Stage 1: Subcarrier Pruning
# Atheros 56 tones omit most null/pilot carriers inherently compared to 114-tone structures, 
# but if strict selection is needed, apply `csiread.utils.scidx`. 
# For this visualization, we process all 56 valid data tones.
csi_amp_pruned = csi_amp_raw

# Stage 2: Median Outlier Removal
# Substitutes anomalous aberrations with the median derived from adjacent temporal data points.
# Kernel size must match the 4D array shape: 5 steps in time, 1 for subcarriers, rx, and tx.
csi_amp_median = medfilt(csi_amp_pruned, kernel_size=(5, 1, 1, 1))

# Stage 3: Hampel Filter
# Uses a moving median technique to identify and replace severe burst outliers with local medians.
def hampel_filter_4d(data, window_size=5, n_sigmas=3):
    # Calculate rolling median along time axis
    rolling_median = medfilt(data, kernel_size=(window_size, 1, 1, 1))
    # Calculate Median Absolute Deviation (MAD)
    mad = medfilt(np.abs(data - rolling_median), kernel_size=(window_size, 1, 1, 1))
    # Estimate standard deviation
    sigma = 1.4826 * mad
    # Identify outliers exceeding the threshold
    outliers = np.abs(data - rolling_median) > (n_sigmas * sigma)
    # Replace outliers with the rolling median
    cleaned_data = np.copy(data)
    cleaned_data[outliers] = rolling_median[outliers]
    return cleaned_data

csi_amp_hampel = hampel_filter_4d(csi_amp_median, window_size=5, n_sigmas=3)

# Stage 4: Moving Average Smoothing
# Calculates the average of the current and N-1 previous data points to suppress high-frequency noise.
# uniform_filter1d applies a sliding mean efficiently along axis=0 (time).
csi_amp_ma = uniform_filter1d(csi_amp_hampel, size=11, axis=0)

# Stage 5: Mean Normalization
# Subtracts the temporal mean to center the underlying trend at zero for all subcarriers.
csi_amp_norm = csi_amp_ma - np.mean(csi_amp_ma, axis=0, keepdims=True)

# =====================================================================
# 3. Plot the Pipeline Results
# =====================================================================

# Select indices to visualize (Subcarrier 0, Receiver 0, Transmitter 0)
sc_idx = 0
rx_idx = 0
tx_idx = 0

fig, axs = plt.subplots(5, 1, figsize=(12, 16), sharex=True)

# Plot 1: Raw Data
axs[0].plot(csi_amp_raw[:, sc_idx, rx_idx, tx_idx], color='lightcoral', label='Raw Amplitude')
axs[0].set_title(f'Stage 1: Raw CSI Amplitude (Subcarrier {sc_idx})')
axs[0].set_ylabel('Amplitude')
axs[0].legend(loc='upper right')
axs[0].grid(True, linestyle='--', alpha=0.6)

# Plot 2: After Median Filter
axs[1].plot(csi_amp_median[:, sc_idx, rx_idx, tx_idx], color='dodgerblue', label='Median Filtered')
axs[1].set_title('Stage 2: Impulsive Noise Removed (Median Filtered)')
axs[1].set_ylabel('Amplitude')
axs[1].legend(loc='upper right')
axs[1].grid(True, linestyle='--', alpha=0.6)

# Plot 3: After Hampel Filter
axs[2].plot(csi_amp_hampel[:, sc_idx, rx_idx, tx_idx], color='purple', label='Hampel Filtered')
axs[2].set_title('Stage 3: Burst Outliers Handled (Hampel Filtered)')
axs[2].set_ylabel('Amplitude')
axs[2].legend(loc='upper right')
axs[2].grid(True, linestyle='--', alpha=0.6)

# Plot 4: After Moving Average
axs[3].plot(csi_amp_ma[:, sc_idx, rx_idx, tx_idx], color='seagreen', label='Moving Average', linewidth=2)
axs[3].set_title('Stage 4: Trend Smoothed (Moving Average)')
axs[3].set_ylabel('Amplitude')
axs[3].legend(loc='upper right')
axs[3].grid(True, linestyle='--', alpha=0.6)

# Plot 5: After Mean Normalization
axs[4].plot(csi_amp_norm[:, sc_idx, rx_idx, tx_idx], color='darkorange', label='Mean Normalized', linewidth=2)
axs[4].set_title('Stage 5: Mean Normalization (Zero-Centered)')
axs[4].set_xlabel('Time (Packets)')
axs[4].set_ylabel('Normalized Amplitude')
axs[4].legend(loc='upper right')
axs[4].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()