import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import welch


# ==========================================
# 1. Single File Cleaning Function (Log-based)
# ==========================================
def get_clean_segment_log_direct(file_path, split_freq, log_threshold_input, column_name='z-acceleration', dt=0.02,
                                 plot=False):
    """
    Automatically extracts valid data segments based on STFT energy ratio (Logarithmic scale).
    """
    fs = 1.0 / dt
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()

        # Robust column name matching
        if column_name not in df.columns:
            cols_lower = [c.lower() for c in df.columns]
            if column_name.lower() in cols_lower:
                idx = cols_lower.index(column_name.lower())
                actual_col = df.columns[idx]
                raw_data = df[actual_col].dropna().values
            else:
                return None
        else:
            raw_data = df[column_name].dropna().values

    except Exception as e:
        print(f"Error reading file: {e}")
        return None

    n_points = len(raw_data)
    if n_points < 50: return None  # Ignore too short data

    # 2. Compute STFT (De-trending)
    data_detrended = raw_data - np.mean(raw_data)
    nperseg = int(n_points / 10)
    if nperseg < 4: nperseg = 4

    f, t, Sxx = signal.spectrogram(data_detrended, fs,
                                   nperseg=nperseg,
                                   noverlap=nperseg // 2)

    # 3. Algorithm Calculation (Log transformation)
    freq_split_idx = np.searchsorted(f, split_freq)
    total_energy = np.sum(Sxx, axis=0)
    high_freq_energy = np.sum(Sxx[freq_split_idx:, :], axis=0)

    energy_ratio = high_freq_energy / (total_energy + 1e-10)
    log_energy_ratio = np.log10(energy_ratio + 1e-10)

    # Convert positive input to negative threshold
    real_threshold = -abs(log_threshold_input)
    clean_indices = np.where(log_energy_ratio < real_threshold)[0]

    if len(clean_indices) > 0:
        # Find the longest continuous segment
        breaks = np.where(np.diff(clean_indices) > 1)[0]
        segments = np.split(clean_indices, breaks + 1)
        longest_segment = max(segments, key=len)
        start_cut_time = t[longest_segment[0]]
        end_cut_time = t[longest_segment[-1]]
    else:
        return None

    # 4. Data Slicing
    start_idx = int(start_cut_time * fs)
    end_idx = int(end_cut_time * fs)
    start_idx = max(0, start_idx)
    end_idx = min(len(raw_data), end_idx)

    # Length protection: discard if less than 1 second
    if (end_idx - start_idx) < fs:
        return None

    sliced_data = raw_data[start_idx:end_idx]

    return sliced_data


# ==========================================
# 2. Main Process: Generate PSD, Save Image & Save Model (.npz)
# ==========================================
def build_normal_pattern_model(folder_path, split_freq=5, log_threshold=1.4, dt=0.02, column_name='z-acceleration'):
    """
    Parameters:
    - log_threshold: Input positive number (e.g., 1.4), retains segments with noise ratio < 10^-1.4
    """
    # --- A. Data Collection ---
    search_path = os.path.join(folder_path, "*.csv")
    files = glob.glob(search_path)
    if not files: files = glob.glob(os.path.join(folder_path, "*.CSV"))

    print(f"--- Processing: {folder_path} (Files found: {len(files)}) ---")
    print(f"--- Filter Criteria: Log Threshold {log_threshold} (10^-{log_threshold}) ---")

    all_segments = []
    fs = 1.0 / dt

    for file_path in files:
        seg = get_clean_segment_log_direct(
            file_path,
            split_freq,
            log_threshold,
            column_name=column_name,
            dt=dt,
            plot=False
        )

        if seg is not None:
            # De-mean to center at zero
            seg = seg - np.mean(seg)
            all_segments.append(seg)

    print(f"Successfully extracted {len(all_segments)} valid segments from {len(files)} files.")

    if not all_segments:
        print("Error: No valid data extracted. Please check threshold settings or file path.")
        return

    # --- B. Frequency Domain Calculation (PSD) ---
    psd_list = []
    common_freqs = np.linspace(0, fs / 2, 200)  # 0-25Hz

    for segment in all_segments:
        nperseg = min(len(segment), 256)
        if nperseg < 2: continue
        f_raw, p_raw = welch(segment, fs, nperseg=nperseg)
        # Interpolate to common frequency axis
        p_interp = np.interp(common_freqs, f_raw, p_raw)
        psd_list.append(p_interp)

    psd_matrix = np.array(psd_list)
    mean_psd = np.mean(psd_matrix, axis=0)
    std_psd = np.std(psd_matrix, axis=0)
    upper_bound = mean_psd + 2 * std_psd

    # Get folder name for labeling
    folder_base_name = os.path.basename(os.path.normpath(folder_path))

    # ==========================================
    # 3. Save Model Data (.npz) - NEW FEATURE
    # ==========================================
    npz_dir = 'PSD_npz'
    if not os.path.exists(npz_dir):
        os.makedirs(npz_dir)
        print(f"Created directory: {npz_dir}")

    npz_filename = f"model_{folder_base_name}.npz"
    npz_path = os.path.join(npz_dir, npz_filename)

    np.savez(
        npz_path,
        freqs=common_freqs,        # X-axis
        mean_psd=mean_psd,         # Mean Pattern
        std_psd=std_psd,           # Standard Deviation
        upper_bound=upper_bound,   # Threshold Limit
        config=np.array([split_freq, log_threshold, dt]) # Save config for reference
    )
    print(f"✅ Model saved to: {os.path.abspath(npz_path)}")

    # ==========================================
    # 4. Plotting & Saving Image
    # ==========================================
    plt.figure(figsize=(10, 6))

    # Plot PSD
    plt.plot(common_freqs, mean_psd, color='#007acc', linewidth=2.5, label='Mean Pattern')
    plt.plot(common_freqs, upper_bound, color='#d62728', linestyle='--', label='Upper Limit (+2std)')
    plt.fill_between(common_freqs, 0, upper_bound, color='#007acc', alpha=0.1)

    # Titles and Labels
    plt.title(f'PSD Fingerprint - Source: {folder_base_name}\n(Threshold={log_threshold}, Split={split_freq}Hz)',
              fontweight='bold')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power Density (g²/Hz)')
    plt.xlim(0, 20)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()

    # --- Save Image Logic ---
    pic_dir = 'PSD_pics'
    if not os.path.exists(pic_dir):
        os.makedirs(pic_dir)
        print(f"Created directory: {pic_dir}")

    pic_filename = f"{folder_base_name}_PSD.png"
    pic_path = os.path.join(pic_dir, pic_filename)

    plt.savefig(pic_path, dpi=300, bbox_inches='tight')
    print(f"✅ Image saved to: {os.path.abspath(pic_path)}")
    # ------------------------

    plt.show()

    print("Chart Interpretation:")
    print(f"1. This is the standard spectral fingerprint for folder '{folder_base_name}'.")
    print("2. Blue solid line: Average energy distribution.")
    print("3. Red dashed line: Upper limit of normal fluctuation (+2 Std Dev).")


# ==========================================
# Execution Example
# ==========================================
folder_name = 'test-05L-normal'

if os.path.exists(folder_name):
    build_normal_pattern_model(
        folder_path=folder_name,
        split_freq=5,
        log_threshold=0.4,  # 20L/S->1.4 || 10L/S->0.8 || 5L/S->0.4 || Limit >=0.4
        column_name='z-acceleration'
    )
else:
    print(f"Folder '{folder_name}' does not exist.")