import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import pandas as pd


def get_clean_segment_log_direct(file_path, split_freq, log_threshold_input, column_name='z-acceleration', dt=0.02):
    """
    基于 STFT 能量占比（对数标度）自动截取有效数据片段。
    直接输入对数阈值（Magnitude）。

    参数:
    - log_threshold_input: 输入正数，代表 10 的负指数。
      例如输入 1.4，代表阈值线设在 -1.4 (对应线性比值约为 0.04)。
      输入 2.0，代表阈值线设在 -2.0 (对应线性比值 0.01)。
      【数值越大，筛选条件越严苛】。
    """
    # 1. 读取数据
    fs = 1.0 / dt
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()
        raw_data = df[column_name].values
        raw_data = raw_data[~np.isnan(raw_data)]
    except Exception as e:
        print(f"读取文件失败: {e}")
        return None

    n_points = len(raw_data)
    total_duration = (n_points - 1) * dt
    time_axis_raw = np.linspace(0, total_duration, n_points)

    # 2. 计算 STFT
    data_detrended = raw_data - np.mean(raw_data)
    nperseg = int(n_points / 10)
    if nperseg < 4: nperseg = 4

    f, t, Sxx = signal.spectrogram(data_detrended, fs,
                                   nperseg=nperseg,
                                   noverlap=nperseg // 2)

    # 3. 算法计算 (对数变换)
    # ---------------------------------------------------------
    freq_split_idx = np.searchsorted(f, split_freq)
    total_energy = np.sum(Sxx, axis=0)
    high_freq_energy = np.sum(Sxx[freq_split_idx:, :], axis=0)

    # 计算比率并转为 log10
    energy_ratio = high_freq_energy / (total_energy + 1e-10)
    log_energy_ratio = np.log10(energy_ratio + 1e-10)

    # --- [关键修改] 处理用户输入的对数阈值 ---
    # 用户输入 1.4 -> 转换为 -1.4
    # 用户输入 -1.4 -> 保持 -1.4 (为了容错)
    real_threshold = -abs(log_threshold_input)

    # 筛选条件：Log值 < 阈值 (即比值更小，更干净)
    clean_indices = np.where(log_energy_ratio < real_threshold)[0]
    # ---------------------------------------------------------

    start_cut_time = 0
    end_cut_time = 0

    if len(clean_indices) > 0:
        # 寻找最长连续片段
        breaks = np.where(np.diff(clean_indices) > 1)[0]
        segments = np.split(clean_indices, breaks + 1)
        longest_segment = max(segments, key=len)
        start_cut_time = t[longest_segment[0]]
        end_cut_time = t[longest_segment[-1]]
    else:
        min_val = np.min(log_energy_ratio)
        print(f"警告: 未找到满足条件的片段。")
        print(f"当前设置阈值: {real_threshold} (10^{real_threshold:.1f})")
        print(f"数据中最干净部分的 Log 值约为: {min_val:.2f}")
        end_cut_time = total_duration

    # 4. 数据切片
    start_idx = int(start_cut_time * fs)
    end_idx = int(end_cut_time * fs)
    start_idx = max(0, start_idx)
    end_idx = min(len(raw_data), end_idx)
    sliced_data = raw_data[start_idx:end_idx]

    # 5. 绘图
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # --- 图1: 时域 ---
    ax1.plot(time_axis_raw, raw_data, color='#1f77b4', linewidth=1.5, alpha=0.6, label='Original')
    if len(sliced_data) > 0:
        cut_time_axis = np.linspace(start_cut_time, end_cut_time, len(sliced_data))
        ax1.plot(cut_time_axis, sliced_data, color='green', linewidth=1.5, label='Kept Segment')
    ax1.set_title(f'1. Time Domain (Kept: {start_cut_time:.2f}s - {end_cut_time:.2f}s)', fontweight='bold')
    ax1.set_ylabel('Amplitude (g)')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.axvline(x=start_cut_time, color='red', linestyle='--', linewidth=2)
    ax1.axvline(x=end_cut_time, color='red', linestyle='--', linewidth=2)
    ax1.legend(loc='upper right')

    # --- 图2: 时频图 ---
    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    pcm = ax2.pcolormesh(t, f, Sxx_db, shading='gouraud', cmap='jet')
    ax2.set_title('2. STFT Spectrogram', fontweight='bold')
    ax2.set_ylabel('Frequency (Hz)')
    ax2.axhline(y=split_freq, color='white', linestyle=':', linewidth=1.5, label=f'Split {split_freq}Hz')
    ax2.axvline(x=start_cut_time, color='red', linestyle='--', linewidth=2)
    ax2.axvline(x=end_cut_time, color='red', linestyle='--', linewidth=2)
    fig.colorbar(pcm, ax=ax2, orientation='vertical', label='dB')

    # --- 图3: Log Ratio 曲线 ---
    ax3.plot(t, log_energy_ratio, 'k-', linewidth=1.5, label='Log Energy Ratio')

    # 画阈值线
    ax3.axhline(y=real_threshold, color='red', linestyle='--', linewidth=2,
                label=f'Threshold: -{abs(log_threshold_input)}')

    ax3.set_title(f'3. Log10 Ratio Criterion (Cutoff at 10^-{abs(log_threshold_input)})', fontweight='bold')
    ax3.set_ylabel('Log10(Ratio)')
    ax3.set_xlabel('Time (s)')

    # 填充有效区域
    ax3.fill_between(t, np.min(log_energy_ratio), real_threshold,
                     where=(log_energy_ratio < real_threshold),
                     color='green', alpha=0.1, label='Valid Regions')
    ax3.axvspan(start_cut_time, end_cut_time, color='green', alpha=0.2, label='Selected Main Segment')

    # 右侧辅助坐标轴 (线性参考)
    ax3_right = ax3.twinx()
    ylim_log = ax3.get_ylim()
    ax3_right.set_ylim(ylim_log)
    # 构造刻度：从 -2.0 (0.01) 到 -0.3 (0.5)
    ticks_log = np.array([-2.0, -1.7, -1.4, -1.0, -0.5])
    ticks_linear = [f"{10 ** x:.3f}" for x in ticks_log]
    ax3_right.set_yticks(ticks_log)
    ax3_right.set_yticklabels(ticks_linear)
    ax3_right.set_ylabel('Linear Ratio (Reference)')

    ax3.legend(loc='upper right')
    ax3.grid(True, linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.show()

    print(f"截取时间: {start_cut_time:.2f}s 到 {end_cut_time:.2f}s")
    print(f"设定 Log 阈值: {real_threshold} (即线性比例 < {10 ** real_threshold:.4f})")

    return sliced_data


# --- 使用示例 ---
# 现在的 log_threshold_input = 1.4，意味着实际上是 -1.4
sliced_data = get_clean_segment_log_direct('test-05L-normal/Accelerometer_20250729-115006378.csv', 5, 0.4,
                                           column_name='z-acceleration', dt=0.02)