import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import pandas as pd


def get_clean_segment_entropy(file_path, entropy_threshold=0.6, smooth_window=10, column_name='z-acceleration',
                              dt=0.02):
    """
    基于【谱熵 (Spectral Entropy)】自动截取有效数据片段。
    谱熵越低，代表信号越"有序"（正常波动）；谱熵越高，代表信号越"混乱"（噪声/撞击）。

    参数:
    - entropy_threshold: 谱熵阈值 (0~1)。建议 0.5 ~ 0.7。越小越严苛。
    - smooth_window: 平滑窗口大小 (帧数)。用于消除瞬间抖动，解决"敏感度"问题。建议 5~20。
    """
    # 1. 读取数据
    fs = 1.0 / dt
    try:
        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()
        if column_name not in df.columns:
            # 简单的列名容错
            cols_lower = [c.lower() for c in df.columns]
            if column_name.lower() in cols_lower:
                column_name = df.columns[cols_lower.index(column_name.lower())]
            else:
                print(f"列名 {column_name} 不存在")
                return None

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

    # 3. 计算 归一化谱熵 (Normalized Spectral Entropy)
    # ---------------------------------------------------------
    # a. 获取功率谱 (幅度平方)
    Pxx = np.abs(Sxx) ** 2

    # b. 归一化每一列，使其成为概率分布 (PMF)
    # 每一列的总和
    Pxx_sum = np.sum(Pxx, axis=0, keepdims=True)
    # 避免除以0
    P_norm = Pxx / (Pxx_sum + 1e-12)

    # c. 计算熵 H = -sum(p * log2(p))
    # 使用 log2 是因为信息论习惯，加 1e-12 避免 log(0)
    raw_entropy = -np.sum(P_norm * np.log2(P_norm + 1e-12), axis=0)

    # d. 归一化到 0~1 之间
    # 理论最大熵是 log2(N_freq_bins)，即完全均匀分布(白噪声)时的熵
    max_possible_entropy = np.log2(len(f))
    norm_entropy = raw_entropy / max_possible_entropy

    # e. 【关键改进】平滑处理 (Smoothing)
    # 使用移动平均来消除瞬间的波动，降低敏感度
    if smooth_window > 1:
        # 使用 'valid' 模式卷积，然后填充边缘以保持长度一致
        window = np.ones(smooth_window) / smooth_window
        entropy_smoothed = np.convolve(norm_entropy, window, mode='same')
    else:
        entropy_smoothed = norm_entropy

    # ---------------------------------------------------------

    # 4. 寻找最长有效片段 (逻辑保持不变)
    # 我们想要的是 有序信号 -> 低熵 -> entropy < threshold
    clean_indices = np.where(entropy_smoothed < entropy_threshold)[0]

    start_cut_time = 0
    end_cut_time = 0

    if len(clean_indices) > 0:
        # 断点检测
        breaks = np.where(np.diff(clean_indices) > 1)[0]
        segments = np.split(clean_indices, breaks + 1)
        # 选最长
        longest_segment = max(segments, key=len)

        start_cut_time = t[longest_segment[0]]
        end_cut_time = t[longest_segment[-1]]
    else:
        print("警告: 数据整体熵值过高（过于混乱），未找到符合阈值的片段。")
        end_cut_time = total_duration

    # 5. 数据切片
    start_idx = int(start_cut_time * fs)
    end_idx = int(end_cut_time * fs)
    start_idx = max(0, start_idx)
    end_idx = min(len(raw_data), end_idx)
    sliced_data = raw_data[start_idx:end_idx]

    # 6. 绘图
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

    # --- 图1: 时域 ---
    ax1.plot(time_axis_raw, raw_data, color='#1f77b4', linewidth=1.5, alpha=0.6, label='Original')
    if len(sliced_data) > 0:
        cut_time_axis = np.linspace(start_cut_time, end_cut_time, len(sliced_data))
        ax1.plot(cut_time_axis, sliced_data, color='green', linewidth=1.5, label='Kept Segment')
    ax1.set_title(f'1. Time Domain (Entropy-based Selection)', fontweight='bold')
    ax1.set_ylabel('Amplitude')
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.legend(loc='upper right')

    # --- 图2: 时频图 ---
    Sxx_log = 10 * np.log10(np.abs(Sxx) + 1e-10)
    pcm = ax2.pcolormesh(t, f, Sxx_log, shading='gouraud', cmap='jet')
    ax2.set_title('2. STFT Spectrogram', fontweight='bold')
    ax2.set_ylabel('Frequency (Hz)')
    ax2.axvline(x=start_cut_time, color='red', linestyle='--', linewidth=2)
    ax2.axvline(x=end_cut_time, color='red', linestyle='--', linewidth=2)
    fig.colorbar(pcm, ax=ax2, label='dB')

    # --- 图3: 谱熵曲线 (关键看这里) ---
    # 画原始熵（灰色，淡）
    ax3.plot(t, norm_entropy, color='gray', alpha=0.4, linewidth=1, label='Raw Entropy (Noisy)')
    # 画平滑后的熵（黑色，粗）
    ax3.plot(t, entropy_smoothed, color='blue', linewidth=2, label=f'Smoothed Entropy (Window={smooth_window})')

    ax3.axhline(y=entropy_threshold, color='red', linestyle='--', label=f'Threshold {entropy_threshold}')

    # 填充有效区
    ax3.fill_between(t, 0, 1, where=(entropy_smoothed < entropy_threshold), color='green', alpha=0.1,
                     label='Valid Regions (Low Disorder)')
    # 高亮最终选中区
    ax3.axvspan(start_cut_time, end_cut_time, color='green', alpha=0.2, label='Final Selected Segment')

    ax3.set_title('3. Normalized Spectral Entropy (0=Pure Order, 1=Pure Chaos)', fontweight='bold')
    ax3.set_ylabel('Normalized Entropy')
    ax3.set_xlabel('Time (s)')
    ax3.set_ylim(0, 1.05)
    ax3.legend(loc='lower right', ncol=2, fontsize='small')

    plt.tight_layout()
    plt.show()

    print(f"截取范围: {start_cut_time:.2f}s - {end_cut_time:.2f}s")
    return sliced_data

# --- 使用示例 ---
# 注意：现在不需要传入 split_freq 了
# 参数调整建议：
# entropy_threshold: 0.5 到 0.7 之间尝试。越低要求的片段越"纯净"。
# smooth_window: 10 左右。如果觉得还是太敏感，就加大到 20。

file_path = 'test-20L-normal/Accelerometer_20250729-125142773.csv'
data = get_clean_segment_entropy(file_path, entropy_threshold=0.2, smooth_window=1)