import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal


# ==========================================
# 1. 辅助函数：加载模型
# ==========================================
def load_model(model_path):
    if not os.path.exists(model_path): return None
    data = np.load(model_path)
    return {
        'freqs': data['freqs'],
        'upper_bound': data['upper_bound'],
        'mean_psd': data['mean_psd'],
        'config': data['config']  # [split_freq, log_threshold, dt]
    }


# ==========================================
# 2. 核心函数：时域定位 + 全局对比
# ==========================================
def locate_anomaly_in_time(csv_path, model_path, column_name='z-acceleration',
                           window_sec=0.5, step_sec=0.1, anomaly_threshold=0.1):
    """
    Parameters:
    - anomaly_threshold: 异常报警阈值 (默认0.1)。
      如果 Fig 3 中的红色得分曲线超过这个值，就会判定为异常，并在 Fig 2 中高亮显示。
    """

    # --- A. 加载模型与数据 ---
    model = load_model(model_path)
    if model is None:
        print(f"Error: Model not found at {model_path}")
        return

    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        col_found = next((c for c in df.columns if c.lower() == column_name.lower()), None)
        if not col_found:
            print(f"Error: Column '{column_name}' not found.")
            return
        raw_data = df[col_found].dropna().values
    except Exception as e:
        print(f"Read Error: {e}")
        return

    # 从模型获取采样参数
    dt = model['config'][2]
    fs = 1.0 / dt

    # --- B. 计算全局 PSD (用于画第一张图) ---
    nperseg_global = min(len(raw_data), 256)
    f_global, p_global_raw = signal.welch(raw_data - np.mean(raw_data), fs, nperseg=nperseg_global)
    # 插值对齐
    p_global_interp = np.interp(model['freqs'], f_global, p_global_raw)

    # --- C. 滑动窗口计算 (用于画第三张图) ---
    n_window = int(window_sec * fs)
    n_step = int(step_sec * fs)

    if len(raw_data) < n_window:
        print("Data too short.")
        return

    time_points = []
    anomaly_scores = []

    print(f"Scanning time domain... (Window: {window_sec}s, Step: {step_sec}s, Threshold: {anomaly_threshold})")

    for i in range(0, len(raw_data) - n_window, n_step):
        segment = raw_data[i: i + n_window]
        segment = segment - np.mean(segment)  # 去均值

        # 计算小窗口 PSD
        f_seg, p_seg = signal.welch(segment, fs, nperseg=n_window)
        p_seg_interp = np.interp(model['freqs'], f_seg, p_seg)

        # 计算积分 (只算越界部分)
        diff = p_seg_interp - model['upper_bound']
        score = np.sum(np.maximum(diff, 0))

        center_time = (i + n_window / 2) * dt
        time_points.append(center_time)
        anomaly_scores.append(score)

    # --- D. 绘图 (三图合一) ---
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 12), sharex=False)

    # -----------------------------
    # 图 1: Global PSD Comparison (宏观频域)
    # -----------------------------
    ax0.plot(model['freqs'], model['mean_psd'], color='#007acc', alpha=0.5, label='Normal Mean')
    ax0.plot(model['freqs'], model['upper_bound'], color='#d62728', linestyle='--', label='Normal Limit')
    ax0.plot(model['freqs'], p_global_interp, color='black', linewidth=1.5, label='New Data (Global)')

    # 填充超标区域
    ax0.fill_between(model['freqs'], model['upper_bound'], p_global_interp,
                     where=(p_global_interp > model['upper_bound']),
                     color='red', alpha=0.3, label='Global Anomaly Area')

    ax0.set_title(f'[Fig 1] Global Frequency Spectrum: {os.path.basename(csv_path)}', fontweight='bold')
    ax0.set_ylabel('PSD Power')
    ax0.set_xlabel('Frequency (Hz)')
    ax0.set_xlim(0, 20)
    ax0.legend(loc='upper right', fontsize='small')
    ax0.grid(True, alpha=0.3)

    # -----------------------------
    # 图 2: Raw Time Series (原始时域)
    # -----------------------------
    time_axis_raw = np.arange(len(raw_data)) * dt
    ax1.plot(time_axis_raw, raw_data, 'k-', linewidth=0.8, alpha=0.8)
    ax1.set_title('[Fig 2] Raw Time Domain Signal', fontweight='bold')
    ax1.set_ylabel('Acceleration (g)')
    ax1.set_xlim(0, time_axis_raw[-1])
    ax1.grid(True, alpha=0.3)

    # -----------------------------
    # 图 3: Anomaly Score over Time (异常定位)
    # -----------------------------
    ax2.plot(time_points, anomaly_scores, 'r-', linewidth=1.5, label='Anomaly Score')
    ax2.fill_between(time_points, 0, anomaly_scores, color='red', alpha=0.2)

    # 使用输入的阈值参数绘制蓝线
    ax2.axhline(y=anomaly_threshold, color='blue', linestyle='--', alpha=0.6, label=f'Threshold ({anomaly_threshold})')

    ax2.set_title(f'[Fig 3] Local Anomaly Score (Threshold={anomaly_threshold})', fontweight='bold')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Score (Energy Breach)')
    ax2.set_xlim(0, time_axis_raw[-1])
    ax2.legend(loc='upper right', fontsize='small')
    ax2.grid(True, alpha=0.3)

    # --- 联动高亮 ---
    # 在图2中高亮标出图3中超过 anomaly_threshold 的时间段
    anomaly_times = np.array(time_points)[np.array(anomaly_scores) > anomaly_threshold]

    if len(anomaly_times) > 0:
        print(f"⚠️ Warning: Detected {len(anomaly_times)} anomalous time points above threshold {anomaly_threshold}")
        for t in anomaly_times:
            # 在图2 (原始波形) 上画红
            ax1.axvspan(t - step_sec / 2, t + step_sec / 2, color='red', alpha=0.05, lw=0)
    else:
        print("✅ No anomalies detected above the specified threshold.")

    plt.tight_layout()
    plt.show()


# ==========================================
# 运行示例
# ==========================================
csv_file = 'inflowpattern1.csv'
model_file = 'PSD_npz/model_test-20L-normal.npz'

if os.path.exists(csv_file) and os.path.exists(model_file):
    locate_anomaly_in_time(
        csv_path=csv_file,
        model_path=model_file,
        window_sec=0.4,  # 窗口大小
        # 检测短时冲击，采用小窗口0.4-0.6
        # 检测长时影响，采用大窗口1.0-2.0
        step_sec=0.04,  # 步长
        # 步长设置为窗口的10%，步长越小越精准
        anomaly_threshold=0.2  # <--- 在这里调整阈值！
    )
else:
    print("文件未找到")