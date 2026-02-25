# sewer-spectral-anomaly-flow-acceleration
Detects sewer flow anomalies from surface sensor acceleration data. It extracts normal frequency fingerprints (PSD via STFT) across various flow rates. A sliding window converts new data to the frequency domain for baseline comparison. Finally, detected anomalous segments are visualized directly on the original time-series line chart.


# 🌊 Sewer Spectral Anomaly: Flow Acceleration

[![Python](https://img.shields.io/badge/python-3.x-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**`sewer-spectral-anomaly-flow-acceleration`** is a Python-based framework designed to detect operational anomalies in sewer systems by analyzing flow acceleration data in the frequency domain. 

The pipeline extracts **normal spectral fingerprints** (PSD via STFT) under varying flow rates. For continuous monitoring, it uses a **sliding-window approach** on new data to convert it into the frequency domain, compares it against the established baselines to detect anomalies, and **visualizes the anomalous segments** directly on the original time-series plot.

## 📂 Repository Contents

* `pattern_get.py` — **Normal Pattern Extraction:** Builds frequency-domain fingerprints (PSD features) from normal datasets under different flow rates.
* `anomaly_detect.py` — **Anomaly Detection:** Applies a sliding-window to transform incoming data to the frequency domain and compares it with normal fingerprints to flag anomalous segments.
* `stft1.py` — Core utilities for Short-Time Fourier Transform (STFT) and frequency-domain conversion.
* `entropy.py` — Calculates entropy-based features (e.g., spectral entropy) to quantify the irregularity of frequency-domain signals.
* `h-acceleration.py` — Helper script for acceleration data preprocessing (e.g., handling spatial axes, magnitude calculation, and filtering).
* `normalpattern1.csv` — Example dataset representing baseline flow acceleration.

## 📊 Data Format

Input datasets should be provided in `.csv` format containing timestamp and 3-axis acceleration data from the water surface sensor. 

Example (`normalpattern1.csv`):

| time | x-acceleration | y-acceleration | z-acceleration |
| :--- | :--- | :--- | :--- |
| 0.000 | 0.469 | -0.068 | 1.099 |
| 0.020 | 0.575 | -0.058 | 0.991 |

## ⚙️ Core Methodology

### 1. Normal Pattern Extraction (Fingerprinting)
By utilizing acceleration time-series data collected by water surface sensors under various normal flow rates, we apply the **Short-Time Fourier Transform (STFT)** to calculate their **Power Spectral Density (PSD)**. This process establishes robust frequency-domain fingerprints that represent the baseline "normal" behaviors of the sewer flow.

### 2. Anomaly Pattern Detection
New incoming data (which may contain anomalies) is processed using a **sliding window approach**. Each window of time-series data is converted into the frequency domain and compared against the previously established normal spectral fingerprints. By measuring the spectral deviation, the system identifies whether anomalous segments exist within the stream.

### 3. Time-Series Visualization
Finally, the algorithm maps the detected frequency-domain anomalies back to the time domain. These anomalous segments are visually highlighted directly on the **original time-series line chart**, providing an intuitive visualization of exactly when and where the flow acceleration deviated from normal patterns.

## 🚀 Quick Start

### Installation

Clone the repository and install the required scientific computing packages:

```bash
git clone https://github.com/YOUR_USERNAME/sewer-spectral-anomaly-flow-acceleration.git
cd sewer-spectral-anomaly-flow-acceleration
pip install numpy pandas scipy matplotlib
```

### Usage Workflow

1. **Prepare Data:** Place your baseline training data (`normalpattern1.csv`, etc.) and testing data into a `data/` directory.
2. **Extract Baselines:** Run the pattern extraction script to generate normal spectral fingerprints.
   ```bash
   python pattern_get.py
   ```
3. **Detect Anomalies:** Run the anomaly detection script on your test data to identify and visualize anomalies.
   ```bash
   python anomaly_detect.py
   ```

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## 📄 License
This project is licensed under the MIT License.
