import os
import pandas as pd
import numpy as np


def process_acceleration_files(folder_name):
    """
    遍历指定文件夹下的所有CSV文件，检查加速度列，
    并计算水平合加速度(h-acceleration)添加到新列中。

    Args:
        folder_name (str): 包含CSV文件的文件夹路径
    """
    # 检查文件夹是否存在
    if not os.path.exists(folder_name):
        print(f"错误: 文件夹 '{folder_name}' 不存在。")
        return

    # 获取文件夹内所有csv文件
    files = [f for f in os.listdir(folder_name) if f.endswith('.csv')]

    if not files:
        print(f"在 '{folder_name}' 中没有找到CSV文件。")
        return

    print(f"开始处理 '{folder_name}' 下的 {len(files)} 个文件...\n")

    for file in files:
        file_path = os.path.join(folder_name, file)

        try:
            # 读取CSV文件
            # header=0 表示第一行是表头
            # index_col=0 表示第一列是索引(index)
            df = pd.read_csv(file_path, index_col=0)

            # 标准化列名（去除可能存在的首尾空格，防止'x-acceleration '这种情况）
            df.columns = df.columns.str.strip()

            # 1. 检查必要列是否存在
            required_cols = ['x-acceleration', 'y-acceleration', 'z-acceleration']
            missing_cols = [col for col in required_cols if col not in df.columns]

            if missing_cols:
                print(f"[跳过] 文件: {file} - 缺少必要列: {missing_cols}")
                continue

            # 2. 检查是否已存在 h-acceleration
            if 'h-acceleration' in df.columns:
                print(f"[跳过] 文件: {file} - 'h-acceleration' 列已存在")
                continue

            # 3. 计算水平合加速度
            # 公式: sqrt(x^2 + y^2)
            # 使用 numpy 进行向量化计算，速度更快
            df['h-acceleration'] = np.sqrt(
                df['x-acceleration'] ** 2 + df['y-acceleration'] ** 2
            )

            # 4. 原位保存
            # index=True 保留原来的索引列
            df.to_csv(file_path, index=True)
            print(f"[成功] 文件: {file} - 已添加 'h-acceleration' 并保存")

        except Exception as e:
            print(f"[错误] 处理文件 {file} 时发生异常: {e}")

    print("\n所有文件处理完毕。")

# --- 使用示例 ---
# 确保你的环境中有 'test-05L-normal' 这个文件夹，或者修改为实际路径
process_acceleration_files('test-20L-normal')