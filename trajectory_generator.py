"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points.
"""

"""
Trajectory Generator based on B-Spline
Optimized for smooth 3D transitions and avoiding stiff inflection points.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev


class TrajectoryGenerator:
    def __init__(self):
        # 平均速度，用于估算时间轴
        self.avg_speed = 2.0

    def generate_trajectory(self, path, total_time=None):

        if path is None or len(path) < 3:
            print("Path is too short to generate a B-spline trajectory.")
            return None, None, None

        # 1. 数据预处理：去重

        path = np.array(path)
        unique_path = [path[0]]
        for i in range(1, len(path)):
            if np.linalg.norm(path[i] - path[i - 1]) > 1e-3:
                unique_path.append(path[i])
        path = np.array(unique_path)


        points = path.T

        # 2. B样条插值/拟合 (Core Logic)
        # k=3: 三次 B 样条 (保证二阶导数连续，即加速度连续)

        try:


            tck, u = splprep(points, k=3, s=0.5)
        except Exception as e:
            print(f"B-spline generation failed: {e}")
            # 回退方案：如果点太少导致样条失败，使用简单的线性插值
            return self._fallback_linear(path)

        # 3. 生成密集轨迹点
        # u_new 是参数空间，从 0 到 1
        u_new = np.linspace(0, 1, num=500)
        new_points = splev(u_new, tck)

        # 整理输出数据
        traj_dense = np.array(new_points).T  # Shape: (500, 3)

        # 4. 处理时间轴
        # 计算轨迹总长度
        diffs = np.diff(traj_dense, axis=0)
        segment_dists = np.linalg.norm(diffs, axis=1)
        total_distance = np.sum(segment_dists)

        # 如果未指定总时间，则根据平均速度计算
        if total_time is None:
            total_time = total_distance / self.avg_speed

        time_dense = np.linspace(0, total_time, len(traj_dense))

        # 估算原始路径点对应的时间 (用于画图对齐)

        path_time = u * total_time

        # 5. 绘图
        self.plot_trajectory(time_dense, traj_dense, path_time, path)

        return time_dense, traj_dense, path_time

    def _fallback_linear(self, path):
        """当样条生成失败时的备用方案（直线连接）"""
        print("Using linear fallback.")
        dists = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total_dist = np.sum(dists)
        total_time = total_dist / self.avg_speed
        time_dense = np.linspace(0, total_time, len(path))
        return time_dense, path, time_dense

    def plot_trajectory(self, t_dense, traj_dense, t_path, path):
        fig, axs = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

        labels = ['x', 'y', 'z']
        colors = ['r', 'g', 'b']

        axs[0].set_title('Optimized Trajectory Time Histories (B-Spline)')

        for i in range(3):
            # 绘制平滑轨迹
            axs[i].plot(t_dense, traj_dense[:, i],
                        label=f'Smooth {labels[i]}(t)',
                        color=colors[i], linewidth=2.5)

            # 绘制原始 A* 路径点

            axs[i].scatter(t_path, path[:, i],
                           label='A* Waypoints',
                           color='k', marker='x', s=40, alpha=0.6)

            axs[i].set_ylabel(f'{labels[i]} (m)')
            axs[i].legend(loc='upper left')
            axs[i].grid(True, linestyle='--', alpha=0.7)

        axs[2].set_xlabel('Time (s)')
        plt.tight_layout()
        plt.show()