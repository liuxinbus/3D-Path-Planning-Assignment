"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""

import numpy as np
import math
import heapq

class PathPlanner:
    def __init__(self, env):
        self.env = env
        # 设定搜索步长（分辨率），步长越小路径越精确，但计算时间越长
        # 建议设置为 0.5 到 1.0 之间
        self.resolution = 0.5

    def plan(self, start, goal):
        """
        使用 A* 算法规划从 start 到 goal 的路径
        :param start: 起点坐标 (x, y, z)
        :param goal: 终点坐标 (x, y, z)
        :return: 路径点列表 [[x1, y1, z1], [x2, y2, z2], ...]
        """
        # 确保输入是 tuple 类型，方便作为字典的 key
        start_node = tuple(start)
        goal_node = tuple(goal)

        # 1. 初始化 Open List (优先队列)，存储 (f_score, g_score, current_node)
        # f_score = g_score + h_score
        open_list = []
        heapq.heappush(open_list, (0, 0, start_node))

        # 2. 初始化 Closed Set (记录已访问节点)
        closed_set = set()

        # 3. 记录路径来源，用于回溯路径: came_from[current] = parent
        came_from = {}

        # 4. 记录从起点到当前点的代价 g_score
        g_score = {start_node: 0}

        # 定义 26 个邻域方向 (在三维空间中向周围移动)
        # 包括上下左右前后以及对角线方向
        motions = [
            (dx, dy, dz)
            for dx in [-1, 0, 1]
            for dy in [-1, 0, 1]
            for dz in [-1, 0, 1]
            if not (dx == 0 and dy == 0 and dz == 0)
        ]

        print("Path planning started (A*)...")

        while open_list:
            # 取出 f_score 最小的节点
            _, current_g, current = heapq.heappop(open_list)

            # --- 终止条件判断 ---
            # 如果当前节点与目标点的距离小于步长，视为到达目标
            dist_to_goal = math.sqrt(
                (current[0] - goal_node[0])**2 +
                (current[1] - goal_node[1])**2 +
                (current[2] - goal_node[2])**2
            )

            if dist_to_goal < self.resolution:
                print("Goal reached!")
                path = self._reconstruct_path(came_from, current, goal_node)
                return np.array(path)

            # 如果节点已访问过，跳过
            if current in closed_set:
                continue
            closed_set.add(current)

            # --- 扩展邻居节点 ---
            for dx, dy, dz in motions:
                # 计算邻居坐标
                neighbor = (
                    current[0] + dx * self.resolution,
                    current[1] + dy * self.resolution,
                    current[2] + dz * self.resolution
                )

                # --- 碰撞与边界检测 ---
                # 注意：is_collide 和 is_outside 通常需要 numpy array 输入
                neighbor_np = np.array(neighbor)

                # 如果越界，跳过
                if self.env.is_outside(neighbor_np):
                    continue

                # 如果碰撞，跳过
                if self.env.is_collide(neighbor_np):
                    continue

                # --- 计算代价 ---
                # 移动代价 = 步长 * 方向向量长度 (直走是1，对角线是sqrt(2)或sqrt(3))
                move_cost = math.sqrt(dx**2 + dy**2 + dz**2) * self.resolution
                tentative_g = current_g + move_cost

                # 如果发现了更短的路径到达该邻居，更新信息
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g

                    # 启发式函数 h(n): 当前点到目标的欧氏距离
                    h_score = math.sqrt(
                        (neighbor[0] - goal_node[0])**2 +
                        (neighbor[1] - goal_node[1])**2 +
                        (neighbor[2] - goal_node[2])**2
                    )
                    f_score = tentative_g + h_score

                    heapq.heappush(open_list, (f_score, tentative_g, neighbor))

        print("Failed to find a path.")
        return np.array([])

    def _reconstruct_path(self, came_from, current, goal_node):
        """
        从终点回溯到起点，构建路径
        """
        path = [list(goal_node)] # 先加入精确的目标点
        if current != goal_node:
             path.append(list(current)) # 加入最后搜索到的那个接近目标的点

        while current in came_from:
            current = came_from[current]
            path.append(list(current))

        # 将路径反转（从起点到终点）
        return path[::-1]

#