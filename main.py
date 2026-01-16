from flight_environment import FlightEnvironment

env = FlightEnvironment(50)
start = (1,2,0)
goal = (18,18,3)

# --------------------------------------------------------------------------------------------------- #
# Call your path planning algorithm here. 
# The planner should return a collision-free path and store it in the variable `path`. 
# `path` must be an N×3 numpy array, where:
#   - column 1 contains the x-coordinates of all path points
#   - column 2 contains the y-coordinates of all path points
#   - column 3 contains the z-coordinates of all path points
# This `path` array will be provided to the `env` object for visualization.

path = [[0,0,0],[1,1,1],[2,2,2],[3,3,3]]

# --------------------------------------------------------------------------------------------------- #


env.plot_cylinders(path)


# --------------------------------------------------------------------------------------------------- #
#   Call your trajectory planning algorithm here. The algorithm should
#   generate a smooth trajectory that passes through all the previously
#   planned path points.
#
#   After generating the trajectory, plot it in a new figure.
#   The figure should contain three subplots showing the time histories of
#   x, y, and z respectively, where the horizontal axis represents time (in seconds).
#
#   Additionally, you must also plot the previously planned discrete path
#   points on the same figure to clearly show how the continuous trajectory
#   follows these path points.




# --------------------------------------------------------------------------------------------------- #



# You must manage this entire project using Git. 
# When submitting your assignment, upload the project to a code-hosting platform 
# such as GitHub or GitLab. The repository must be accessible and directly cloneable. 
#
# After cloning, running `python3 main.py` in the project root directory 
# should successfully execute your program and display:
#   1) the 3D path visualization, and
#   2) the trajectory plot.
#
# You must also include the link to your GitHub/GitLab repository in your written report.
from flight_environment import FlightEnvironment
from path_planner import PathPlanner
from trajectory_generator import TrajectoryGenerator
import numpy as np
import matplotlib.pyplot as plt

# 初始化环境
# obs_num=50 表示随机生成50个障碍物
env = FlightEnvironment(50)

# 定义起点和终点
start = (1, 2, 0)
goal = (18, 18, 3)

# --------------------------------------------------------------------------------------------------- #
# Step 1: 路径规划 (Path Planning)
# 调用 PathPlanner 生成无碰撞路径
# --------------------------------------------------------------------------------------------------- #
print("Step 1: Planning discrete path (A*)...")
planner = PathPlanner(env)
path = planner.plan(start, goal)

if path is None or len(path) == 0:
    print("Failed to find a path. Please restart to generate a new map.")

    path = np.array([])
else:
    print(f"Path found! Waypoints count: {len(path)}")

# --------------------------------------------------------------------------------------------------- #
# Step 2: 3D环境可视化
# 绘制障碍物和离散路径
# --------------------------------------------------------------------------------------------------- #
print("Step 2: Plotting 3D environment...")
print(">> Close the 3D window to continue to trajectory generation.")
env.plot_cylinders(path)

# --------------------------------------------------------------------------------------------------- #
# Step 3: 轨迹生成 (Trajectory Generation)
# 生成平滑轨迹并绘制 x-t, y-t, z-t 图
# --------------------------------------------------------------------------------------------------- #

if len(path) > 1:
    print("Step 3: Generating smooth trajectory...")

    # 实例化轨迹生成器
    traj_gen = TrajectoryGenerator()



    time_dense, traj_dense, path_time = traj_gen.generate_trajectory(path)

    print("Trajectory generation complete.")
else:
    print("Skipping trajectory generation (Path invalid).")