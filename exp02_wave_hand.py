from g1_paths import G1_SCENE
import mujoco
import mujoco.viewer
import time

# 加载机器人模型
print("加载场景:", G1_SCENE)
model = mujoco.MjModel.from_xml_path(str(G1_SCENE))

# 创建仿真数据
data = mujoco.MjData(model)

# 读取机器人参数
print("控制输入数 nu:", model.nu)
print("系统自由度 nv:", model.nv)
print("位置参数维度 nq:", model.nq)

import math
import time

# 定义机器人技能：挥手
def wave_hand(t):

    # 计算抬手进度
    u = max(0.0, min(1.0, (t - 1) / 2, (7 - t) / 2))
    lift = u * u * (3 - 2 * u)

    # 计算挥手进度
    swing = 0.0

    if 3 <= t < 5:
        swing = (1 - math.cos(2 * math.pi * (t - 3))) / 2

    # 返回各个关节的目标角度
    return {
        "right_shoulder_pitch_joint": -1.0 * lift,
        "right_shoulder_roll_joint": -0.4 * lift,
        "right_elbow_joint": -0.65 * lift,
        "right_shoulder_yaw_joint": -0.15 * swing,
        "right_wrist_yaw_joint": -0.50 * swing,
    }


# 启动仿真
with mujoco.viewer.launch_passive(model, data) as viewer:

    # 设置镜头
    with viewer.lock():
        viewer.cam.lookat[:] = [0, 0, 0.8]
        viewer.cam.distance = 2.4
        viewer.cam.azimuth = 150
        viewer.cam.elevation = -12

    while viewer.is_running():

        start = time.perf_counter()

        # 调用挥手技能
        for name, angle in wave_hand(data.time).items():
            data.actuator(name).ctrl[0] = angle

        # 推进仿真
        mujoco.mj_step(model, data)
        viewer.sync()

        # 自动结束
        if data.time >= 8:
            time.sleep(1)
            break

        # 控制仿真速度
        elapsed = time.perf_counter() - start
        time.sleep(max(0, model.opt.timestep - elapsed))