import time
import mujoco
import mujoco.viewer
from g1_paths import G1_SCENE
import numpy as np

# 读取可编辑的 G1 场景
spec = mujoco.MjSpec.from_file(str(G1_SCENE))
world = spec.worldbody
box = mujoco.mjtGeom.mjGEOM_BOX

# 创建桌面
table_top = 0.75
leg_height = table_top - 0.05

world.add_geom(
    name="table",
    type=box,
    pos=[0.60, 0, table_top - 0.025],
    size=[0.25, 0.45, 0.025],
    rgba=[0.65, 0.40, 0.22, 1]
)

# 创建四条桌腿
for x in (0.40, 0.80):
    for y in (-0.40, 0.40):
        world.add_geom(
            type=box,
            pos=[x, y, leg_height / 2],
            size=[0.025, 0.025, leg_height / 2]
        )

# 半长，单位米
half = 0.04

world.add_geom(
    name="cube",
    type=box,
    pos=[0.50, -0.15, table_top + half],
    size=[half, half, half],
    rgba=[0.95, 0.08, 0.06, 1]
)

# 编译模型
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# 获取右腕和方块的世界坐标
wrist_pos = data.body("right_wrist_yaw_link").xpos.copy()
cube_pos = data.geom("cube").xpos.copy()

print("右腕坐标:", wrist_pos)
print("方块坐标:", cube_pos)

# 计算位移向量
delta = cube_pos - wrist_pos

# 计算欧几里得距离
distance = np.sqrt(np.sum(delta ** 2))

print("位移向量:", delta)
print("直线距离:", distance)
print("方块中心 (m):", data.geom("cube").xpos)

shoulder = data.joint("right_shoulder_pitch_joint")
elbow = data.joint("right_elbow_joint")
ini_shoulder = shoulder.qpos[0]
ini_elbow = elbow.qpos[0]

min_distance = float("inf")
best_angle = None

for i, shoulder_angle in enumerate(np.linspace(0, -0.5, 101)):
    shoulder.qpos[0] = shoulder_angle

    for j, elbow_angle in enumerate(np.linspace(-1, 1.0, 101)):
        elbow.qpos[0] = elbow_angle

        mujoco.mj_forward(model, data)

        wrist_pos = data.body("right_wrist_yaw_link").xpos.copy()

        delta = cube_pos - wrist_pos
        distance = np.linalg.norm(delta)

        if distance < min_distance:
            min_distance = distance
            best_angle = (shoulder_angle, elbow_angle)

        if j % 20 == 0:
            print(f"angle: {shoulder_angle:.2f} {elbow_angle:.2f} rad | 距离: {distance * 100:.2f} cm")

#恢复初始姿态
shoulder.qpos[0] = ini_shoulder
elbow.qpos[0] = ini_elbow
mujoco.mj_forward(model, data)

# 显示场景
with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
        viewer.cam.lookat[:] = [0.30, 0, 0.66]
        viewer.cam.distance = 2.75
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -18

    if viewer.is_running() and best_angle is not None:
        for unsmooth_progress in np.linspace(0, 1, 101):
            progress = (3 * (unsmooth_progress**2) ) - (2 * (unsmooth_progress**3) )

            with viewer.lock():
                cur_shoulder = ini_shoulder + progress * (best_angle[0] - ini_shoulder)
                cur_elbow = ini_elbow + progress * (best_angle[1] - ini_elbow)
                shoulder.qpos[0] = cur_shoulder
                elbow.qpos[0] = cur_elbow
                mujoco.mj_forward(model, data)

            viewer.sync()
            time.sleep(0.01)

    print(f"best_shoulder: {best_angle[0]:.2f}, elbow_angle: {best_angle[1]:.2f}, distance: {min_distance * 100:.2f}")

    time.sleep(3)