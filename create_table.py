import time
import mujoco
import mujoco.viewer
from g1_paths import G1_SCENE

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

print("方块中心 (m):", data.geom("cube").xpos)

# 显示场景
with mujoco.viewer.launch_passive(model, data) as viewer:

    with viewer.lock():
        viewer.cam.lookat[:] = [0.30, 0, 0.66]
        viewer.cam.distance = 2.75
        viewer.cam.azimuth = 125
        viewer.cam.elevation = -18

    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)