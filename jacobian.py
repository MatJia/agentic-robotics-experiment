import mujoco
import numpy as np

from g1_paths import G1_SCENE

spec = mujoco.MjSpec.from_file(str(G1_SCENE))
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

wrist = data.body("right_wrist_yaw_link")
print("右腕初始位置 (m):", wrist.xpos)
print("模型自由度:", model.nv)

wrist_id = wrist.id
print("右腕 ID:", wrist_id)

jacp = np.zeros((3, model.nv))
mujoco.mj_jacBody(model, data, jacp, None, wrist_id)

shoulder_name = "right_shoulder_pitch_joint"
elbow_name = "right_elbow_joint"

shoulder_col = model.joint(shoulder_name).dofadr[0]
elbow_col = model.joint(elbow_name).dofadr[0]

J = jacp[:,[shoulder_col,elbow_col]]

print("肩、肘的位置雅可比矩阵 (m/rad):")
print(J)


dq = np.array([0.0, 0.01])

predicted_delta = J @ dq
print("预测位移 (mm):", predicted_delta * 1000)

start_pos = wrist.xpos.copy()
shoulder = data.joint(shoulder_name)
elbow = data.joint(elbow_name)
shoulder.qpos[0] += dq[0]
elbow.qpos[0] += dq[1]
mujoco.mj_forward(model, data)

actual_delta = wrist.xpos - start_pos
print("实际位移 (mm):", actual_delta * 1000)
print("预测误差的大小 (mm):", np.linalg.norm(predicted_delta - actual_delta) * 1000)
