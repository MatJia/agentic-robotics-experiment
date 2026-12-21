import mujoco
import numpy as np

from g1_paths import G1_SCENE

model = mujoco.MjModel.from_xml_path(str(G1_SCENE))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

wrist = data.body("right_wrist_yaw_link")
shoulder_name = "right_shoulder_pitch_joint"
elbow_name = "right_elbow_joint"
shoulder_col = model.joint(shoulder_name).dofadr[0]
elbow_col = model.joint(elbow_name).dofadr[0]

jacp = np.zeros((3, model.nv))
mujoco.mj_jacBody(model, data, jacp, None, wrist.id)
J = jacp[:, [shoulder_col, elbow_col]]

desired_delta = np.array([0.0, 0.0, -0.3])
print("期望右腕位移 [x, y, z] (mm):", desired_delta * 1000)
print("J 的形状:", J.shape)

J_pinv = np.linalg.pinv(J)
print("伪逆的形状:", J_pinv.shape)

dq = J_pinv @ desired_delta
print("肩、肘角度增量 [肩, 肘] (rad):", dq)

start_pos = wrist.xpos.copy()
data.joint(shoulder_name).qpos[0] += dq[0]
data.joint(elbow_name).qpos[0] += dq[1]
mujoco.mj_forward(model, data)

actual_delta = wrist.xpos - start_pos
print("实际右腕位移 [x, y, z] (mm):", np.round(actual_delta * 1000, 4))
print(f"距目标还差 {np.linalg.norm(desired_delta - actual_delta) * 1000:.4f} mm")
