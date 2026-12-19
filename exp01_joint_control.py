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

# 指定需要控制的关节
shoulder = "right_shoulder_pitch_joint"
elbow = "right_elbow_joint"
next_report = 3

# 阻尼缩放系数
factor = 1

# 获取右肩执行器编号
aid = model.actuator(shoulder).id

# 调整右肩执行器的阻尼
model.actuator_biasprm[aid, 2] *= factor

samples = []
end = 6.5

# 启动由 Python 控制的仿真窗口
with mujoco.viewer.launch_passive(model, data) as viewer:

    # 设置初始镜头
    with viewer.lock():
        viewer.cam.lookat[:] = [0, 0, 0.8]
        viewer.cam.distance = 2.4
        viewer.cam.azimuth = 150
        viewer.cam.elevation = -12

    # 仿真循环
    while viewer.is_running():
        start = time.perf_counter()

        # 等待1秒，然后用2秒平滑抬起右臂
        u = min(1.0, max(0.0, (data.time - 1.0) / 2.0))
        target = -0.5 * u**2 * (3 - 2 * u)

        # 发送控制指令
        data.actuator(shoulder).ctrl[0] = (
            target if data.time < 6.0 else -0.4
        )
        data.actuator(elbow).ctrl[0] = target

        # 推进物理仿真
        mujoco.mj_step(model, data)

        # 刷新画面
        viewer.sync()
        if data.time > 6.0 and end <= 8.0:

            samples.append(data.joint(shoulder).qpos[0])

            if data.time >= end:

                amplitude = max(samples) - min(samples)

                print(
                    f"{end-0.5:.1f}–{end:.1f} s "
                    f"右肩峰峰值 {amplitude:.5f} rad"
                )

                samples.clear()
                end += 0.5

        # 每隔一秒记录关节状态
        if next_report <= 6 and data.time >= next_report:

            print(f"\n仿真时间 {data.time:.2f} s")

            for name in (shoulder, elbow):

                joint = data.joint(name)

                actual = joint.qpos[0]
                velocity = joint.qvel[0]
                error = target - actual

                print(
                    f"{name}  "
                    f"实际角度 {actual:.5f} rad  "
                    f"误差 {error:+.5f} rad  "
                    f"角速度 {velocity:+.5f} rad/s"
                )

            next_report += 1

        # 尽量保持实时仿真速度
        elapsed = time.perf_counter() - start
        time.sleep(max(0.0, model.opt.timestep - elapsed))

        # 自动退出
        if data.time >= 8.0:
            time.sleep(1)
            break