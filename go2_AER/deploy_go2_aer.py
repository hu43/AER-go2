#!/usr/bin/env python3
"""
AER Adaptive Gait —— Unitree Go2 真机部署（学生策略 distilled_policy.pt）

观测构造 / 动作缩放 / PD 增益与 sim2sim/run_policy_flat.py 完全一致，
通过 unitree_sdk2 (DDS) 在 rt/lowcmd 下发关节目标，rt/lowstate 读取状态。

安全流程（务必遵守）：
  1. 机器人放在地面且周围无遮挡，或放在训练架/挂架上，手放在急停上
  2. 脚本分阶段：先读状态检查 -> 站立(stance) -> 策略cmd=0平衡 -> 才可下令行走
  3. 键盘：w/s 加减前进速度，a/d 转向，e=急停(定格)，q=退出，回车后进入行走
  4. 任何异常立即按 e 或 Ctrl+C（都会定格在当前姿态）

用法：
  python deploy_go2_aer.py 192.168.123.161
"""
import argparse
import os
import sys
import time
import threading
import numpy as np
import torch

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

PosStopF = 2.146e9
VelStopF = 16000.0

# ---------------------------------------------------------------- 关节顺序
# 策略(isaac)顺序
ISAAC_POLICY_NAMES = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]
# Go2 低层(rt/lowstate / lowcmd)顺序 —— 与 sim2sim 的 MUJOCO_CTRL 顺序一致
GO2_CTRL_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]

def _idx(src, dst):
    return [src.index(n) for n in dst]

CTRL_TO_POLICY = _idx(GO2_CTRL_NAMES, ISAAC_POLICY_NAMES)  # go2序号 -> 策略序号
POLICY_TO_CTRL = _idx(ISAAC_POLICY_NAMES, GO2_CTRL_NAMES)  # 策略序号 -> go2序号

# 训练时默认站姿 / 动作缩放（策略顺序）
DEFAULT_Q_POLICY = np.array([0.0, 0.0, 0.0, 0.0,
                             0.8, 0.8, 0.8, 0.8,
                             -1.5, -1.5, -1.5, -1.5], dtype=np.float32)
ACTION_SCALE_POLICY = np.array([0.125, 0.125, 0.125, 0.125,
                                0.25, 0.25, 0.25, 0.25,
                                0.25, 0.25, 0.25, 0.25], dtype=np.float32)
KP, KD = 25.0, 0.5
TORQUE_LIMIT = 23.5          # Nm（固件也会限幅）
JOINT_SOFT_LIMIT = 2.7       # 关节目标安全限（rad）
ACTION_CLIP = 10.0

POLICY_DT = 0.02             # 50Hz 策略
CMD_DT = 0.01                # 100Hz 下发

# ---------------------------------------------------------------- 四元数工具（与sim2sim一致）
def quat_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float32)

def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], dtype=np.float32)

def quat_rotate_inverse(q, v):
    vq = np.array([0.0, v[0], v[1], v[2]], dtype=np.float32)
    return quat_mul(quat_mul(quat_conjugate(q), vq), q)[1:]


class Go2AERDeploy:
    def __init__(self, robot_ip, policy_path, cmd_x=0.0, stance_time=4.0):
        self.robot_ip = robot_ip
        self.policy_path = policy_path
        self.cmd_x = cmd_x
        self.cmd_yaw = 0.0
        self.stance_time = stance_time

        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_state = None
        self.state_lock = threading.Lock()
        self.state_time = 0.0

        # 控制目标（go2 顺序）
        self.target_q_ctrl = np.zeros(12, dtype=np.float32)
        self.estop = False          # 急停（定格）
        self.policy_enabled = False
        self.walk_enabled = False
        self.running = True

        self.crc = CRC()

        # 策略
        self.policy = torch.jit.load(policy_path, map_location="cpu")
        self.policy.eval()
        if hasattr(self.policy, "hidden_state"):
            self.policy.hidden_state.zero_()
        self.last_action = np.zeros(12, dtype=np.float32)

        self._init_low_cmd()
        self._init_dds()

    # ------------------------------------------------------------------
    def _init_low_cmd(self):
        self.low_cmd.head[0] = 0xFE
        self.low_cmd.head[1] = 0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0
        for i in range(20):
            self.low_cmd.motor_cmd[i].mode = 0x01
            self.low_cmd.motor_cmd[i].q = PosStopF
            self.low_cmd.motor_cmd[i].kp = 0.0
            self.low_cmd.motor_cmd[i].dq = VelStopF
            self.low_cmd.motor_cmd[i].kd = 0.0
            self.low_cmd.motor_cmd[i].tau = 0.0

    def _init_dds(self):
        ChannelFactoryInitialize(0, self.robot_ip)
        self.lowcmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_pub.Init()
        self.lowstate_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_sub.Init(self._on_lowstate, 10)

    def _release_sport_mode(self):
        """退出 sport 模式（低层控制前必须）。⚠️ 机器人会松腿，务必先扶住/上架。"""
        self.sc = SportClient()
        self.sc.SetTimeout(5.0)
        self.sc.Init()
        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()
        for _ in range(30):
            status, result = self.msc.CheckMode()
            if not result["name"]:
                break
            print("[release] 释放当前控制模式...", flush=True)
            try:
                self.sc.StandDown()
            except Exception:
                pass
            self.msc.ReleaseMode()
            time.sleep(1)

    def _on_lowstate(self, msg):
        with self.state_lock:
            self.low_state = msg
            self.state_time = time.time()

    def _get_state(self):
        with self.state_lock:
            return self.low_state, self.state_time

    # ------------------------------------------------------------------
    def _safety_check(self):
        state, st = self._get_state()
        if state is None or time.time() - st > 0.5:
            print("[FAIL] 未收到 rt/lowstate 反馈，请检查网络/IP", flush=True)
            return False
        # 电池
        print(f"[CHECK] 电池电压 {state.power_v:.1f} V", flush=True)
        if state.power_v < 24.0:
            print("[WARN] 电压偏低，建议充电", flush=True)
        # 姿态（应接近直立；投影重力在机体系指向下 ≈ (0,0,-1)）
        q = np.array(state.imu_state.quaternion, dtype=np.float32)
        g = quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0], np.float32))
        print(f"[CHECK] 重力投影 = ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f})  直立应≈(0,0,-1)", flush=True)
        if g[2] > -0.85 or abs(g[0]) > 0.3 or abs(g[1]) > 0.3:
            print("[FAIL] 机器人不是直立状态！请扶正或放上支架后再试", flush=True)
            return False
        # 关节范围
        qs = np.array([state.motor_state[i].q for i in range(12)], dtype=np.float32)
        if np.max(np.abs(qs)) > 2.7:
            print(f"[FAIL] 关节角度异常：max={np.max(np.abs(qs)):.2f} rad", flush=True)
            return False
        print(f"[CHECK] 关节角度正常 (max|q|={np.max(np.abs(qs)):.2f})", flush=True)
        return True

    def _send_standby(self):
        """不上使能的目标：位置用 PosStopF（松）"""
        for i in range(20):
            self.low_cmd.motor_cmd[i].mode = 0x01
            self.low_cmd.motor_cmd[i].q = PosStopF
            self.low_cmd.motor_cmd[i].kp = 0.0
            self.low_cmd.motor_cmd[i].dq = VelStopF
            self.low_cmd.motor_cmd[i].kd = 0.0
            self.low_cmd.motor_cmd[i].tau = 0.0
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_pub.Write(self.low_cmd)

    def _apply_targets(self, target_q_ctrl, kp=KP, kd=KD, tau=0.0):
        for i in range(12):
            c = self.low_cmd.motor_cmd[i]
            c.mode = 0x01
            c.q = float(np.clip(target_q_ctrl[i], -JOINT_SOFT_LIMIT, JOINT_SOFT_LIMIT))
            c.dq = 0.0
            c.kp = kp
            c.kd = kd
            c.tau = tau
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_pub.Write(self.low_cmd)

    # ------------------------------------------------------------------
    def _make_obs(self, state):
        imu_q = np.array(state.imu_state.quaternion, dtype=np.float32)   # wxyz
        gyro = np.array(state.imu_state.gyroscope, dtype=np.float32)
        base_ang_vel = gyro * 0.2
        projected_gravity = quat_rotate_inverse(imu_q, np.array([0.0, 0.0, -1.0], np.float32))
        command = np.array([self.cmd_x, 0.0, self.cmd_yaw], dtype=np.float32)

        q = np.array([state.motor_state[i].q for i in range(12)], dtype=np.float32)
        dq = np.array([state.motor_state[i].dq for i in range(12)], dtype=np.float32)
        tau = np.array([state.motor_state[i].tau_est for i in range(12)], dtype=np.float32)

        q_policy = q[CTRL_TO_POLICY]
        qd_policy = dq[CTRL_TO_POLICY]
        joint_pos_rel = q_policy - DEFAULT_Q_POLICY
        joint_vel_rel = qd_policy * 0.05
        joint_effort = tau[CTRL_TO_POLICY] * 0.01

        obs = np.concatenate([
            base_ang_vel, projected_gravity, command,
            joint_pos_rel, joint_vel_rel, joint_effort, self.last_action,
        ]).astype(np.float32)
        if obs.shape != (57,):
            raise RuntimeError(f"期望57维观测，得到 {obs.shape}")
        return obs

    def _step_policy(self, state):
        obs = self._make_obs(state)
        with torch.no_grad():
            action = self.policy(torch.from_numpy(obs).unsqueeze(0)).numpy()[0].astype(np.float32)
        self.last_action = np.clip(action, -ACTION_CLIP, ACTION_CLIP)
        target_q_policy = DEFAULT_Q_POLICY + ACTION_SCALE_POLICY * self.last_action
        self.target_q_ctrl = target_q_policy[POLICY_TO_CTRL].astype(np.float32)

    # ------------------------------------------------------------------
    def _write_loop(self):
        last_policy_t = time.time()
        while self.running:
            now = time.time()
            state, st = self._get_state()
            if state is None:
                time.sleep(0.01)
                continue
            if self.estop:
                # 急停：定格在当前姿态
                q = np.array([state.motor_state[i].q for i in range(12)], dtype=np.float32)
                self._apply_targets(q, kp=KP, kd=KD)
            elif self.policy_enabled and (now - last_policy_t >= POLICY_DT):
                self._step_policy(state)
                last_policy_t = now
                if self.walk_enabled:
                    self._apply_targets(self.target_q_ctrl)
                else:
                    # 策略已开但未下令行走：仍按策略输出（cmd=0 => 保持平衡）
                    self._apply_targets(self.target_q_ctrl)
            time.sleep(CMD_DT)

    # ------------------------------------------------------------------
    def run(self):
        print("=" * 60, flush=True)
        print("AER Go2 真机部署 —— 学生策略", flush=True)
        print("  机器人:", self.robot_ip, flush=True)
        print("  策略:", self.policy_path, flush=True)
        print("  !!! 请确认机器人直立在地面/支架上，手放在急停上 !!!", flush=True)
        print("  [回车] 开始安全检查", flush=True)
        input()
        if not self._safety_check():
            print("[ABORT] 安全检查未通过", flush=True)
            return

        print("=" * 60, flush=True)
        print("⚠️ 下一步将释放 sport 模式(MCF)：", flush=True)
        print("   机器人会瞬间松腿进入阻尼模式！", flush=True)
        print("   请务必：机器人已被扶住 或 放在支架/训练架上，手放急停。", flush=True)
        input("[回车] 释放并进入低层控制...")
        self._release_sport_mode()

        print("=" * 60, flush=True)
        print("[阶段1] 站立（下发训练站姿，保持 ~4s）...", flush=True)
        write_thread = RecurrentThread(interval=CMD_DT, target=self._write_loop, name="cmd")
        write_thread.Start()
        t0 = time.time()
        stance = np.array(DEFAULT_Q_POLICY, dtype=np.float32)[POLICY_TO_CTRL]
        while time.time() - t0 < self.stance_time:
            self._apply_targets(stance)
            time.sleep(CMD_DT)
        print("[阶段1] 站立完成", flush=True)

        print("=" * 60, flush=True)
        print("[阶段2] 策略接管，指令 x=0（保持平衡，~4s）...", flush=True)
        self.policy_enabled = True
        if hasattr(self.policy, "hidden_state"):
            self.policy.hidden_state.zero_()
        self.last_action = np.zeros(12, dtype=np.float32)
        # 策略控制由写线程(_write_loop, 50Hz)负责，主循环只等4s观察
        time.sleep(4.0)
        print("[阶段2] 平衡通过。可下令行走：", flush=True)

        print("=" * 60, flush=True)
        print("键盘控制（⚠️ x 和 yaw 必须严格在 -0.3 ~ 0.3 之间且不能等于±0.3，否则会摔）：", flush=True)
        print("  w = 前进 +0.1   s = 前进 -0.1", flush=True)
        print("  a = 左转 +0.1   d = 右转 -0.1", flush=True)
        print("  0 = 停止(x=0)   e = 急停(定格)   q = 退出", flush=True)
        print("  [回车] 开始控制", flush=True)
        input()
        self.walk_enabled = True
        print(f"[运行] 当前指令: x={self.cmd_x:.1f} yaw={self.cmd_yaw:.1f}", flush=True)

        try:
            while self.running:
                k = input().strip().lower()
                if k == "w":
                    self.cmd_x = np.clip(self.cmd_x + 0.1, -0.29, 0.29)
                elif k == "s":
                    self.cmd_x = np.clip(self.cmd_x - 0.1, -0.29, 0.29)
                elif k == "a":
                    self.cmd_yaw = np.clip(self.cmd_yaw + 0.1, -0.29, 0.29)
                elif k == "d":
                    self.cmd_yaw = np.clip(self.cmd_yaw - 0.1, -0.29, 0.29)
                elif k == "0":
                    self.cmd_x = 0.0
                    self.cmd_yaw = 0.0
                elif k == "e":
                    print("[急停] 定格当前姿态", flush=True)
                    self.estop = True
                elif k == "q":
                    print("[退出] 定格当前姿态并退出", flush=True)
                    self.estop = True
                    break
                print(f"[运行] x={self.cmd_x:.1f} yaw={self.cmd_yaw:.1f}  (e=急停 q=退出)", flush=True)
        except (KeyboardInterrupt, EOFError):
            print("[退出] 定格当前姿态", flush=True)
            self.estop = True

        # 定格几秒后松腿
        state, st = self._get_state()
        if state is not None:
            q = np.array([state.motor_state[i].q for i in range(12)], dtype=np.float32)
            for _ in range(50):
                self._apply_targets(q, kp=KP, kd=KD)
                time.sleep(0.01)
        self.running = False
        print("[完成] 已定格。请将机器人扶稳后再关闭脚本。", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AER Go2 真机部署")
    ap.add_argument("robot_ip", nargs="?", default="192.168.123.161", help="Go2 IP")
    ap.add_argument("--policy", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "distilled_policy.pt"))
    ap.add_argument("--cmd-x", type=float, default=0.0, help="初始前进指令(m/s)")
    ap.add_argument("--stance-time", type=float, default=4.0, help="站立阶段时长(s)")
    args = ap.parse_args()
    d = Go2AERDeploy(args.robot_ip, args.policy, cmd_x=args.cmd_x, stance_time=args.stance_time)
    d.run()
