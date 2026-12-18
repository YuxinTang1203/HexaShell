# HexaShell 的 OpenVL 视觉记忆

在 codex/native-lite 工作区，普通 RoboDojo 会话默认开启 openvl,gaph,pos。原生测量自动更新记忆，Agent 可随时查看。旧反馈和影子实验保持隔离。单独测试可设 HEXASHELL_QUERIES=openvl，原生对照用 HEXASHELL_QUERIES=""。

```python
a = robot.measure("red block")  # 也可以写 openvl.find("red block")
# 后续动作由 Agent 决定
print(openvl.track(a))          # 上次观测是否仍是当前帧
b = robot.measure(a)            # 有需要再测
print(openvl.compare(a))        # 查看与初始参考帧的差异
```

find 等同一次原生测量。track 和 compare 只读缓存。比较沿用原生 Thing 编号，复用研究分支的相机掩码采样、颜色差异、视角和相似区域比较。只保留参考摘要和现有 Track 的观测记录。比较结果在 comparison 中，包含各相机证据、中心距离 displacement_mm 和可用时的短轴角度变化 yaw_delta_deg。若两个物体可能被混淆，距离和角度只表示两次测量之差。

current 表示观测新鲜度。status 为 consistent 只说明外观相容。conflict 表示明显冲突，uncertain 表示存在疑点，unverified 表示无法核实，unknown 表示当前缺少可比较的可靠观测。identity_verified 保持为 false。首次可用参考不会被冲突覆盖。没有跨编号找回或遮挡期间的连续身份保证，也不会拒绝动作。

默认调用 `openvl.track(a)` 时，只有当前测量处于 `initial` 或 `consistent` 状态才返回原编号，其他情况的 `instance_id` 为 `None`。若只需要当前候选，可用 `openvl.track(a, original=False)`。该选项仍要求观测有效，且不保证候选与原物体相同。

## 早期版本短测

在该工作区用研究虚拟环境运行以下命令。物理测试使用本机 paired-v1 环境。

```bash
PYTHONPATH=. ~/code/HexaShell/.venvs/research/bin/python -B bench/research_identity.py
bash bench/gaph_smoke.sh --release
```

44 个合成场景包含 11 种情况，每种 4 个朝向。分割用颜色模拟，同色物体用连通区域分开。原生结果和 OpenVL 读取同一批测量。

| 场景 | 原生测量 | OpenVL |
|---|---|---|
| 静止、移动、近色物静止 | 16 次正确 | 16 次相容 |
| 物体消失 | 4 次未找到 | 4 次未知 |
| 异色交换或替换 | 8 次误认 | 8 次冲突 |
| 近色交换或替换 | 8 次误认 | 8 次存疑 |
| 同色交换 | 4 次误认 | 4 次无法核实 |
| 同色静止 | 4 次正确 | 4 次无法核实 |

同色对照说明仅凭前后图像无法区分是否交换。3 个 CPU 物理布局使用 GAPH 抓取后原位放回，抓起和释放后旧观测均过期，复测均显示相容。没有测试长距离搬运、在线模型决策收益或真实相机表现。
