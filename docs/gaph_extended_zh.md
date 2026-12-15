# 从 HexaShell 原生测量到可执行的几何方案

在 RoboDojo RGB 任务中用 `HEXASHELL_RESEARCH=adaptive` 开启完整联动。原生配置保持原有默认值。以下示例运行在智能体的 Python 工作区。初次接入可先读[原生流程](gaph_zh.md)。

## 测量后能看到什么

原生 `robot.measure` 返回当前观测。单目标满足条件时，`o.guidance["geometry"]` 会自动带上候选或复测建议。模型可以选用、修改、重算，也可以直接写 `goto`。系统不会自行发出抓取动作。要判断实际指令是否与某个方案相符，查看 `move.geometry_review` 的 `candidate`、`delta_mm`、`delta_deg` 和到位后的 `arrival`。仅凭姿态相同无法证明模型选择它的原因。

`robot.geometry_scene()` 返回本局中各实例的最近记录和 `refresh_ids`。也可传入单个实例或编号。原生动作后，系统按夹爪实际位置序列、持物范围和最近的物体估计更新每条记录。

| 状态 | 如何使用 |
|---|---|
| `measured` | 有当前多视角测量，操作前仍需检查投影、遮挡和余量 |
| `uncertain` | 观测较弱，仅作为可能的障碍 |
| `retained` | 帧已变化或暂未发现手部经过，旧包围盒可供避障参考 |
| `unknown` | 可能受扰、失去夹持、释放或复测失败。旧位置不参与净空判断 |
| `carried` | 用夹爪与物体的相对位姿推算，滑动会破坏这个假设 |

查看 `requires_measurement`、`reason`、`age_steps` 和 `revision`。保留的记录不能恢复旧掩码或失效的工作区。手部轨迹附近是否受扰是粗略估计，不能发现所有外部运动。搬运后使用新观测检查[对齐、容纳与支撑](gaph_placement_zh.md)。

## 从自定义姿态到实际驱动

以下步骤只做测量和预检。位置和长度用米，姿态按 pitch、yaw、roll 顺序用度。

```python
o = robot.measure("red block")
if o.found:
    w = robot.agp(o)
    grid = w.search_grasps(pitches=[90, 75, 60], rolls=[0, 5, -5])
    print(grid["evaluated"], grid["feasible"], grid["rejections"])
    plans = robot.plan_grasps(o, pitches=[90, 75, 60], rolls=[0, 5, -5], limit=3)
    for p in plans["candidates"]:
        print(p["arm"], p["opening_m"], p["achieved_fit"], p["preview"]["steps"])
        c = dict(p["contact"])
        c["xyz"] = [*c["xyz"][:2], c["xyz"][2] - .002]
        print(w.validate_grasp(c["xyz"], (c["pitch"], c["yaw"], c["roll"]),
                               gap_m=p["opening_m"], start_xyz=p["pregrasp"]["xyz"]))
        print(robot.check_path(p["arm"], [p["pregrasp"], c], target=o))
```

- `w.search_grasps` 组合世界位置 `stations`、姿态三元组 `angles` 或角度网格、接近距离 `approaches` 和撤离向量 `retreat_axes`。每次最多 2048 个组合。算法用已标定掩码检查双侧投影、偏心、下探和误差，按可用开度估计留出 `margin_m`。工作区返回的撤离方向仍需试算。
- `robot.plan_grasps` 在宿主侧用当前观测重新计算，取几何排序靠前的部分候选，按原生夹爪标定反求控制量，试算空闲手臂的预抓、接触与空手撤离。再对逆运动学求出的接触点重算几何及约束。查看 `geometry_feasible`、`ik_shortlist`、`rejections`。未找到候选不代表其他姿态不可行。撤离预览没有模拟闭爪和负载，抓住后需要重新检查。
- 执行时可将选定方案的 `pregrasp`、`contact` 依次传给 `robot.goto(**leg)`。每一步先检查到位、受阻和几何反馈，再决定下一步。模型手写的动作同样经过原生驱动。已识别目标附近的空手抓姿有接触复核。其他动作可能只有路径复核。物体身份不明时重新观测。
- `robot.approach` 在预检发现几何风险时停止。原生 `goto` 和 `both` 返回建议，保持驱动原有拒绝和停止规则。

## 插入、推拉、倾倒和工具操作

先从[几何工作区](gaph_workspace_zh.md)或[功能特征](gaph_features_zh.md)取得参考点和操作轴。下面假设 `entrance`、单位向量 `axis` 和工具相对夹爪的变换 `T_hand_tool` 已知。示例距离和容差由使用者按任务设置。

```python
rules = [dict(kind="line", point=entrance, axis=axis, tolerance_m=.003),
         dict(kind="axis", axis=axis, tolerance_deg=2)]
plan = w.operation_path("insert", entrance, axis, distance_m=.025, steps=8,
                        T_hand_tool=T_hand_tool, constraints=rules)
preview = robot.check_path("right", plan["waypoints"], T_hand_tool=T_hand_tool,
                           constraints=rules, error_m=.001, error_deg=.5)
print(plan["validation"], preview)
```

`robot.check_path` 从当前关节出发，检查 1 到 130 个绝对直线路点，含起点最多 512 个关节样本。它用可达夹爪位姿乘工具变换，复核工具端约束。查看 `achieved_poses`、`tool_poses`、`constraints` 和 `arm_sweep`。求解失败时返回所在的 `leg`。工具端变换本身不提供工具外形。参考[组合约束](gaph_constraints_zh.md)。

`target` 仅用于显式排除需要接触的目标包围盒，整段路径都会排除它。不能借此判断工具是否能穿过开口，必须单独验证局部特征和余量。路径复核对未定位的物体列出 `unlocated_ids`，对沿用旧位置的物体列出 `retained_ids`。

## 证据和边界

- `move.path_review` 和事件 `gaph_arm_sweep` 对应驱动下发前的关节路径。双臂根据 `together` 拉伸或补齐较短路径。模型按关节和开度插值，包含已绑定的刚性持物和静止对侧臂。详见[扫掠范围](gaph_sweep_zh.md)。未覆盖同臂自碰撞、环境中未观测的形状、控制误差及滑动。
- `w.check_balance` 在给出接触位置、法线、摩擦、质量、重心和单指力上限后检查[双指静力平衡](gaph_mechanics_zh.md)。缺参数时返回 `unknown`。投影截面与静力解都不能证明物理抓稳。
- [离线对照](../results/gaph_extended/geometry_comparison.md)使用固定脚本、合成彩色积木和真实 Python 工作进程。端到端用例见 [test_gaph_extended.py](../tests/test_gaph_extended.py)。在线自主决策、跨任务收益、真机接触与液体运动仍需单独实验。

## 垂直抓取的中心修正

当测量中心偏离轮廓时，`w.refine_grasp` 可以沿夹爪闭合方向寻找一段连续、边界可见的共同截面。原有 `w.grip_section` 仍要求输入点本身位于共同轮廓内。`robot.plan_grasps` 在默认起点落在共同轮廓之外时会尝试单轴修正，具体结果见 `refinement`。手动传入的 `stations` 和 `robot.fast_grasp` 返回的原始方案都保持原样。

只有在物体局部对称、任务需要抓住几何中心时，才建议显式传入 `center_along=True`。它再对比三条正交截面的中点，用中位数估计沿指垫方向的偏移，并回到原闭合方向重新检查开度和路径。把手、工具和偏心操作可能需要保留原来的纵向位置。

```python
o = robot.measure("red block")
p = robot.fast_grasp(o, arm="right") if o.found else None
if p:
    w = robot.agp(o)
    pre, contact = p["pregrasp"], p["contact"]
    r = w.refine_grasp(contact["xyz"], contact["yaw"], start_xyz=pre["xyz"],
                       max_shift_m=.03, center_along=True)
    print(r["status"], r["reason"])
    if r["status"] == "estimated":
        pre2 = dict(pre, xyz=r["start_xyz"], path="line", roll=0)
        contact2 = dict(contact, xyz=r["xyz"], roll=0)
        print(robot.check_path("right", [pre2, contact2], target=o))
```

修正量受 `max_shift_m` 限制，默认 30 毫米，最大为额定开度的一半。遮挡、轮廓断裂、截面中点不一致或超出搜索范围时应重新观察。检查未通过时，返回值不提供可直接执行的修正坐标。即使返回 `estimated` 也应复核目标身份、原生运动结果及夹持状态。

[本地接触实验与复现方法](../bench/gaph_physics/README.md)说明了单轴和双轴的差别，并列出简化物理模型的局限。

## 在测量时发现中心差异

在完整 Adaptive 配置下，自动抓姿计算会用当前标定和轮廓复核排名第一的垂直抓姿。查看 `(o.guidance.get("geometry") or {}).get("center_evidence")`。该字段只有在多视角数据可用、平行截面给出一致的局部中点、修正后几何检查通过，且偏移超过测量误差和截面散差较大值的两倍时才会出现。

- `delta_xy_m` 是从原接触点指向建议中心的世界坐标增量，单位为米。`shift_m` 是位移长度。
- `error_m` 是原测量的误差估计。`spread_m` 是三个截面沿指垫方向的中点偏移极差。二者都不能证明物体整体对称。
- 若模型选择 `center_along=True`，执行前会重新计算。不要再手工叠加同一个偏移。未显示提示时，中心仍可能有偏差。运动后请使用当前观测，旧 Thing 仅保留测量时的快照。

Adaptive 上下文里的 `reply_budget.max_replies_including_this_one` 取剩余轮数和可用请求数的较小值，包含当前轮。复核请求和重试也可能消耗预算。可以在同一个 Python 单元内安排几个相互依赖的动作，每一步都检查实际结果。需要新的视觉证据时先停下来查看。出现身份冲突、掉落、阻挡或恢复要求时，优先处理这些问题。

## 让抓姿和搬运使用同一个中心

在完整 Adaptive 配置下，确认目标是整体对称、需要居中抓取的刚体后，可以执行 `m = robot.approach(o, arm="right", center_along=True)`。它会移动空手到接触位置，停在闭爪前。默认关闭此项，让偏心抓取、夹把手等任务保留原计划。

如果多视图截面支持修正，GAPH 同步平移预抓和接触点，更新计划版本，丢弃旧提起预测。两段原生动作仍逐段预演、检查路径并核对到位情况。连续命中同一计划的两段动作后，紧接着在同臂闭爪，且持物关联指向同一次测量，才会把校正后的水平中心用于 `held_pose` 和 `carry_preview`。物体中心高度沿用测量值。原始 Thing 保持不变。插入其他运动、重新测量或更换计划会使这次校正失效。

`w.refine_grasp` 返回的方案可用于自定义路径。手写 `goto` 不会自动把接触点解释成物体中心。若需要这个假设，请在新测量上使用上述显式接口。提起后仍需核实是否滑移。

## 复核两个直立方块的叠放

当两个方块均在同一桌面、底座将留在该桌面且形状固定时，先用同一时刻的两个实例建立尺寸先验。松爪撤手后再按原顺序复测。

```python
plan = robot.task_geometry(o, "stack", reference=b, rigid_boxes=True)
print(plan["box_review"]["status"])  # calibrated 表示已有可用的移动前观测
# 由智能体单独执行搬运、释放、撤手
b = robot.measure(b)
o = robot.measure(o)
if o.found and b.found:
    v = robot.task_geometry(o, "verify_placement", reference=b, rigid_boxes=True)
    print(v.get("placement_consistent"), v.get("box_review"))
```

复核使用当前多视角轮廓、标定和移动前的尺寸。若两个掩码几乎重合，且初始颜色可清楚区分，复核会尝试用当前图像的颜色分开轮廓。原生测量仍保留在 `raw_observation` 中。视角不够、投影不符或接近边缘时，结果可能为 `None`，此时应换视角再看。即使返回 `True`，也只代表几何证据与完整支撑相符。稳定性和真实接触需要独立验证。
