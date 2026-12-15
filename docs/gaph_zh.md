# HexaShell 中的 GAPH

在 RoboDojo RGB 会话里选择 `HEXASHELL_RESEARCH=adaptive`。运行条件见[环境设置](research_zh.md)。模型继续使用原生 `measure`、`goto`、`gripper` 和启用 `two_hands` 后的 `both`。GAPH 读取同一份场景和夹爪状态，计算几何建议、检查手写动作，并在动作后记录实际偏差。它没有独立的机械臂控制器。

[扩展几何指南](gaph_extended_zh.md)介绍跨动作场景、六自由度抓姿搜索、功能特征、通用操作约束、持物和双臂路径检查，以及双指静力平衡。

## 先看一次原生抓取预检

以下代码在执行模型的 Python 沙箱里运行。它只测量并试算路径，不移动或闭合夹爪。根据场景替换目标描述。

```python
o = robot.measure("red block")
if o.found:
    p = robot.fast_grasp(o)
    if p:
        c = dict(p["contact"])
        c["xyz"] = [*c["xyz"][:2], c["xyz"][2] + .003]
        c["yaw"] += 2
        m = robot.goto(**c, dry_run=True)
        print(m.ok, m.geometry_review, m.notes)
```

`m.ok` 反映驱动的运动结果。即使驱动能到达，指垫间隙也可能不足。没有复核结果时 `geometry_review` 为 `None`，不表示抓姿通过。数值开度是 0 到 1 之间的控制量，GAPH 使用驱动的夹爪标定换算距离。

| 当前问题 | 调用与结果 |
|---|---|
| 希望快速得到可修改的上下两个位置 | `robot.fast_grasp(o)` 生成垂直抓姿，不保证可达或夹稳 |
| 比较多个候选、接近路线及抬升 | `robot.task_geometry(o)` 返回按可达性、历史失败和投影检查排序的候选。查看每项的 `grasp_check` 和 `lift_status` |
| 需要自定义截面、点集、坐标系、圆口或柱体 | 在[可编程几何工作区](gaph_workspace_zh.md)中组合 NumPy、相机投影、轮廓体和拟合 |
| 修改了姿态、位置或开度 | 用[抓姿验证](gaph_validation_zh.md)检查指垫、支撑面、邻物与误差，配合原生路径预检 |
| 需要对齐、搬运、放入或松爪后复核 | 查看[相对几何与放置](gaph_placement_zh.md)，区分物体中心和夹爪目标点 |

## 观测和动作如何关联

1. 每个实例保留自己的当前测量、版本、Fast 参考和已经生成的候选。同帧测量另一个物体不会把前一个物体的计划改成新目标。只有符合条件的目标才自动做完整的运动学搜索。多个目标同时出现时，模型仍需自己判断操作意图。
2. 空手指令在目标水平轮廓附近时，GAPH 对照当前姿态、机械臂和高度，查找对应的候选。找不到候选也可以直接检查手写接触姿态。物体范围重叠或与明确目标冲突时返回观察建议。几何相似不会创建持物关联，也不会覆盖 `robot.focus`。
3. 在预抓后执行一次连续下探，可以按同一只手到位时保留的旧轮廓复核，结果标为 `basis="prior_hover"`。这只是假设目标未移动。实际运动、复测、重新搜索和撤销意图会结束适用的连续关系。试算不消耗它。AGP 公开工作区在运动后仍会失效。
4. 同一目标复测后，旧候选和旧工作区失效。增量更新即便复用单物几何，也要按当前邻物重新检查。邻物单独复测时，已打开的目标工作区会在下一次 `validate_grasp` 查询最新有效邻物。
5. `robot.approach` 是显式的受检接近操作。候选或预检要求修正、补测时，它会停止并返回原因。直接调用 `goto` 或 `both` 时新增检查提供建议，保留原生驱动和[既有闭爪与搬运限制](adaptive_zh.md)。推压等 `contact=True` 操作、持物移动和同步闭爪不套用空手抓姿判断。

## 怎样读回执

- `gaph_preflight` 与 `gaph_arrival` 分别记录发出指令前和实际运动后。预览只产生前者。到位结果也能在 `robot.action_status(side)["arrival"]` 的 `geometry_review` 中读取。
- `candidate`、`delta_mm`、`delta_deg` 描述最相近的候选和指令偏差。`pose_match` 采用原生指令容差。它不能证明模型从候选复制了参数。原有 `adaptive_plan_check` 继续记录绑定方案的分段执行情况，两种统计不能相加当作采用次数。
- `stage="pregrasp"` 只表示在物体上方。接触段区分 `estimated`、`needs_revision` 和 `needs_observation`。检查 `reason`、`advice`、`remaining_margin_m` 与 `checked_ids`。实际到位后还应读 `arrival`，并检查驱动的受阻、滑落和实际夹持证据。
- `sweep="linear"` 表示固定姿态和开度的直线近似。原生检查仅在显式直线路径、姿态差小于 1°、开度控制量变化小于 0.01 时使用它。其他情形检查终点及假想闭合，标为 `endpoint`。这是接触截面检查的范围。另看 `move.path_review` 中按驱动关节序列计算的整臂、旋转、持物和对侧臂检查。两者都无法排除未观测障碍。

## 复现与比较

从仓库根目录运行。第二条只打印计划，加上 `--run` 才会启动在线模型和仿真。

```bash
.venvs/research/bin/python -m pytest -q tests/test_gaph*.py tests/test_native_approach.py
.venvs/research/bin/python -m bench.adaptive_suite general_pickup stack_blocks --layouts 12 15 --gaph-study
```

`--gaph-study` 使用同一请求、轮数和时间预算，交替布局顺序。三组分别为原生 `off`、保留内置几何但关闭模型 AGP 工作区的 `adaptive_no_agp`、开放工作区的 `adaptive`。后两组保留同一套 PoS、OpenVL、Fast、候选搜索、动作检查和执行机制。用后两组比较工作区的增量作用。用原有 `--ablation` 比较整个 GAPH 模块。原生与完整模式之间还存在其他模块差异。

`bench.replay_adaptive` 在各局 `observations` 下分别统计工作区开启、试算、动作指令、到位、姿态吻合和接触截面符合条件的次数。成功率、几何精度、执行成本和模型能否独立修改程序要分开评估。历史日志没有新增事件时，不能推断当时的几何复核结果。
