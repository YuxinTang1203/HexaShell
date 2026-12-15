# 用 GAPH 生成操作路径和组合几何约束

在扩展 GAPH 模式中，`w = robot.agp(o)` 打开测量工作区。下面两个方法在 Python 沙箱内只做计算，不发动作。移动或复测后，需要用当前测量重新打开工作区，用更新后的证据重新计算目标和约束。

## 从插入轴生成路径

假设已经根据入口轮廓和目标轴线得到入口中心 `entrance`、朝内的单位向量 `direction` 和要插入的深度 `depth`。下面把工具端中心放在入口前 20 毫米，再沿轴推进。例中的误差和余量应根据实际测量和任务要求设置。

```python
import numpy as np

p = np.asarray(entrance)
d = np.asarray(direction)
d = d / np.linalg.norm(d)
rules = [
    dict(kind="line", point=p, axis=d, tolerance_m=.003),
    dict(kind="axis", axis=d, tolerance_deg=2),
    dict(kind="point", when="end", point=p + depth*d, tolerance_m=.004),
]
plan = w.operation_path(
    "insert", p, d, distance_m=depth, approach_m=.020,
    T_hand_tool=T_hand_tool, steps=10,
    constraints=rules, error_m=.001, error_deg=.5,
)
print(plan["status"], plan["validation"]["checks"])
```

`T_hand_tool` 是把工具局部点转换到夹爪坐标系的 4×4 刚体变换。若操作点就是夹爪原点，且工具和夹爪轴相同，可以省略。生成器逐点计算 `T_world_hand = T_world_tool @ inv(T_hand_tool)`，分别在 `tool_poses` 和 `hand_poses` 返回工具和夹爪的世界位姿。`waypoints` 给出原生 `goto` 的位置、姿态和直线路径参数，不选择手臂或夹爪开度。手臂和夹爪状态由执行者决定。

| 操作 | 几何定义 |
|---|---|
| `insert`、`push` | 工具局部 +X 沿 `axis`，从 `origin` 向正方向移动 `distance_m` |
| `pull` | 工具局部 +X 指向把手，沿负方向拉出 `distance_m`。应单独核实把手接触和夹持 |
| `tool` | 相同的直线工具端变换，允许距离为零以单独求位姿 |
| `pour` | 以 `origin` 为固定杯口点，绕世界 `axis` 按右手规则旋转 `angle_deg`。转轴对应工具局部 +Y |

直线操作的可选 `tangent` 指定工具 +Y 的参考方向，倾倒时指定初始 +X 的参考方向。算法先去掉参考方向沿轴的分量。不提供时使用确定性的正交基，此时仍需结合物体和手腕朝向核实绕轴角。直线操作可用 `approach_m` 在接触点前补一个预备点，`contact_index` 表示操作起点在序列中的索引。倾倒模式不接受预备距离。采样段数 `steps` 为 1 至 128，每段旋转小于 180°。

## 检查自定义轨迹

```python
report = w.check_constraints(
    tool_poses, rules, error_m=.001, error_deg=.5,
)
print(report["status"], report["checks"])
```

输入可以是单个 4×4 位姿，或最多 256 个位姿。每个约束接收 `when`，可用 `"all"`（默认）、`"start"`、`"end"` 或从零开始的样本索引。位置约束中的 `local` 是一个或最多 128 个工具局部点，默认使用工具原点。除 `local` 与 `local_axis` 以外的几何输入均为世界坐标。所有长度单位是米，角度单位是度。

| kind | 约束参数与含义 |
|---|---|
| `point` | 到 `point` 的距离不超过 `tolerance_m` |
| `line` | 到经过 `point`、方向为 `axis` 的直线距离不超过 `tolerance_m` |
| `plane` | 到过 `point`、法向为 `normal` 的平面距离不超过 `tolerance_m` |
| `contact` | 在平面约束基础上，还要求投影点位于以 `point` 为圆心、半径 `radius_m` 的接触区域中 |
| `gap` | 沿 `normal` 到过 `point` 的平面有符号距离至少为 `min_m`，可指定 `max_m` |
| `axis` | `local_axis`（默认 +X）转换后的方向与 `axis` 夹角不超过 `tolerance_deg`，设置 `directed=False` 可忽略轴的正反 |
| `region`、`contain` | `frame` 为区域到世界的 4×4 变换，`half_size_m` 是三个轴的半长，可指定内缩 `margin_m`。`contain` 必须显式提供 `local`，通常传入物体包围盒八个顶点 |
| `clearance` | 与球心 `center` 的距离不小于 `radius_m` 加可选 `margin_m`。对整条路径检查时也考虑相邻样本之间的直线平移与最短旋转弧线偏差 |

最多可以组合 64 条约束。所有规则都满足时返回 `satisfied`。名义上满足、但扣除位置和角度误差后余量不足时返回 `needs_observation`。名义检查不通过时返回 `needs_revision`。没有规则时返回 `unchecked`。逐条结果包含最差样本、局部点索引、名义余量、扣除误差的余量和单位。角度误差也会按局部点与工具原点的距离折算成位置误差。

以上检查只适用于提供的几何、工具端变换和采样姿态。除了球形避障的弦线检查，其他约束只在指定样本处评估。倾倒路径假定工具与手保持刚性连接，未模拟液体流动。手腕在样本间的实际插值、机械臂可达性和物理接触还需要另行检查。可以使用 `w.validate_trajectory(plan["waypoints"])` 检查夹爪扫掠空间，再从当前状态对下一段使用 `robot.goto(arm, **waypoint, dry_run=True)`，每次移动后检查实际到位情况。
