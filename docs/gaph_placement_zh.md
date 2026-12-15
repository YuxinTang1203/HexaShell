# GAPH 的相对几何、搬运和放置复核

在启用完整 GAPH 接口的 HexaShell 会话中，`robot.task_geometry` 只读本次测量。它按实例编号查找当前记录，运动后须重新测量，同一编号复测后以最新记录为准。所有位置和长度使用米，角度使用度。

## 对齐与支撑

```python
q = robot.task_geometry(o, "stack", reference=base)
print(q["status"], q.get("support_gap_m"), q.get("support_margin_m"))
print(q.get("placement_center_xyz"), q.get("placement_yaw_deg"))
```

`align`、`stack`、`place`、`verify_placement` 共享以下信息。

- `offset_xy_m` 给出世界坐标下目标中心减参考中心的水平偏移。`offset_reference_xyz_m` 以参考物顶面中心为原点，沿短轴、长轴、向上三个方向给出目标中心的位置。短轴角以 180° 为周期，不能由它区分物体的正反面。圆形采用世界水平轴。
- `T_world_reference_top` 把参考坐标系的点变到世界坐标系。`T_reference_target` 把目标坐标系的点变到参考坐标系。两者相乘可得目标在世界坐标系下的直立包围盒位姿。
- `support_margin_m` 是当前目标底面轮廓到参考顶面边界的最小有符号余量。正值表示轮廓完全在内，负值表示有外伸。椭圆按 64 边形近似，计算余量时放大目标轮廓、缩小支撑轮廓。
- `placement_center_xyz` 是把目标居中放到参考物顶面时的**物体中心**。`placement_yaw_deg` 是建议的物体短轴角。`placement_margin_m` 用这一候选重新计算余量。即使给出了候选，也要先看状态、余量和实际支撑面形状。

`align` 只用于比较位置和朝向。`stack` 与 `place` 同时报告支撑关系。松爪后，移开遮挡，重新测量两个实例，再用 `verify_placement` 复核完整支撑。

```python
o = robot.measure(o)
base = robot.measure(base)
q = robot.task_geometry(o, "verify_placement", reference=base)
print(q["status"], q.get("support_consistent"), q.get("placement_consistent"))
```

中心有支撑时仍可能有边缘外伸。`placement_consistent=True` 要求支撑身份一致、高度差在测量误差范围内，且整个轮廓的余量超过两个实例的位置误差之和。遮挡、仍在夹持、观测不足或余量处在误差范围内时，不确认完整支撑。即使几何一致，也应核对稳定性、目标身份和任务要求。

## 检查能否放入容器

`contain` 需要目标和容器两份新测量。省略 `opening` 时只能比较外轮廓，返回 `need_inner_opening` 或其他观测不足的原因。已测得内壁和底部时，可以传入下列模型。这里的变量应来自当前场景的测量。

```python
opening = dict(
    shape="box",  # 也可以是 "ellipse"
    size_m=[inner_length, inner_width, inner_depth],
    center_xyz=[rim_x, rim_y, rim_z],
    yaw=short_axis_degrees,
)
q = robot.task_geometry(o, "contain", reference=container, opening=opening)
print(q["status"], q.get("fit_consistent"), q.get("contained_consistent"))
```

`fit_consistent` 评估竖直、居中、短轴对齐的候选能否完整放入。`fit_margin_m` 取水平单侧余量和深度余量中的较小值。`contained_consistent` 另行对照**当前观测位置**，检查侧壁、上沿、底部三个方向。接触底部时下沿间隙通常接近零，此时可返回未知。输入开口与参考物外轮廓冲突时不会给出通过结论。这里假定内腔截面沿高度不变，未测得的缩口、内壁凸起、夹爪进出间隙和物体倾斜仍需要单独检查。

## 搬运时物体扫过的空间

`adaptive` 中需要 OpenVL 的持物关联和 GAPH 的运动预检。读取 `robot.held_pose(side)` 确认存在可靠的持物估计，再把期望物体中心传给 `robot.carry_preview(side, center_xyz, instance_id=o.id)`。该接口只做预检。夹持关系变化或身份冲突时要先核实持物。

成功获得单段运动预览后，检查返回值中的 `occupancy`。算法将手内物体的包围盒沿夹爪直线平移和最短旋转路径分段变换，考虑手内偏移、旋转弧线、估计误差与预检终点偏差。短轴未知时使用水平对角线包络。

- `min_xyz` 和 `max_xyz` 描述整段扫过的范围。`goal_min_xyz` 和 `goal_max_xyz` 描述预估终点。
- `min_table_margin_m` 是相对桌面的最小余量。`checked_ids` 仅列出当前有可靠多视角测量的独立障碍物。`overlaps` 列出可能重叠的编号和首次出现的分段，分段从 0 开始。
- `inspect_overlap` 表示需要分辨起始接触、期望的支撑接触和途中障碍。即使是 `no_known_overlap`，也可能没有任何可用的障碍物记录。预览不保证真实关节轨迹、另一只手、未观测区域以及滑移后的净空。

离线回归见 [test_gaph_placement.py](../tests/test_gaph_placement.py)。
