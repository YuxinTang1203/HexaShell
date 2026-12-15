# 检查运动过程中可能碰到的物体

`w.validate_trajectory` 可以在同一个 AGP 工作区检查一条包含多个路点的夹爪路径。每个路点指定夹爪中心的世界坐标 `xyz`、姿态 `angles` 和指垫间距 `gap_m`。坐标和间距用米，角度按 HexaShell 的 pitch、yaw、roll 顺序用度。

```python
o = robot.measure("red block")
w = robot.agp(o)
p = robot.fast_grasp(o)
if p:
    path = [
        dict(xyz=q["xyz"], angles=(q["pitch"], q["yaw"], q.get("roll", 0.)), gap_m=.08)
        for q in (p["pregrasp"], p["contact"])
    ]
    print(w.validate_trajectory(path))
```

在两个路点之间，检查器对位置和指垫间距做线性插值，对姿态沿最短旋转弧插值。需要控制旋转方向或旋转超过 180° 时，请增加中间姿态。开度范围是 0 到 0.089 米。要检查闭合过程，请追加同位置、同角度、开度减小的路点。该接口不会自动添加闭爪动作。可通过 `obstacles` 追加邻物，格式见[抓姿复核](gaph_validation_zh.md)。默认净空 `clearance_m` 为 1.5 毫米。

## 全臂与双臂

宿主的 `validate_arm_trajectory` 读取 X5A 的正运动学链、关节角序列和开度序列，检查底座、连杆、手掌、相机、指爪与邻物的潜在重叠。除固定底座外，也检查各部件与水平支撑面的净空。两个手臂都有输入时，额外检查两臂之间的重叠。

```python
from hexashell.research.gaph.arm_sweep import validate_arm_trajectory

report = validate_arm_trajectory(
    driver.chains,
    paths={"right": [q0, q1, q2], "left": [left_now]},
    gaps={"right": [.08, .08, .04], "left": .07},
    obstacles=boxes,
)
```

每个 `q` 是六个关节角，单位为弧度。左右臂的路点必须按相同时间对齐，给定单点的手臂在整个过程中保持静止。开度可指定为常数或与本臂路点一一对应的数组。输入路径需要包含起点。区间内按关节角和开度线性插值，不按夹爪中心直线插值。该函数检查给定路径的几何，不求解关节角，也不检查关节限位。

## 持物体积

整臂检查可通过 `carried` 接收随夹爪运动的物体包围盒。以右臂为例，传入 `{"right": dict(relative=T_hand_object, size=o.size, oriented=True, error_m=.003, instance_id=o.id)}`。其中 `relative` 是从物体坐标系变换到夹爪中心坐标系的 4×4 刚体变换，物体局部 X 轴沿短轴，Y 轴沿长轴。尺寸仍用原生的长、宽、高顺序。若只知道物体竖直轴，设置 `oriented=False`，以长宽对角线作水平包络。示例假设误差为 3 毫米，实际应使用当前估计。

验证器将每侧半尺寸增加误差余量，并按物体相对手腕的最大半径计算整段运动的位移上界。持物同时参与支撑面、静态邻物、另一只手臂及对侧持物的检查。调用方应从静态邻物中排除同一个已关联的持物。返回的 `carried_ids` 按手臂列出已检查的实例编号。物体位置未知时传入 `{"right": None}`，已发现的冲突仍会报告，其余情况保留不确定状态，`unknown_carried_arms` 列出未能建模的手臂。空手省略对应键。

该估计假设整个区间内保持刚性夹持。松爪、重新抓取或观测到滑移时需要分段并更新变换。如果持物与桌面本来就在接触，起始阶段也可能出现净空警告。工作区的手部轨迹检查不携带物体，只有宿主整臂检查支持上述参数。

## 如何读结果

- `estimated` 表示在提供的几何和插值假设下没有检测到重叠。检查 `obstacle_count`、`support_checked` 和 `scope`，明确哪些物体、平面和机械结构实际参与评估。
- `needs_revision` 表示某个检查姿态的包围盒净空不足。根据 `reason` 区分支撑面、邻物和双臂冲突。`segment` 从 0 开始，`fraction` 是段内采样比例，`part` 和 `obstacle_id` 指出相关部件。该位置是一次发现冲突的位置，未必是第一次接触的位置。
- `needs_observation` 表示在当前预算或分辨率内无法排除重叠。可以增加净空、缩短路径或细分区间后重算。每次最多传入 512 个路点、128 个障碍物，最多检查 4096 个子区间，每段二分深度上限为 16。

检查器先用区间中点的姿态建立有向包围盒。夹爪的位移上界包含平移距离、旋转角乘以最远角点半径和单侧指爪行程。整臂则按各上游关节的转角和力臂长度上界求和。分离轴上的余量超过整个区间的位移上界后，才可以排除该区间。仍可能重叠时继续二分。预算不足会保留不确定结果。

本方法使用 X5A 的保守包围盒和静态障碍估计。未观测到的物体、同臂自碰撞、意外滑移和控制跟踪误差均不在该模型内。实际手指间隙可能滞后于指令。轨迹检查不能代替[抓姿的双侧投影与开度复核](gaph_validation_zh.md)，也不能证明真实机器人安全通过。

本地测试命令为 `python -m pytest -q tests/test_gaph_sweep.py`。测试包含端点均无冲突、中间旋转或开合时出现冲突的路径，也包含双臂同步运动、静止对侧臂和测量工作区调用。
