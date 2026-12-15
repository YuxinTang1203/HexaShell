# 在 HexaShell 里编写几何程序

在启用扩展 GAPH 的 `adaptive` 或 `gaph` 模式中，先用 `robot.measure` 选定实例，再用 `robot.agp(o)` 打开它的几何工作区。下列计算在同一个 Python 会话内完成，不请求模型，不移动机械臂，也不把推算结果写入测量记录。精简模式保留原有接口。

所有三维点都用世界坐标，单位为米。角度用度，图像位置为行、列。每次调用都检查原始观测是否仍然有效。机械臂运动、同一实例复测甚至复测失败后，重新获取有效观测再打开工作区。先前返回的数组只是副本，不能自动跟踪物体。跨物体比较时，调用者需要保证两个点集来自相容的时刻和坐标系。

## 从多视角轮廓估计局部形状

以下示例聚焦在目标中心附近 12 厘米见方的空间。目标超出范围时可扩大边界，同时增大网格间距控制开销。

```python
import numpy as np

o = robot.measure("red block")
w = robot.agp(o)
center = np.asarray(o.center)
h = w.visual_hull(center - .06, center + .06, spacing=.004)
if h["status"] == "estimated":
    print(w.keypoints(h["points"])["span_m"])
    print("边界截断", h["clipped"], "未知格数", h["unknown_count"])
else:
    print(h["reason"])
```

`visual_hull(low, high, spacing=.004)` 至少需要一组具备足够视差的相机。网格按三个轴均分，实际间距 `step_m` 不超过给定值。每次最多计算 262144 格，分批投影，每批最多 8192 格。

- `points` 只保留在所有相机中都落入目标可见轮廓的格心。任一可见视图明确排除的格子会被剔除。
- 机器人遮挡、超出图像边界或在相机背后的格子，如果没有其他视图能排除它，就计入 `unknown_count`。
- `surface` 是与明确排除的格子相邻的保留点。搜索框边缘和遮挡本身不会生成表面。若 `clipped` 为真，估计轮廓触及搜索边界，此时用整组点计算尺寸可能低估范围。

轮廓相交允许多种深度解释。例如杯口可能被填实。不能据此断定容器内部可用、有真实接触、沿途无碰撞或抓取能够成功。网格间距只代表采样分辨率。

## 拟合局部操作坐标系和形状

选取能代表同一表面的点集。下面假设 `patch` 是上表面的点，`target` 和 `reference` 是待比较的两个物体的点集，均为 N×3 数组。

```python
frame = w.surface_frame(patch, toward=np.mean(patch, axis=0) + [0, 0, .1], tangent=[1, 0, 0])
if frame["status"] == "OK":
    local = (target - frame["origin"]) @ frame["axes"]
    world = local @ frame["axes"].T + frame["origin"]
    print(frame["rms_m"], w.keypoints(target, frame=frame)["span_m"])
    print(w.relation(target, reference, frame=frame)["local_delta_m"])
```

- `surface_frame` 以拟合平面的点集中心为原点。三个列向量组成右手系，局部 +Z 朝向指定的世界点 `toward`，+X 沿给定方向 `tangent` 在平面上的投影。省略提示时方向由数值规则决定。点集共线时返回 `DEGENERATE`。
- `keypoints` 返回盒中心 `center`、点集均值 `centroid` 和沿三轴分别取得极值的实际样本 `minima`、`maxima`。这些点仍用世界坐标。盒子的 `low_m`、`high_m`、`span_m` 使用指定坐标系。
- `relation` 计算两个盒中心的差，顺序为目标减参考。每轴 `overlap_m` 为负时表示间隔，`containment_margin_m` 为负表示目标超出参考盒。盒子重叠不能证明真实物体接触。
- `fit_circle(rim)` 适用于边沿点，`fit_cylinder(wall, axis=None)` 适用于侧壁点。无轴提示时尝试三个主方向，选择径向均方根误差最小的一项，无法区分时返回 `DEGENERATE`。不完整侧壁容易偏离主方向，已知方向时可传入 `axis`。两者均拒绝覆盖不足 30° 的拟合弧，返回 `OK` 仅说明拟合可解。还应检查 `coverage_deg`、`rms_m`、`radius_m` 和 `direction`。圆柱 `span_m` 是采样到的轴向跨度。

## 自定义截面搜索

下面的程序改变接触高度和闭合方向，按几何余量选择最多三个待复核截面。示例沿用上文中的实例和工作区。

```python
stations = center + np.array([[0, 0, dz] for dz in (-.005, 0, .005)])
batch = w.search_sections(stations=stations, yaws=range(0, 180, 15), limit=3)
for i in batch["indices"]:
    proposal = batch["probes"][i]
    print(proposal, batch["checks"][i]["min_side_margin_m"])
    print(w.validate_grasp(proposal["xyz"], (90, proposal["yaw"], 0)))
```

`stations` 是世界坐标点列。省略时使用默认接触点。可选的 `target_region=[low, high]` 只限制点中心。搜索采用垂直接近、水平截面，偏航角 0° 表示沿世界 X 轴闭合。每次最多 128 个组合，`limit` 只限制返回候选数。`indices` 指向原始探测顺序，`hypotheses` 保留单侧余量为正的候选，按余量从大到小排序。检查全部 `checks` 可看到遮挡、边缘截断或截面不连通等拒因。已有自定义方案时，可直接调用 `w.check_sections([{"xyz": center, "yaw": 35}])` 批量检查。

搜索阶段只估计投影截面。修改中心、角度或夹爪开度后应重新检查实际方案，用原生运动预览检查可达性和路径。参考[工作区回归测试](../tests/test_gaph_workspace_ext.py)。
