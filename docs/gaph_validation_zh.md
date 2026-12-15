# 复核修改后的抓姿

在扩展 GAPH 和启用 GAPH 的 adaptive 模式下，先用 `robot.agp(o)` 打开当前测量。无论采用 Fast 建议、重新排序的候选，还是自己编写的程序，都可以把最终接触点和角度交给同一个 `validate_grasp`。这个调用只读，不驱动机械臂。

```python
o = robot.measure("red block")
g = robot.agp(o)
p = robot.fast_grasp(o)
if p:
    c = p["contact"]
    angles = (c["pitch"], c["yaw"], c.get("roll", 0.))
    check = g.validate_grasp(c["xyz"], angles, start_xyz=p["pregrasp"]["xyz"])
    print(check)
```

位置为世界坐标，长度用米，角度按 HexaShell 的 pitch、yaw、roll 顺序用度。省略 `gap_m` 时假设完全张开。若要测试部分张开时的抓姿，传入指垫之间的实际距离，例如 `gap_m=.06` 表示 60 毫米。夹爪控制量 0 到 1 不能直接作为距离使用。移动或同一实例重新测量后，重新打开工作区。

| status | 如何处理 |
|---|---|
| `estimated` | 当前测量支持这个几何假设。仍需检查运动可达性、实际到位、夹持及试抬结果。 |
| `needs_revision` | 查看 `reason` 和 `advice`，调整接触点、角度、开度或接近路径后重算。 |
| `needs_observation` | 缺少视差、轮廓边界、双侧支持或可靠测量。检查目标中心及遮挡，必要时换视角。 |

## 计算和适用范围

- **指垫与开度。** 按实际旋转后的三维闭合方向，在 X5A 指垫内侧布置九条采样线，沿每条线以不超过 0.5 毫米的间隔投影到所有已登记视图。有效线要求中心与两侧轮廓连续，边缘未被裁剪或机械臂遮挡。中心线必须有效，至少两个不同深度各有两条有效线。`bilateral_samples` 记录有效线数。该方法依赖掩码和标定，无法排除中空物体或投影重叠造成的虚假支撑。
- **余量。** 取各有效线两侧最远边缘的包络，总宽记为 `projected_width_m`。半开度减去较远一侧的距离得到 `min_side_margin_m`，再减去测量误差得到 `remaining_margin_m`。后者必须为正。偏心位置即使总宽小于开度，也可能不满足这个条件。
- **净空。** 使用 HexaShell 随附的 X5A 网格建立两块掌部和每指四段的有向包围盒。`clearance_m` 是盒体到水平支撑面的最小净空，采用原生驱动的 1.5 毫米指尖下限。支撑面按无限平面估算。其他型号需要重新标定包围盒和指垫位置。
- **邻物。** 采用当前已测量邻物的有向包围盒，按照邻物误差扩张。可通过 `obstacles=[dict(center=[x, y, z], size=[长, 宽, 高], yaw=短轴角度, error_m=误差, instance_id=编号)]` 增补非目标障碍。发现潜在重叠时返回 `obstacle_id` 和 `collision_phase`。保守包围盒可能导致误报，未测量的障碍没有参与计算。
- **扫掠。** 传入 `start_xyz` 时假设夹爪姿态和开度保持不变，用分离轴求连续直线平移中各盒体可能接触的时间区间。省略起点只检查终点。两种情况下都检查由当前开度到完全闭合的手指扫掠。实际旋转、绕行、全臂、另一只手和搬运中的持物需要另行检查。该结果不能代替 Driver 的原生路径预检，也不能证明物体身份、摩擦力或物理夹持稳定性。

验证代码见 [validation.py](../hexashell/research/gaph/validation.py)。可用 `python -m pytest -q tests/test_gaph_validation.py` 在本地验证 CAD 顶点覆盖、原生 RGB 测量、沙箱调用和修改后的反例。
