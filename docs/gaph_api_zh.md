# HexaShell 的三个 GAPH 查询

codex/native-lite 工作区的 RoboDojo 策略默认提供这三个查询。单臂和双臂的 Python 单元都可以直接使用 gaph。旧的 robot.query("gaph", a, b) 仍可使用。

```bash
# 默认配置
unset HEXASHELL_QUERIES HEXASHELL_FEEDBACK HEXASHELL_SHADOW

# 需要原生对照时，显式设为空字符串
export HEXASHELL_QUERIES=""
```

显式启用旧的反馈或后台记录实验时，沿用该实验原配置，不自动加入 GAPH。

三个函数都读取已有测量，接受 Thing 或编号，返回字典。不会移动机械臂、发起新测量或阻止动作。sources 记录测量步数、是否仍为当前读数和警告。位置以米计，角度以度计。

```python
red = robot.measure("red block")
blue = robot.measure("blue block")

plan = gaph.grasp(red, arm="right")
if plan["status"] == "candidate":
    print(plan["pregrasp"], plan["contact"])
    print(robot.goto(**plan["pregrasp"], dry_run=True))

for xy in [(-0.009, 0.024), (0.018, 0.00655)]:
    fit = gaph.place(red, blue, offset=xy, yaw=110)
    print(xy, fit.get("inset_mm"), fit["status"])

route = gaph.clearance(red, (0.12, -0.12, 0.92), [blue], start=(0.24, -0.13, 0.92))
print(route.get("gap_mm"), route.get("by_id_mm"), route["status"])
```

- grasp 复用研究版 Fast 的竖直抓取几何，返回可编辑的预抓和接近参数。默认按物体所在侧选手。仍需用原生预演检查可达性，闭爪另行决定。过期位置不生成抓取候选。
- place 计算完整轮廓相对底座的最小边距。offset 沿世界 XY 轴，yaw 表示物体短轴方向，省略时沿用测量朝向。负值表示可能悬伸。旧尺寸只供假设计算，边距不能证明稳定。
- clearance 复用研究版搬运包围盒计算，限制为物体中心沿直线移动、姿态固定。默认起点是当前测得的物体中心。指定 start 可预演抬升后的一段。传入 [] 只检查桌面。负间隙表示包围盒可能重叠，含测量误差余量。未检查机械臂、手指、未列出的障碍物或实际关节轨迹。

## 本地复测

从工作区根目录执行 bash bench/gaph_smoke.sh。需要本机既有 CPU7 轨迹和 paired-v1 的 MuJoCo 夹具。未调用在线模型。六个模拟布局使用同一套脚本预演、抓取和抬升。路径复测只比较直达段和抬高的水平段。测试覆盖几何工具，不衡量模型自发使用率。
