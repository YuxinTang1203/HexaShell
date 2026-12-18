# Native Lite 使用说明

`codex/native-lite` 从 HexaShell 的 `7988c6a` 分出，主要改动在 RoboDojo 的 Python 执行环境。单臂和双臂都能查询物体的观测历史，预估抓取位置、放置余量和搬运间隙。模型仍需自己决定何时复测、移动或重试。

## 2026 年 12 月 18 日更新

- **观测时间**。用 `thing.last_seen_step` 查看成功测量时的物理步数，用 `thing.current` 判断测量是否属于当前同步帧。动作执行到一半报错也可能让旧坐标过期。旧值仍可读取，需要当前位置时请重新测量。
- **物体身份**。OpenVL 在复测时结合相机视角、相似物体和抓放记录判断能否沿用原编号。`openvl.track(red)["instance_id"]` 为 `None` 时，当前证据不足以关联原目标。
- **任务记忆**。PoS 默认开启。可登记支撑或距离条件，查看当前和上次明确的判断，也可读取最近 64 条动作记录。预演不计入历史。条件满足不代表整项任务完成。

## 默认用法

沿用原来的 RoboDojo 启动命令。在未启用反馈和后台记录时，默认提供 OpenVL、GAPH 和 PoS。下面的示例在策略的 Python 单元内运行，目标描述按场景替换。

```python
red = openvl.find("red block")
blue = openvl.find("blue block")
pos.remember("红块在蓝块上", relation="on", objects=[red, blue])
print(pos.check("红块在蓝块上"))
print(pos.history(3, action="gripper"))
print(openvl.track(red))
print(gaph.place(red, blue, offset=(0, 0)))
```

`find` 调用原生测量。已有 `robot.measure` 的结果也可以直接传给这些工具。移动后重新测量，再用 `openvl.compare` 对比首次清晰观测。外观相似不能确认身份。放置结果中的 `inset_mm` 为负时，估计轮廓有部分超出底座。正值也不能保证放稳。

## 选择运行方式

在策略进程启动前设置环境变量。切换模式前先清除上次的配置。

```bash
unset HEXASHELL_QUERIES HEXASHELL_FEEDBACK HEXASHELL_SHADOW HEXASHELL_FEEDBACK_PREVIEW HEXASHELL_SHOW_TIME
```

| 目的 | 清除后执行的命令 | 行为 |
| --- | --- | --- |
| 默认查询 | 无需额外设置 | OpenVL、GAPH 和 PoS 可用 |
| 原生对照 | `export HEXASHELL_QUERIES=""` | 关闭新增查询 |
| 只用任务记忆 | `export HEXASHELL_QUERIES=pos` | 保留条件检查和动作历史，关闭 OpenVL 和 GAPH |
| 只记录 | `export HEXASHELL_SHADOW=1` | 保存证据与状态，便于离线回放 |
| 物理反馈 | `export HEXASHELL_FEEDBACK=physical` | 单元结束后提示动作异常和条件变化，可用 `robot.expect`、`robot.track` 和 `robot.recent` |

显式启用非空查询列表时不能同时开启后台记录或反馈。可单独设置 `HEXASHELL_SHOW_TIME=1` 显示剩余时间。

## 验证与延伸阅读

在已安装项目依赖和 pytest 的策略环境中，从仓库根目录运行以下模拟测试。占位密钥只用于本地测试启动检查。

```bash
OPENAI_API_KEY=test-only python -m pytest -q tests/test_queries.py tests/test_physical.py tests/test_progress.py
```

2026 年 12 月 18 日的本地回归测试覆盖 17 个测试文件，135 项全部通过，包括身份存疑时的目标判断、单相机复测、观测过期和动作异常后的状态检查。此次未运行在线模型对照实验。

[模块对照实验](../bench/module_trials.py)在抬升、定点放置和堆叠三个任务上比较关闭查询、单独开启各模块和全部开启这五种配置。用 `bash bench/module_trials.sh dry /path/to/dry` 检查环境。`live` 会请求在线模型，需另选空目录，避免复用 dry 的结果。`verify` 使用已保存的结果回放。

- [PoS 任务记忆](pos_zh.md)介绍目标登记、动作历史和短测结果。
- [OpenVL 视觉记忆](openvl_zh.md)说明如何复测物体、比较外观和解读身份不确定性。
- [GAPH 示例](gaph_api_zh.md)介绍抓取候选、放置边距和直线路径检查。路径检查只覆盖桌面与指定障碍物。
- [感知状态](perception_state_zh.md)和[多视角融合](geometry_fusion_zh.md)解释测量来源、过期和冲突。
- [物理反馈](physical_feedback_zh.md)和[后台记录](native_lite_zh.md)说明条件跟踪、日志与回放。
- [恢复实验](repair_study_zh.md)和[查询短测](query_short_zh.md)记录实验配置与限制。部分脚本依赖本地轨迹和仿真夹具。模拟测试和离线回放无法证明在线任务成功率提高。
