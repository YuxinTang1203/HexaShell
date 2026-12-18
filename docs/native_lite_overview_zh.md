# Native Lite 使用说明

`codex/native-lite` 从 HexaShell 的 `7988c6a` 分出，主要改动在 RoboDojo 的 Python 执行环境。单臂和双臂都能查询物体的观测历史，预估抓取位置、放置余量和搬运间隙。模型仍需自己决定何时复测、移动或重试。

## 默认用法

沿用原来的 RoboDojo 启动命令。在未启用反馈和后台记录时，默认提供 OpenVL 和 GAPH。下面的示例在策略的 Python 单元内运行，目标描述按场景替换。

```python
red = openvl.find("red block")
blue = openvl.find("blue block")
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
| 默认查询 | 无需额外设置 | OpenVL 和 GAPH 可用 |
| 原生对照 | `export HEXASHELL_QUERIES=""` | 关闭新增查询 |
| 加入支撑关系查询 | `export HEXASHELL_QUERIES=openvl,gaph,pos` | 用 `robot.query("pos", red, blue)` 检查当前支撑关系，证据不足时返回未知 |
| 只记录 | `export HEXASHELL_SHADOW=1` | 保存证据与状态，便于离线回放 |
| 物理反馈 | `export HEXASHELL_FEEDBACK=physical` | 单元结束后提示动作异常和条件变化，可用 `robot.expect`、`robot.track` 和 `robot.recent` |

显式启用非空查询列表时不能同时开启后台记录或反馈。可单独设置 `HEXASHELL_SHOW_TIME=1` 显示剩余时间。

## 验证与延伸阅读

在已安装项目依赖和 pytest 的策略环境中，从仓库根目录运行以下模拟测试。占位密钥只用于本地测试启动检查。

```bash
OPENAI_API_KEY=test-only python -m pytest -q tests/test_queries.py tests/test_physical.py tests/test_progress.py
```

- [OpenVL 视觉记忆](openvl_zh.md)说明如何复测物体、比较外观和解读身份不确定性。
- [GAPH 示例](gaph_api_zh.md)介绍抓取候选、放置边距和直线路径检查。路径检查只覆盖桌面与指定障碍物。
- [感知状态](perception_state_zh.md)和[多视角融合](geometry_fusion_zh.md)解释测量来源、过期和冲突。
- [物理反馈](physical_feedback_zh.md)和[后台记录](native_lite_zh.md)说明条件跟踪、日志与回放。
- [恢复实验](repair_study_zh.md)和[查询短测](query_short_zh.md)记录实验配置与限制。部分脚本依赖本地轨迹和仿真夹具。模拟测试和离线回放无法证明在线任务成功率提高。
