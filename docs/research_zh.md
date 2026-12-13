# 在 HexaShell 中运行 PoS、OpenVL 和精简版 GAPH

这个分支以 HexaShell 上游 `7988c6a` 为基础，迁移范围是 RoboDojo 双臂 RGB 配置。三个模块从原项目的 `gaph_minimal.json` 所选实现迁入，共用 HexaShell 的 Episode、沙箱、Scene、SAM3 和 Driver v2。策略进程无需导入 PyRUA。原始项目仅用于可选的新旧结果对照。

## 直接运行

在配置好的工作区执行以下命令。第一条使用合成图像和脚本回复，不启动仿真。第二条会调用已配置的在线模型和 SAM3，在 GPU 上运行一次 RoboDojo。

```bash
cd /home/yuxin/code/HexaShell
bash scripts/check_research.sh
bash scripts/run_research.sh general_pickup 1 19 0
```

参数依次为任务、评测种子、布局、GPU 编号。可继续传入局数和日志名称。在线命令默认使用全量组合。运行前需要 RoboDojo 仿真环境可用，SAM3 正在服务，模型端点已配置。本机 `config/env.sh` 引用了已有的模型凭据配置，文件由 Git 忽略。可设置自己的 `HEXASHELL_API_BASE`、`HEXASHELL_MODEL` 和 `OPENAI_API_KEY`。其他机器的安装步骤见下文。

| 运行方式 | 设置 |
|---|---|
| PoS + OpenVL + 精简 GAPH | `HEXASHELL_RESEARCH=full` |
| 任意子集 | 例如 `HEXASHELL_RESEARCH=pos,openvl` 或 `HEXASHELL_RESEARCH=gaph` |
| 原生智能体 | `HEXASHELL_RESEARCH=off` |

```bash
HEXASHELL_RESEARCH=off bash scripts/run_research.sh general_pickup 1 19 0
HEXASHELL_RESEARCH=pos,openvl bash scripts/run_research.sh general_pickup 1 19 0
HEXASHELL_SCRIPT="$PWD/bench/research_smoke.py" bash scripts/run_research.sh general_pickup 1 19 0
```

最后一条用固定脚本在扩展坞场景中测试感知和运动预检。它不调用模型、不移动手臂。评测器会记录未完成，因为任务要求把扩展坞抬高 10 厘米。请检查 `cells.jsonl` 中的测量、Fast 参数、AGP 投影、预检结果和零步数。该脚本中的查询语句只用于这个开发场景。

原生部署文件默认 `research: "off"`，便于继续使用上游工具。研究启动脚本默认 32 个执行回合、32 次共享 HTTP 请求、480 秒、每次最多 2400 个输出 Token、单次超时 90 秒。全量模式下，维护、重试、压缩和执行共用 HTTP 上限。关闭研究模块时沿用原生回合限制，HTTP 上限不生效。跨配置比较时请核对实际请求数。可通过同名大写环境变量加 `HEXASHELL_` 前缀覆盖设置，例如 `HEXASHELL_RESEARCH_MAX_REQUESTS=48`。

## 三个模块如何协作

1. [PoS](../hexashell/research/pos/) 在每个任务开始时建立任务状态，跟踪未完成目标、动作结果和证据时间。它按事件安排状态更新、必要时修复，再由独立的 Sentinel 调用审核。维护请求只提供 `submit_harness_state`，不能执行机器人动作。每轮执行请求只附上当前的 `POS_CONTEXT` 和 `COMPOSITE_HANDOFF`。上下文压缩后从状态对象重新构造。可在 Python 工具参数中提供 `step` 说明目标、阶段和预期结果。
2. [OpenVL](../hexashell/research/openvl/) 提供模型工具 `Visual_Grounding_Tool`、`Zoom_In_Tool`、`Recall_Images`。文本测量使用原生分割结果，分数差阈值为 0.10，重复掩码 IoU 阈值为 0.90。存在竞争目标时 `robot.measure(text)` 会中断当前单元并交付编号图。已执行的动作不会回滚或重放。用对应的绑定 ID 和从 1 开始的编号调用 `robot.locate_candidate(binding_id, n)`。原生 `robot.find(cam, text)` 仍返回按分数排序的掩码列表，索引与编号图不能混用。编号图由 HexaShell 在 CPU 上绘制。
3. [精简 GAPH](../hexashell/research/gaph/) 读取同一个已测量实例。Fast 给出一个可编辑的垂直抓取建议，方向或几何缺失时返回 `None`。AGP 独立提供同步掩码、相机和三角测量等几何运算。两者不会发动作。移动后必须重新确认实例，重新测量后旧工作区失效。建议是字典副本，不会自动更新。

模型可以在原生 Python 单元中这样使用工具。

```python
o = robot.measure("red block")
if o.found:
    p = robot.fast_grasp(o)
    if p is not None:
        print(robot.goto(**p["pregrasp"], dry_run=True))
    w = robot.agp(o)
    cam = w.cameras[0]
    hits = w.on_plane(cam, w.pixels(cam), o.top)
    print(hits["xyz"][hits["valid"]].shape, w.pairs)
```

`dry_run=True` 只检查指定姿态的可达性。原生运动用 `robot.goto`，夹爪参数为 `grip`。AGP 像素为行、列，原生投影接口为 x、y。世界距离使用米，角度使用度。AGP 另提供 `rays`、`project`、`triangulate`、`fit_axis`、`fit_plane`、`extent` 和 `slice_points`。精简版不包含旧版候选库、强制执行、自动补抬或 CIE。

OpenVL 的 `visual_data`、`visual_candidate`、`visual_project`、`locate_candidate`、`visual_find` 和 `visual_context` 在单元中可直接调用，也可通过 `robot` 调用。普通 `robot.look("head")` 保留未标注像素。带标记的图、裁剪图和过时的帧不作为当前原始证据。每次回复最多交付 8 张新图，超出后会提示下一轮再请求。OpenVL 和 GAPH 需要可用的 SAM3，初始化失败会记录错误。

主动提交 `finish(status="success", summary=...)` 时，PoS 需要当前证据和整任务审核。未批准时，智能体获得原因并可继续。其他结束状态保留原生语义。仿真器可以先自动结束，最终成绩始终来自 RoboDojo。默认给维护分配总预算的 20%，按剩余预算和阶段数安排调用，预留执行与结束审核时间。用 `HEXASHELL_POS_BUDGET_FRACTION` 和 `HEXASHELL_POS_STAGE_S` 调整。脚本模式不消费辅助模型请求。

### PoS 按需维护

启用 PoS 后，默认使用 `HEXASHELL_POS_ADAPTIVE=1`。开局保留原始任务作为未完成目标。每个工具执行后，本地更新动作结果、测量来源、证据时效、子目标和失败反馈。未调用模型维护时，执行上下文的状态标记为 `local_tracking`。若维护失败，状态会显示失败原因。不把夹持反馈或执行模型自述升级为已完成的任务。

正常执行期间，额外的模型维护需要同时满足事件条件、原有调度规则、剩余时间和请求预算。以下情况会申请维护。

- 最近一次反馈报告滑脱或空抓。
- 连续两次工具失败。最后一次为可达性预检时，不因预检失败本身发起模型审核。
- 连续至少 6 个未执行运动的 Python 单元，并且距上次维护已过至少 6 个执行回合。
- 距上次维护或开局已过 12 个执行回合，仍有待处理证据。

默认 32 次共享 HTTP 尝试、480 秒策略预算、维护比例 20%。普通维护最多使用 `max(0, floor(32 × 0.2) - 2) = 4` 次 HTTP 尝试，含重试。普通维护不能用掉给下一次执行和最终审核预留的请求，也不能动用最后一组审核的时间。执行请求仍会消耗全局额度。若 `research_max_requests=0`，仅由时间和事件约束普通维护。小预算下普通维护可能完全由本地跟踪代替。

默认上限下，普通维护最多完成两组状态生成和审核。原版 PoS 的循环检测需要四次有进度评分的状态更新，仅靠这两组审核无法启动。短局仍根据每次动作反馈提示失败原因和恢复办法。研究长任务的循环检测时，请为更多审核配置足够的请求和时间预算，并核对 `health.window_ready`。

主动提交成功时，先检查最后一次运动后有没有可用的原始相机图。缺图时直接要求补拍。证据齐备时仍需独立审核整项任务，最终审核不受普通维护次数限制，但遵守共享总预算。审核格式错误只重试审核，明确驳回仍需修正候选并再次接受审核。若候选只含一个 `world` 对象，且内部恰好是三个物理记录字段和三个任务字段，解析器会把任务字段恢复至原有层级，记录 `pos_world_unpacked`，再执行相同的结构、时效和审核检查。缺项、混杂或冲突不会触发这项兼容处理。审核失败不会提交候选或清除待审证据。仿真器自行结束的局仍按官方判定记录。

设置 `HEXASHELL_POS_ADAPTIVE=0` 可恢复开局状态生成和旧的周期调度。对照时保留相同的研究模块、种子、布局和请求上限，给两次运行使用不同的 `HEXASHELL_RESULT_DIR`。用以下命令检查结果目录。

```bash
.venvs/research/bin/python bench/compare_pos.py results/before results/after --csv results/pos-comparison.csv
```

`pos_schedule.admitted` 表示是否实际发起维护，`event` 是按需触发原因，`trigger` 与 `due` 来自基础调度器。记录里的 `maintenance_calls` 是辅助模型逻辑调用次数，`proactive_attempts` 是普通维护的实际 HTTP 尝试次数，重试也计入。比较时要同时看维护耗时和通过审核的状态数。跳过了不必要维护的短局可能没有审核状态。

### 从候选到动作的检查方法

- 先看 `events.jsonl` 中的 `openvl_measurement_linked`。自动文本测量、编号选择和先 `find` 再测量掩码会记录来源。只有能唯一匹配时才标注编号。收到来源记录不代表模型收到新的图像。
- 再看 `research_context`。PoS 在 `COMPOSITE_HANDOFF` 中提示最新测量、动作和夹爪反馈。跨动作的旧测量会去掉坐标。即使步数没变，同一实例复测也会使之前的来源失效。审核未通过时，保留此前的任务状态和待审核证据。核对 `current_eligible` 与观察序号，避免把先前的判断当作新结果。
- 对于尚未使用几何工具的当前测量，下一次执行请求会收到一次抓取提示。当测得的整体宽度超过夹爪开口或缺少方向时，提示模型考虑用 AGP 检查局部。模型仍可选择原生驱动。Fast 保留支撑面净空，并检查当前夹爪姿态需要的桌面净空。预检从当前机械臂姿态出发，不能把两次独立预检视为整条路径已通过。
- `result.json` 的 `research.gaph` 分开统计提示、Fast 调用、返回有效建议和打开 AGP 的次数。是否采用建议要回查 `cells.jsonl` 与驱动反馈。打开 AGP 不代表做了几何运算，返回建议不代表执行成功。
- 执行请求会显示包含本次和维护在内的剩余请求数。PoS 保留调度器的整轮时间额度，默认状态生成或修复最多使用本轮剩余时间的三分之二，独立审核可以使用其余时间。设置正数 `HEXASHELL_POS_STAGE_S` 时，单次调用仍受该上限约束。超时与格式异常不会跳过状态审核。

## 运行记录

每次启动会在 `results/` 下创建独立目录。`result.json` 记录官方结果、调用次数和研究模块统计。总 Token 已包含维护调用，单列费用不能重复相加。`events.jsonl` 记录每轮动态上下文、审核、预算和证据交接。`transcript.json` 保存原生对话。`cells.jsonl` 保存代码和驱动反馈。`openvl_visual/manifest.json` 索引图像、掩码绑定和历史来源。密钥只由宿主读取。

## 在其他机器安装

需要已经配置好 Isaac Sim、RoboDojo 资产、XPolicyLab 和 SAM3 的环境。先按上游 README 配置 RoboDojo。以下命令在 HexaShell 根目录运行，使用 Python 3.11。准备脚本只创建新的客户端副本，链接已有资产和第三方依赖，加入布局选择补丁并改成单环境运行。目标目录已存在时脚本会退出。

```bash
python3.11 -m venv .venvs/research
.venvs/research/bin/python -m pip install -r requirements.txt -r requirements-research.txt
bash scripts/setup/research_robodojo.sh /path/to/RoboDojo
cp -n config/research.example.sh config/env.sh
bash scripts/check_research.sh
```

按本机路径设置 `config/env.sh` 的仿真 conda 环境名，确保 conda 在 PATH 中。该文件不提交。模型地址和密钥由外部环境提供。Qwen 复现实验使用 `HEXASHELL_QWEN_NO_THINKING=1`、空 `HEXASHELL_REASONING_EFFORT` 和 `HEXASHELL_STREAM=0`，采样温度为零，种子为 1700 加评测种子。

如需和旧版做数值对照，下面两条命令使用原项目环境读取历史实现和归档。它们不启动仿真。

```bash
../pos-openvl-reproduction/.venv/bin/python -B bench/check_pos_parity.py --reference ../pos-openvl-perception-transfer-study
../pos-openvl-reproduction/.venv/bin/python -B bench/check_gaph_parity.py --reference ../pos-openvl-perception-transfer-study
```

## 2026 年 12 月 14 日的本机验证

在单独安装的 Python 3.11 环境运行，策略环境中没有 `pyrualean`。使用 RTX 5080、RoboDojo 自带的 XPolicyLab 客户端和本地 SAM3。评测使用原始任务说明，关闭额外技能和评分阶梯。

- **在线仿真**。在 `general_pickup` 种子 1、布局 19 上，Qwen3.8-Flash 用 38 步把 USB-C 扩展坞抬高到任务要求的 10 厘米，官方计分 100。执行 10 轮，PoS 辅助请求 5 次，共 15 次模型请求。两轮状态更新均通过审核，第二轮先修复了一处过时证据引用。首个单元误用了测量参数，下一轮自行纠正。模型自行决定抓姿，没有调用 Fast 或 AGP。原生评测器自动结束任务。
- **独立接口验证**。同一布局的零动作脚本第一次以简短词组查询，没有找到目标。根据在线局中的外观描述再次查询，得到头部和右腕两个视角。Fast 返回垂直抓取建议，预抓位通过可达性预检。AGP 的平面投影得到 783 个有效目标像素。该脚本不验证抓取成功率。
- **对照回放**。GAPH 和旧版在 6 个布局的 22 次有效测量、40 个相机帧、18 组双目配对上一致。PoS 的 4 套响应结构、6 次状态更新、6 次视觉证据交接和 32 种调度输入与原实现一致。
- **测试**。全仓测试运行通过 1084 项，跳过 12 项。随后加入的 5 个边界测试包含在最终运行的 246 项专项回归中，全部通过。两次测试有重叠。

这是移植验证，单局结果无法推断整体成功率。尚未验证真机或其他仿真基准。
