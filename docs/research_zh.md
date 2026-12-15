# 在 HexaShell 中运行 PoS、OpenVL 和 GAPH

这个分支以 HexaShell 上游 `7988c6a` 为基础，迁移范围是 RoboDojo 双臂 RGB 配置。三个模块从原项目的 `gaph_minimal.json` 所选实现迁入，共用 HexaShell 的 Episode、沙箱、Scene、SAM3 和 Driver v2。策略进程无需导入 PyRUA。原始项目仅用于可选的新旧结果对照。

建议先用 `minimal_native`。它沿用 HexaShell 完整操作说明、原生感知和驱动，叠加 PyRUA 的 PoS、OpenVL 与精简 GAPH。扩展实验使用 [adaptive 模式](adaptive_zh.md)。[GAPH 使用指南](gaph_zh.md)包含可编程工作区、原生动作复核和针对 AGP 的三组对照。

| 比较项 | `minimal_native` | `adaptive` |
| --- | --- | --- |
| 感知 | 原生 Scene 测量，OpenVL 负责目标选择与来源关联 | 共用原生测量，另跟踪物体身份、部件和夹持关系 |
| GAPH | 可选 Fast 和 AGP，模型决定是否使用或修改 | 自动查询几何、排序候选、预检路径、增量更新 |
| 执行 | 模型调用原生 `goto` 和 `gripper`，保留驱动自身检查 | 另有操作阶段、显式 `approach`、闭爪与搬运限制、恢复建议 |
| PoS | PyRUA 精简组合的事件调度与完成审核 | 增加基于操作状态和证据的审核触发与限制 |
| 用途 | 评估迁移后精简组合的效果 | 单独研究自动干预、执行连续性及其代价 |

两种模式都由模型决定动作。两者的差异涉及三个模块，直接比较无法分离 GAPH 的贡献。`--ablation` 是扩展模式的消融，不能用来估计精简组合中单个模块的作用。

统一请求上限 `HEXASHELL_PAIRED_REQUEST_LIMIT` 默认为 0，正值会覆盖下文请求上限并同时约束原生组。

## 直接运行

在配置好的工作区执行以下命令。第一条使用合成图像和脚本回复，不启动仿真。第二条会调用已配置的在线模型和 SAM3，在 GPU 上运行一次 RoboDojo。

```bash
cd /home/yuxin/code/HexaShell
bash scripts/check_research.sh
bash scripts/run_research.sh general_pickup 1 19 0
```

参数依次为任务、评测种子、布局、GPU 编号。可继续传入局数和日志名称。在线命令默认使用 `minimal_native`。运行前需要 RoboDojo 仿真环境可用，SAM3 正在服务，模型端点已配置。本机 `config/env.sh` 引用了已有的模型凭据配置，文件由 Git 忽略。可设置自己的 `HEXASHELL_API_BASE`、`HEXASHELL_MODEL` 和 `OPENAI_API_KEY`。其他机器的安装步骤见下文。

| 运行方式 | 设置 |
|---|---|
| 自适应调度与任务几何 | `HEXASHELL_RESEARCH=adaptive` |
| [独立消融](adaptive_zh.md#独立消融) | `adaptive_no_pos`、`adaptive_no_openvl`、`adaptive_no_gaph` |
| PyRUA 冻结版精简组合，Fast 和 AGP 按需使用 | `HEXASHELL_RESEARCH=minimal` |
| 研究脚本默认，保留 HexaShell 全部操作说明，其余沿用精简组合 | `HEXASHELL_RESEARCH=minimal_native` |
| 三模块加自动抓姿提示和按需维护 | `HEXASHELL_RESEARCH=full` |
| 任意子集 | 例如 `HEXASHELL_RESEARCH=pos,openvl` 或 `HEXASHELL_RESEARCH=gaph` |
| 原生智能体 | `HEXASHELL_RESEARCH=off` |

```bash
HEXASHELL_RESEARCH=off bash scripts/run_research.sh general_pickup 1 19 0
HEXASHELL_RESEARCH=pos,openvl bash scripts/run_research.sh general_pickup 1 19 0
HEXASHELL_SCRIPT="$PWD/bench/research_smoke.py" bash scripts/run_research.sh general_pickup 1 19 0
```

最后一条用固定脚本在扩展坞场景中测试感知和运动预检。它不调用模型、不移动手臂。评测器会记录未完成，因为任务要求把扩展坞抬高 10 厘米。请检查 `cells.jsonl` 中的测量、Fast 参数、AGP 投影、预检结果和零步数。该脚本中的查询语句只用于这个开发场景。

原生部署文件默认 `research: "off"`。单局研究脚本选择 `minimal_native` 和 Driver v2，模型和预算从部署文件及环境配置读取。研究环境示例只在模型名为 `qwen3.8-flash` 时载入 [Qwen 配置](../config/qwen.sh)。

### 对齐模型与预算

| 设置 | 历史配置 `history`，默认 | 短测 `smoke`，显式选择 |
|---|---|---|
| 推理 | `reasoning_effort=high`，不发关闭思考参数 | `enable_thinking=false`，模板也关闭 |
| 采样 | 不设温度和模型随机种子 | 温度 0，种子 1700 加评测种子 |
| 每请求输出上限 | 8192 token | 2400 token |
| 每局决策轮数、时间 | 100 轮，5400 秒 | 32 轮，480 秒 |
| 单次请求超时 | 900 秒 | 90 秒 |
| 共享 HTTP 请求上限 | 无额外上限 | 32 次，含维护、重试和压缩 |

依据是 [PyRUA 早期归档的实际设置](https://github.com/YuxinTang1203/pos-openvl-reproduction/blob/0795e71/logs/robodojo-fusion-20261114/run-settings.json)。归档任务为插管。这里对齐模型请求和可用时间，保留各框架的原生工具和历史管理。核对 `result.json` 的 `settings`、`tokens.reasoning` 和实际请求数。旧版 `config/env.sh` 若写死 32 轮、禁用思考或清空推理强度，请移除这些覆盖项，并按 [示例](../config/research.example.sh) 在加载模型后引入 `qwen.sh`。

单局 Qwen 和批量计划都从 [research_budgets.conf](../config/research_budgets.conf) 读取预算。批量短测只需在启动 Python 前指定 `HEXASHELL_QWEN_PROFILE=smoke`，不用重复指定轮数和时间。历史配置下四组消融默认共享 100 次请求，短测下为 32 次。上限按每局计算。

批量参数优先级从高到低为命令行或 Python 的显式参数、启动进程的环境变量、配置文件默认值。`--turns`、`--seconds`、`--limit` 分别覆盖 `HEXASHELL_MAX_TURNS`、`HEXASHELL_BUDGET_S`、`HEXASHELL_PAIRED_REQUEST_LIMIT`。仅指定 `--limit` 时同步设定决策轮数。批量计划在加载单机 `env.sh` 前生成，单机配置应保留已有预算变量。可先执行以下命令查看计划，确认后再加 `--run`。

```bash
HEXASHELL_QWEN_PROFILE=smoke .venvs/research/bin/python -m bench.adaptive_suite general_pickup --layouts 19 --seed 1
```

## PyRUA 精简版基线

`minimal` 对应 PyRUA 的 `outputs/reach/minimal-v1/after` 冻结配置。它在 HexaShell 里运行 PoS、OpenVL、原生多视角测量和两个可选的 GAPH 工具。运行不需要安装 PyRUA。原生默认值仍为 `off`，研究脚本默认 `minimal_native`。以 32 次共享请求、480 秒、Driver v2 运行一个布局可用以下命令。

```bash
HEXASHELL_QWEN_PROFILE=smoke HEXASHELL_RESEARCH=minimal bash scripts/run_research.sh general_pickup 1 19 0
```

| PyRUA 冻结版 | 迁移后 |
|---|---|
| `robo.locate(...)` | `o = robot.measure(text)`，有歧义时查看编号图再用 `robot.locate_candidate(binding_id, n)` |
| `hexashell_remeasure(instance_id)` | `robot.remeasure(o.id)`，只用当前画面 |
| `hexashell_reobserve(instance_id)` | `robot.reobserve(o.id)`，**会移动手臂**。仅使用该实例当前测量保存的腕部观察建议，到位后复测，返回含 `move` 和 `measurement` 的字典。无建议或建议过期时拒绝执行 |
| `hexashell_things()`、`hexashell_to_world(row, col, ...)` | `robot.things`、`robot.to_world(cam, (col, row), ...)`。注意像素顺序 |
| `robo.fast_grasp(instance_id)` | `robot.fast_grasp(o)` 或 `robot.fast_grasp(o.id)` |
| `robo.agp(instance_id)` | `robot.agp(o)` 或 `robot.agp(o.id)`。AGP 像素仍为行、列 |
| `robo.move_to`、`robo.set_gripper` | `robot.goto`、`robot.gripper`。用 `'open'`、`'close'` 表示开闭，不沿用 PyRUA 的数值命令 |

Fast 读取原始测量的中心和闭合方向，默认按中心横坐标选择手臂。预抓点在顶部上方 90 mm，接触高度取顶部下方 20 mm 与支撑面上方 15 mm 中较高者。单视角仍可给出建议，须留意高度估计误差。返回值可以编辑，不代表可达或夹持成功。AGP 可以独立打开。移动、复测失败或同一步替换实例测量后，旧工作区失效。

精简版不注入自动抓姿提示，不运行额外的执行模式检查或自适应路由，不开放 `focus`、`task_geometry` 和 `grip_section`。动作由模型选择并交给原生驱动。仅对 `general_pickup` 精简通用 API 说明，保留原生规则、坐标、恢复说明和完整任务卡。其他任务保留全部原生说明。

`minimal_native` 只取消 `general_pickup` 的说明替换。它和 `minimal` 使用相同的工具、运动接口及审核预算。两组用于核查提示词影响。需要自动关联、腕部复测建议、动作检查和多段路径预检时选择 [adaptive](adaptive_zh.md)。

PoS 使用冻结版的事件调度和完成审核，忽略 `HEXASHELL_POS_ADAPTIVE`。默认维护总预算为整局的 20%，每阶段为整局的 10%，单阶段上限为 120 秒且受请求超时限制。5400 秒下，维护可用 1080 秒，首次审核所需的 240 秒可以分配。480 秒预算下，两阶段共需 96 秒，普通开局预留 32 秒给最终审核，因此初始状态通常只做本地记录。显式限制 HTTP 次数时，辅助调用和执行调用共用上限。

复测原始三个布局时，分别使用种子和布局组合 `0/8`、`1/19`、`2/25`。批量入口可显式指定 `--profiles off minimal minimal_native full adaptive`。默认计划只配对 `off` 与 `minimal_native`。

```bash
for pair in 0-8 1-19 2-25; do
  HEXASHELL_QWEN_PROFILE=smoke .venvs/research/bin/python -m bench.adaptive_suite general_pickup \
    --seed "${pair%-*}" --layouts "${pair#*-}" --gpu 0 --profiles minimal \
    --limit 32 --seconds 480 --run
done
```

以下可选检查需要原始研究目录。第一条用冻结版的两个工具与当前实现比较默认选臂、指定左右臂和相机几何。第二条核对 PoS 状态和调度。对照结果只适用于所测输入，不能证明两个执行模型会生成相同动作。

```bash
study=../pos-openvl-perception-transfer-study
ref="$study/outputs/reach/minimal-v1/after"
../pos-openvl-reproduction/.venv/bin/python -B bench/check_gaph_parity.py \
  --minimal --reference "$ref" --panel "$study/outputs/reach/pickup-six-v1"
../pos-openvl-reproduction/.venv/bin/python -B bench/check_pos_parity.py --reference "$ref"
```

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
    if hasattr(w, "grip_section"):
        section = w.grip_section()
        if section["status"] == "estimated":
            print(section["projected_width_m"], section["min_side_margin_m"])
        else:
            print(section["reason"])
    cam = w.cameras[0]
    hits = w.on_plane(cam, w.pixels(cam), o.top)
    print(hits["xyz"][hits["valid"]].shape, w.pairs)
```

`dry_run=True` 只检查指定姿态的可达性。原生运动用 `robot.goto`，夹爪参数为 `grip`。AGP 像素为行、列，原生投影接口为 x、y。世界距离使用米，角度使用度。AGP 另提供 `rays`、`project`、`triangulate`、`fit_axis`、`fit_plane`、`extent` 和 `slice_points`。精简版不包含旧版候选库、强制执行、自动补抬或 CIE。

下列截面功能适用于扩展配置。`full` 下当前测量满足 Fast 计算条件时，提示会直接给出接触处的估计宽度、单侧最小余量和截面中点偏移。截面不可靠时提示原因。它只使用已登记掩码，不增加相机采集或模型请求。

AGP 的 `grip_section(xyz=None, yaw=None)` 沿指定位置的水平闭合方向检查局部截面。默认使用 Fast 的接触点和测量方向。缺少默认值时，可指定世界坐标和角度。它在各相机掩码的共同投影范围内估计宽度。`opening_margin_m` 是夹爪最大开口减去投影宽度，`min_side_margin_m` 是保持输入中心时两边余量中的较小值。`centered_xyz` 给出截面中点。遇到遮挡、断裂或边缘不全时会返回 `unknown` 及原因。估计依赖假设高度和分割质量，不能证明接触或可达。若夹持中，再执行带 `grip="open"` 的 Fast 建议会打开夹爪。

OpenVL 的 `visual_data`、`visual_candidate`、`visual_project`、`locate_candidate`、`visual_find` 和 `visual_context` 在单元中可直接调用，也可通过 `robot` 调用。普通 `robot.look("head")` 保留未标注像素。带标记的图、裁剪图和过时的帧不作为当前原始证据。每次回复最多交付 8 张新图，超出后会提示下一轮再请求。OpenVL 和 GAPH 需要可用的 SAM3，初始化失败会记录错误。

需要换视角时，保留原生 `Thing`，用 `o = robot.measure(o, cams="auto")` 复测并核对 `o.found` 和 `o.views`。多个目标并存且只保留了实例 ID 时，可用 `o = robot.remeasure(saved_id)`。此处的 `saved_id` 必须来自先前测得的 `Thing.id`。它会发起新测量，仍需核对实例、视角和警告。OpenVL 额外兼容 `robot.measure(o.id)`，仅当本局只有一个已测量的实例、整数与其 ID 完全一致且没有新候选待选时才进行原生复测。多实例、未知编号或新一轮候选选择时会提示显式传对象或选择掩码。日志 `openvl_instance_id_resolved` 记录转换。编号图的候选编号、实例 ID 和 `robot.things` 列表下标各有含义。可以用 `next(t for t in robot.things if t.id == saved_id)` 查找已有实例。即使步数未变，也要为新测量重新打开 AGP。混用新旧视角的测量仍由原生接口返回，但不可用作当前抓取几何。

主动提交 `finish(status="success", summary=...)` 时，PoS 需要当前证据和整任务审核。未批准时，智能体获得原因并可继续。其他结束状态保留原生语义。仿真器可以先自动结束，最终成绩始终来自 RoboDojo。默认给维护分配总预算的 20%，按剩余预算和阶段数安排调用，预留执行与结束审核时间。用 `HEXASHELL_POS_BUDGET_FRACTION` 和 `HEXASHELL_POS_STAGE_S` 调整。脚本模式不消费辅助模型请求。

### PoS 在两次审核之间保留哪些信息

启用自适应 PoS 后，执行模型可以直接读取 `POS_CONTEXT.local`。即使没有额外审核预算，本地跟踪也会处理工具回执。未产生记录时可以没有该字段。冻结的 minimal 组合沿用原协议。

- `recent_measurements` 最多列出四个当前测量的实例编号、来源和调用序号。复测同一对象会替换旧引用，运动会使旧测量失效。引用有效并不保证身份正确。
- `last_grip_reports` 按手保存最近一次有明确结果的夹持、空抓、释放或掉落报告。结合 `epoch` 和 `sequence` 判断新旧。持物反馈不能确认物体身份，松爪不能确认放置结果。
- `last_change` 中的 `info` 和 `physical` 是最近一次记录到新信息或动作变化时的单元序号。它们没有完成任务的含义。`last_question` 保留模型上次提出的问题，收到新证据后由模型判断是否已回答。
- `recovery` 只在同一关注项下检测到近期重复时出现。查看 `basis`、`sequences` 和 `advice`，判断是否应该改变视角、调整方案或回到原目标。实际动作仍由智能体决定，执行检查和未解决的身份问题优先。
- `world.objects` 最多保留 12 个实例，`world.relations` 最多保留 24 条关系。每条带来源单元、调用序号和运动版本。当前的夹持关联、支撑估计、包含估计均属暂定，检查 `basis` 和 `consistent`。运动使先前关系变为历史记录。复测会撤下依赖旧测量的几何关系。
- `world.motion` 只显示本轮可比较的位移。同一编号和标签在不同运动版本都有无警告的多视角测量，且中心距离超过两次估计误差之和，才记录位移。只移动手、只预测物体位姿、用旧高度补足遮挡区域都不能证明位移。未记录位移时仍可能发生运动。
- `active_question` 根据当前证据提出一个问题，例如夹爪和物体位移不符、支撑证据冲突、只有容器外框、落点超差。与模型自己写的 `last_question` 分开。物体编号、手臂、参考物及相关证据可用于核对。它不会触发额外请求，也不会替代当前执行检查。
- `progress` 分开记录新信息、动作回执、观测位移、最近一次审核确认的子目标及整项任务批准状态。查看 `last_satisfied_review.this_cell` 区分本轮审核与历史记录。即使中心落在容差内，也不能据此排除旋转、掉落或尚未撤手。

#### 原始任务、证据冲突和脱困跟踪

`original_instruction_parts` 按句子、换行、中英文逗号、部分并列词和顺序词分段。括号中的坐标与数字间的逗号保留在原片段。最多合并成 12 组，单片段沿用原任务。分段只用于逐项核对，不能代替对原文的理解。即使首次分解漏掉子目标，各次审核和执行仍能看到这些片段。

多片段任务的终审若报告满足，审核模型必须在顶层 `instruction_review` 填写每个编号对应的对象。旧版只填理由字符串会被拒绝。每项含 `reason`、`evidence` 和可选的 `kind`。下例假设终审实际收到了相关回执和图像。

```json
{
  "instruction_review": {
    "part-1": {"kind":"event","reason":"夹爪在搬运前报告持物","evidence":"obs-4"},
    "part-2": {"kind":"condition","reason":"当前画面可见方块位于托盘内","evidence":"obs-9-image-0"},
    "part-3": {"kind":"condition","reason":"画面可见夹爪已远离方块","evidence":"obs-9-image-0"}
  }
}
```

- `condition` 是默认值，须引用本次审核已交付、当前运动版本有效且列入 `completion.evidence` 的结果图像。
- `event` 表示过去发生的事件，可引用已交付的历史图像或工具回执。对应来源必须可用。
- `background` 仅用于背景，来源写 `task`。至少一项必须引用当前结果图像。程序能核对来源，事件和条件的语义仍由审核模型判断。


`world.relations` 的 `conflict` 表示两项证据直接冲突，例如同一只手的空手回执与测量所报的持有关系相反。`uncertainty` 表示两项证据可能共存，例如双手共同持物，或物体接触桌面时夹爪还未松开。查看 `source`、`call` 和另一条来源 `from_source`、`from_call`。复测和运动会重新判断这些关系。

自适应 PoS 从首次终审起按图像字节摘要检查初始画面。改标签、换编号或写一段解释都不能把相同图像变成物体发生变化的证据。若操作任务只能提供与开局完全相同的图像，审核员应返回未知。对于明确的纯观察指令，例如“确认盒盖是否关闭”，可用 `unchanged_explanation` 说明现有画面为什么足够。该例外采用有限的中英文观察指令模式。操作后恰好回到原画面的任务可能需要补充其他当前视角。图像字节不同也不能保证任务已完成。

`persistent_check` 在同一关注范围内连续三个决策点仍需核实相同问题时提示执行者检查信息增益。出现新信息、已确认进展或焦点变化会重置计数。不同工具之间切换也能触发提示。`recovery_outcome` 追踪近期本地告警后的回执，区分重复、方案已变但效果未知、获得信息、没有证据、同轮独立审核确认进展。目标或参照物改变时不会把新尝试归给原来的困境。这些提示都不会自行执行动作、增加请求或批准任务。

若任务明确规定世界坐标中的物体中心和容差，执行模型可以在获得实例编号后，把下面的可选参数放进 `step`。这里假设已在清单中登记了持续条件 `place`，物体编号为 1。坐标为 XY 或 XYZ，单位为米。

```json
{"center_check":{"id":"place","instance_id":1,"target_m":[0.18,-0.08],"tolerance_m":0.01}}
```

`local.center_checks` 只在当前有可用的多视角测量时显示。中心距离加估计误差仍在容差内记为 `inside`，减去估计误差仍超出容差记为 `outside`，其余记为 `uncertain`。这些误差是估计值。目标坐标、容差和实例由执行模型提供，模型仍需核对原任务与身份。再次提交相同条件的合法参数可更新绑定。该检查不修改审核结论。

执行模型可以在调用 Python 工具时携带可选的 `step` 元数据。下面是参数示例，元数据写在 `code` 外，不是传给 robot 的 Python 语句。

```json
{
  "code": "robot.look('head')",
  "step": {
    "goal": "task-root",
    "phase": "observe",
    "expected": "区分待搬运物体和支撑面",
    "missing": "目标是否受遮挡？",
    "requirements": [
      {"id": "lift", "kind": "event", "target": "曾把目标竖直提起 10 厘米"},
      {"id": "place", "kind": "condition", "target": "目标稳定留在指定位置"},
      {"id": "clear", "kind": "condition", "target": "夹爪已撤离"}
    ],
    "focus": "lift"
  }
}
```

清单由智能体按原任务补充，最多 12 项。后续省略条目不会删除旧项，沿用同一编号改写要求会得到提示。没有提交清单时，系统保留原任务和已审核的目标，不会自行猜测任务拆分。`focus` 是本地关注项，不会替换已审核目标的编号。

例如模型查看当前原始图像后，可以在后续 `step` 内附加 `"report":{"id":"lift","image":"obs-8-image-0"}`。编号必须来自本回合实际交付、仍然有效的工具图像。状态 `claimed` 仅表示模型提出了带引用的判断。后续运动会将持续条件改为 `recheck`，历史事件保留原来的时间。引用被淘汰后须复核。原任务、模型清单与独立审核的范围彼此分开。模型声明不能批准完成。

本地检测在重复失败、相同回执、周期为 2 或 3 的重复序列，以及重复测量当前目标和参照物以外的对象时给出提示。它和独立审核的 `health` 并行工作，不会生成虚假的审核分数，也不要求额外模型调用。新证据或目标变化会结束不再适用的提示。它只能识别可见的短期模式，无法从图像摘要判断完整任务语义。

### PoS 如何防止上一版目标被漏掉

独立审核更新时，PoS 会比较上一版已接受的信息缺口和任务要求。删除、改写或去掉关联对象时，审核员须通过 `gap_changes` 交代去向、当前证据和理由。首次拆分原任务占位项允许新增具体子目标。普通审核可按同类目标映射拆分、合并和重命名，已解决的任务要求需要当前结果图像或符合条件的独立效果审核。终审应保留所有待确认项，使用 `resolved_gaps` 逐项确认。后续新交互会撤销批准，恢复刚刚清空的项目，同时遵循新观测的有效期。

审核失败时保留上一次有效判断和待审证据。程序可以验证证据引用、时效和目标覆盖关系，无法独立保证审核模型看懂了当前图像。仿真器仍独立判分。

### PoS 按需维护

以下调度适用于扩展配置。精简组合沿用上文的冻结版调度。扩展配置启用 PoS 后，默认使用 `HEXASHELL_POS_ADAPTIVE=1`。开局保留原始任务作为未完成目标。每个工具执行后，本地更新动作结果、测量来源、证据时效、子目标和失败反馈。未调用模型维护时，执行上下文的状态标记为 `local_tracking`。若维护失败，状态会显示失败原因。不把夹持反馈或执行模型自述升级为已完成的任务。

PoS 的主要职责是根据公开证据维护物理实体、属性和关系（`world`），区分尚待确认的信息（`epistemic`）和原任务未完成的目标（`achievement`），并维护当前关注项（`active_gap`）。执行和审核模型共享 `decision`。它标明上次审核到哪一步、当前目标、未完成目标编号和新观测来源。动作、测量和意图按原始时序保留。审核可以调整下一步目标，不会改写刚才那次尝试属于哪个目标。新反馈会撤下已使用的动作建议，保留经审核的目标。发生运动后，执行模型仅保留旧世界状态的实体编号和时间标记，仍可看到任务缺口、最新动作和新测量。完整历史保留给独立审核。若独立审核明确拒绝候选、随后修复也失败，审核疑点仍可见，拒绝的状态和动作建议不会生效。

正常执行期间，额外的模型维护需要同时满足事件条件、原有调度规则、剩余时间和请求预算。以下情况会申请维护。

- 尚未进行过维护，收到第一次带中心坐标且仍有效的测量。同一轮内又执行了运动，旧测量不触发审核。当前 Fast 或 AGP 提示和执行反馈可以供审核参考，建议本身不能作为物理证据。
- 最近一次反馈报告滑脱或空抓，或执行记录显示了重复模式。
- 连续两次工具失败。最后一次为可达性预检时，不因预检失败本身发起模型审核。
- 连续至少 6 个未执行运动的 Python 单元，并且距上次维护已过至少 6 个执行回合。
- 尚未维护时，开局已过 12 个执行回合。首次维护后，普通间隔延长至 20 个执行回合。两种情况均须有待处理证据。

以短测为例，32 次共享 HTTP 尝试、480 秒策略预算、维护比例 20%。普通维护最多使用 `max(0, floor(32 × 0.2) - 2) = 4` 次 HTTP 尝试，含重试。启用共享请求上限 N 时，普通维护还受 `max(4, floor(N / 10))` 约束，取两个上限中的较小值。N 为 100、维护比例为 20% 时，普通维护最多请求 10 次。首次维护之后，若主动维护额度不足 4 次，暂停纯定期和观察停滞触发，优先处理实际执行问题。普通维护不能用掉给下一次执行和最终审核预留的请求，也不能动用最后一组审核的时间。执行请求仍会消耗全局额度。若 `research_max_requests=0`，仅由时间和事件约束普通维护。小预算下普通维护可能完全由本地跟踪代替。

上述短测上限下，普通维护最多完成两组状态生成和审核。原版 PoS 的循环检测需要四次有进度评分的状态更新，仅靠这两组审核无法启动。短局仍根据每次动作反馈提示失败原因和恢复办法。研究长任务的循环检测时，请为更多审核配置足够的请求和时间预算，并核对 `health.window_ready`。

执行层另有一个有界的本地检查，最近六次观察和失败分别记录。连续三次相同观察、两轮长度为 2 或 3 的相同序列、同一操作重复失败或同臂重复空抓时，`execution_feedback` 给出涉及的观察编号和可尝试的改变。图像使用已登记的像素摘要，实际运动会清空观察记录，目标切换会清空两类记录。同一执行目标下，分别记住双臂最近的空抓反馈。相隔不超过 6 个工具单元的同臂空抓可以跨越退回、重新接近和开爪。该臂报告夹持成功或执行目标切换时重置相应记录。同一轮的后续观察不会清掉重复空抓提醒。预检不计为失败循环。检查本身不调用模型，也不判定任务进展和完成，提示不强制执行。维护调度仍受上述预算约束。可在事件日志中搜索 `execution_pattern`。

夹持后松爪会生成分臂的 `release_check`，记录夹持和松爪的操作编号。双臂并行操作按每侧实际返回的 `Grip` 处理。滑落、预检、夹持状态未知或拒绝执行都不能证明已放置。每侧保留最近一次待检查的松爪记录。

- `need_view` 表示仍缺少松爪后、最后一次运动之后的原始视图。退臂、裁剪图和带标记的图不能完成复核。此时应在不碰动物体的前提下观察目标与目的位置。
- `inspect_view` 列出当前执行请求内可见的原始图像证据 ID。普通维护若恰好触发，审核只收到自身附件中可用的编号。收到执行模型下一次工具调用后撤下已展示图像的提醒。撤下提醒不改变任务完成状态。看不清时仍需保留信息缺口，发现错位时应复测目标和目的位置。
- 可以在 `events.jsonl` 中按 `release_check` 追踪提醒。该提醒不额外触发审核，不作为最终成功证据。

主动提交成功时，先检查最后一次运动后有没有可用的原始相机图。缺图时直接要求补拍。证据齐备时仍需独立审核整项任务，最终审核不受普通维护次数限制，但遵守共享总预算。审核格式错误只重试审核，明确驳回仍需修正候选并再次接受审核。若候选只含一个 `world` 对象，且内部恰好是三个物理记录字段和三个任务字段，解析器会把任务字段恢复至原有层级，记录 `pos_world_unpacked`，再执行相同的结构、时效和审核检查。缺项、混杂或冲突不会触发这项兼容处理。审核失败不会提交候选或清除待审证据。仿真器自行结束的局仍按官方判定记录。

设置 `HEXASHELL_POS_ADAPTIVE=0` 可恢复开局状态生成和旧的周期调度。对照时保留相同的研究模块、种子、布局和请求上限，给两次运行使用不同的 `HEXASHELL_RESULT_DIR`。用以下命令检查结果目录。

```bash
.venvs/research/bin/python bench/compare_pos.py results/before results/after --csv results/pos-comparison.csv
```

`pos_schedule.admitted` 表示是否实际发起维护，`event` 是按需触发原因，`trigger` 与 `due` 来自基础调度器。记录里的 `maintenance_calls` 是辅助模型逻辑调用次数，`proactive_attempts` 是普通维护的实际 HTTP 尝试次数，重试也计入。比较时要同时看维护耗时和通过审核的状态数。跳过了不必要维护的短局可能没有审核状态。

### 从候选到动作的检查方法

- 先看 `events.jsonl` 中的 `openvl_measurement_linked`。自动文本测量、编号选择、像素、原生掩码和同一实例复测会记录来源。复测保留 `prior_measurement_id` 和各视角的 `view_image_ids`，不继承旧候选编号。可用 `robot.visual_context("measure_2")` 追查实际返回的测量 ID。只有能唯一匹配时才标注编号。收到来源记录不代表模型收到新的图像。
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

按本机路径设置 `config/env.sh` 的仿真 conda 环境名，确保 conda 在 PATH 中。该文件不提交。模型地址和密钥由外部环境提供。

如需和旧版做数值对照，下面两条命令使用原项目环境读取历史实现和归档。它们不启动仿真。

```bash
../pos-openvl-reproduction/.venv/bin/python -B bench/check_pos_parity.py --reference ../pos-openvl-perception-transfer-study
../pos-openvl-reproduction/.venv/bin/python -B bench/check_gaph_parity.py --reference ../pos-openvl-perception-transfer-study
```

## 三模块适配复测

2026 年 12 月 14 日，使用 `general_pickup` 的种子与布局 0/8、1/19、2/25。两侧均启用三个模块，使用 Qwen3.8-Flash、Driver v2、本地 SAM3、每局 200 步、480 秒和 32 次共享请求。每个版本每组各跑一局，含失败局。

| 指标 | 22fd54c | 269e3a6 |
|---|---:|---:|
| 官方成功数 | 2/3 | 2/3 |
| 每局 PoS 维护时间 | 22.99 秒 | 16.09 秒 |
| 每局维护 Token（含缓存） | 49,896 | 24,415 |
| 每局策略总时间 | 103.60 秒 | 90.07 秒 |
| 每局平均后再取均值的 PoS 上下文字符数 | 2,649 | 4,225 |
| OpenVL 来源记录 / 原生测量记录 | 3/11 | 9/9 |
| 通过审核的状态更新总数 | 2 | 3 |

两个版本都完成滚筒刷和扩展坞，浇水壶均耗尽请求。联测版在每局首次有效测量后审核。滚筒刷整体用时增加 9.7 秒，扩展坞节省 42.2 秒，浇水壶节省 8.1 秒。AGP 有两次局部截面无法估计，一次估计宽度比夹爪开口大 1.5 mm。三局未触发本地循环提示。样本小且复用开发场景，未证明成功率改善或单模块贡献。

联测之后还补了两项兼容处理。扩展坞零动作脚本验证了唯一实例 ID 的原生复测和旧几何失效。回放三局审核回复时，原有状态提交结果保持一致。若独立审核通过，但观察建议的目标编号指向当前知识缺口，`decision.observation_focus` 只保留待确认信息，下一条反馈到达后撤下。该编号不能替代任务目标，也不能让指向错误目标的动作建议生效。以上两处修改未计入表中成绩。

## 长任务执行反馈回放

在具有原始 `openvl_visual/manifest.json` 和源 PNG 的完整记录上，可使用 `python -m bench.replay_openvl_grounding --url http://127.0.0.1:18300 <结果目录>`，端口按实际 SAM3 服务调整。该命令只通过指定的本地分割服务重放文本定位。它对照候选掩码、框及其顺序，并按 0.00005 的绝对误差核对分数。缺少可比较记录或结果不一致时以非零状态退出。候选编号只在其来源画面内有效，重放一致不代表选中了任务要求的实例。

在仓库根目录运行 `python -m bench.replay_grip_feedback <结果目录>`。该脚本读取已结束局的公开工具记录。遇到日志截断时清空跟踪状态，避免跨越未知操作推断重复行为。输出中的 `empty` 是原始空抓反馈，`repeated` 是相邻同臂空抓的证据编号，`releases` 是需要复核放置的单元编号。回放不执行动作，不改动原始成绩。

## 早期移植验证记录（按需维护改动前）

在单独安装的 Python 3.11 环境运行，策略环境中没有 `pyrualean`。使用 RTX 5080、RoboDojo 自带的 XPolicyLab 客户端和本地 SAM3。评测使用原始任务说明，关闭额外技能和评分阶梯。

- **在线仿真**。在 `general_pickup` 种子 1、布局 19 上，Qwen3.8-Flash 用 38 步把 USB-C 扩展坞抬高到任务要求的 10 厘米，官方计分 100。执行 10 轮，PoS 辅助请求 5 次，共 15 次模型请求。两轮状态更新均通过审核，第二轮先修复了一处过时证据引用。首个单元误用了测量参数，下一轮自行纠正。模型自行决定抓姿，没有调用 Fast 或 AGP。原生评测器自动结束任务。
- **独立接口验证**。同一布局的零动作脚本第一次以简短词组查询，没有找到目标。根据在线局中的外观描述再次查询，得到头部和右腕两个视角。Fast 返回垂直抓取建议，预抓位通过可达性预检。AGP 的平面投影得到 783 个有效目标像素。该脚本不验证抓取成功率。
- **对照回放**。GAPH 和旧版在 6 个布局的 22 次有效测量、40 个相机帧、18 组双目配对上一致。PoS 的 4 套响应结构、6 次状态更新、6 次视觉证据交接和 32 种调度输入与原实现一致。
- **测试**。全仓测试运行通过 1084 项，跳过 12 项。随后加入的 5 个边界测试包含在最终运行的 246 项专项回归中，全部通过。两次测试有重叠。

这是移植验证，单局结果无法推断整体成功率。尚未验证真机或其他仿真基准。
