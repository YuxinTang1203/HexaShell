# RoboDojo 自适应操作框架

`adaptive` 把 PoS 任务审核、OpenVL 物体记忆、GAPH 几何查询接入同一个 HexaShell Episode。执行模型仍在持久化 Python 沙箱内控制机器人。调度器会选择证据、自动做只读几何计算、按需申请独立审核，在严重受阻或明确漏掉下探时拦截闭爪，并在持物证据冲突时限制搬运和松爪。它不会自行移动机械臂、补拍、重放失败代码或替模型宣告成功。

原生部署默认 `off`，研究脚本默认 [`minimal_native`](research_zh.md)。本页的自动几何、持物追踪和执行限制只在显式选择 `adaptive` 或其对应消融时启用。它需要 RoboDojo RGB、SAM3、OpenVL 依赖和 `pos_adaptive=true`。环境配置见[研究分支安装说明](research_zh.md#在其他机器安装)。

[GAPH 操作与复核指南](gaph_zh.md)介绍多物体方案、手写抓姿复核、三维轮廓体、可编程工作区、搬运和放置检查。

### 通用接口的边界

`adaptive` 只消费 HexaShell 当前会话的公开观测、测量、动作回执和执行模型声明的操作意图。调度器不按任务名、物体名称、布局号或指令句式选择规则。执行模型负责理解自然语言，决定是否需要声明操作参数。该实现仍依赖 RoboDojo 的 RGB Scene、机械臂驱动与原生物体编号。移植到其他仿真器或真机前需要提供对应的会话适配。

### PyRUA 迁移边界

公共入口仍是 HexaShell 的 `Scene.measure`。它返回 `Thing`，其中包含实例编号、帧、掩码、标定关联、几何估计和误差。OpenVL 负责选择与溯源，GAPH 在这份原生测量上计算，PoS 结合已经交付的观测与原生动作回执跟踪进度。三者共用一个执行者。

| PyRUA 中的实现 | HexaShell 中的对应行为 |
| --- | --- |
| `progress_lite.py`、`pos_v4.py`、`pos_harness.py` | Python 只要求代码，进度字段可选。PoS 根据公开证据拟定状态，独立审核后才提交。检查结果不会重放动作。 |
| `openvl_routed.py`、`composite_harness.py` | 文本存在歧义时展示编号供选择。保存原图、绑定编号、候选号、原生掩码和测量编号的关联。原生 `find` 仍返回掩码列表。 |
| `hosts/hexashell_perception.py`、`minimal_gaph.py` | Fast 给出可编辑的上下两个位置，AGP 打开同一次测量的掩码和标定。二者都只读。即使步数未变，同编号重新测量也使旧工作区失效。 |
| `grasp_proposals.py`、`grasp_execution.py` | 保留已验证的原生抓姿方向，记录每段实际到位和试抬结果。显式调用 `approach` 才前进，接触后单独闭爪。当前实现支持局部轮廓体、双侧指垫采样和已测邻物的条件扫掠检查。它无法证明真实物理接触。 |

关闭 OpenVL 后，`adaptive_no_openvl` 仍可用原生测量、Fast、AGP、`task_geometry` 和 `approach`。关闭 GAPH 后，`adaptive_no_gaph` 保留原生感知与 OpenVL。持物中心预测需要 OpenVL 的实例关联，`carry_preview` 还要用 GAPH 检查动作。见[四组对照](../tests/test_shared_native_perception.py)和[跨单元动作测试](../tests/test_adaptive_native_sequence.py)。

## 运行

在仓库根目录执行。第一条通过本地合成图、脚本回复和真实沙箱做离线测试，建议使用与策略端一致的 Linux 环境。第二条仅打印评测计划。

```bash
bash scripts/check_research.sh
python -m bench.adaptive_suite stack_blocks sort_nesting_dolls_by_size --layouts 10 11
```

以下命令需要已正确链接到这份检出目录的 XPolicyLab、仿真器、GPU、SAM3 与在线模型。单局示例与三组对照示例分别为

```bash
HEXASHELL_RESEARCH=adaptive bash scripts/run_research.sh stack_blocks 0 10 0
python -m bench.adaptive_suite stack_blocks --layouts 10 11 --seed 0 --gpu 0 \
  --profiles off full adaptive --limit 100 --seconds 5400 --run
```

省略 `--profiles` 和 `--ablation` 时只比较 `off` 和 `minimal_native`。如需复现原九组实验，可显式传入 `--profiles off pos openvl gaph pos,openvl pos,gaph openvl,gaph full adaptive`。每个布局反转上一个布局的运行顺序。默认一个 GPU 依次运行。默认只生成计划，`--run` 才执行。输出写入独立的 `results/suite_时间/`，可以通过 `--output` 指定新的目录。每完成一局就检查任务、种子、布局、模式和官方结果，并单独核对请求上限、执行轮数上限与时间预算。任一设置不符即停止，保留原始记录，不把该局写入 `summary.json`。

历史配置的普通批量对照默认 100 轮、5400 秒，四组消融默认再限制为 100 次共享请求。短测配置统一为 32 轮、480 秒、32 次共享请求。单局与批量的 Qwen 参数见[模型与预算](research_zh.md#对齐模型与预算)。对照使用 `HEXASHELL_PAIRED_REQUEST_LIMIT`，正值优先于 `HEXASHELL_RESEARCH_MAX_REQUESTS`，在原生和扩展组都计算模型请求、重试和压缩。辅助审核也从同一限额扣除。设为 0 时沿用各模式原有的预算逻辑。比较时还应固定模型、采样设置、技能、任务描述、起始布局文件和代码版本。

### 对照实验的预算校验

命令行和 Python 的 `bench.adaptive_suite.plan()` 共用预算规则。默认基线固定为 `off` 与 `minimal_native`，需要比较自适应策略时显式传入 `--profiles off minimal_native adaptive`。包含任何 `adaptive_no_*` 组且未指定正的共享请求上限时，默认使用历史配置的 100 次或短测配置的 32 次。若只需 32 轮决策和 100 次请求，可用 `--turns 32 --limit 100`。显式的请求上限必须为正整数，普通配对不设上限时省略该参数。

加载已有计划时，启动前会检查同一任务、种子和布局各组的轮数、时间和请求上限。旧计划缺少 `turns` 字段时沿用正的 `limit` 值。回放仍会把缺少共享请求上限的历史消融组列入 `incomplete`，不会补写历史参数。

离线运行 `.venvs/research/bin/python -m pytest -q tests/test_research_baselines.py tests/test_adaptive_suite.py` 可检查默认分组、请求耗尽、正常结束和四组消融汇总。离线场景使用固定回复，不能据此推断真实模型的任务成功率。

## 模块如何自动交接

原生操作手册保持完整。执行模型可以继续只用 `measure`、`goto` 和 `gripper`。辅助判断不读取仿真器的物体真值或官方分数。

1. **测量返回前**，OpenVL 记录 Thing 实例、测量编号、掩码、相机和原图来源。只有一个当前有效且可追溯的实例时，将它作为临时候选。同一物体可能有多个原生编号。仅在所有当前候选都两两满足下文的重复观测条件时，才允许使用最新观测的几何。其他多个目标同时可用时不按测量顺序选目标。若没有更紧急的执行问题，`multiple_instances` 会在 `choices` 中列出最多六个当前实例、标签、测量编号与视角数。无警告的多视角测量还会显示中心、尺寸和误差等估计。开启 PoS 时，列表会关联相应的观测编号与调用序号。整物体与部件可能重叠，核对掩码后用 `robot.focus(id)` 明确意图。切换搜索或显式清除焦点后会撤下列表。候选编号只在原绑定中有效。
2. **同一 Python 单元内**，`o = robot.measure("red block")` 返回的 `o.guidance` 含视角数、误差、警告和可用的几何建议。GAPH 在不移动机器人的前提下预检。单视角、遮挡或测量不可靠时不返回可执行抓姿。如果有 `wrist_view`，先检查周围障碍。显式调用 `robot.reobserve(o.id)` 才会移动空闲手臂，到位后复测。`robot.remeasure(o.id)` 只用已有画面。
3. **实际动作前后**，按臂检查上次下探回执，记录实际到位误差和闭合方向。空手张爪下探受阻、驱动判为向上顶住且滞后至少 25 mm 时，同臂直接闭爪会抛出 `Blocked`，即使模型已捕获上一次异常。也检查 `goto(grip="close")` 和双臂指令。被拦截的指令不消耗动作步。等待、开爪、干跑和另一臂运动不能清除限制。该臂成功回到初始位置，或无阻到位且相对受阻点移动至少 5 mm 或闭合轴转动至少 10°，才恢复闭爪。轻微接触、故意接触只沿用原生处理。预抓后漏掉下探另行检查，见下文。
4. **每个单元结束时**，PoS 结合测量、当前原图、动作回执和异常，分别更新信息、动作和目标进展。执行模型从 `POS_CONTEXT.adaptive.next` 读当前建议，`geometry` 看可用几何，`geometry_skip` 看跳过原因，`arrival` 看分臂实际反馈。复杂相对操作、重复失败、证据矛盾和停滞可申请独立审核。普通测量、首次空抓和轮次间隔本身不会单独触发审核。保留最终审核。审核仍受时间、次数和最终审核预留限制。
5. **动作后复核**，夹持后观察短距离试抬，滑脱后重新定位，放置后退臂并查看当前原图。只有独立审核引用实际收到的当前原图、确认目标满足且审核后的状态已移除该目标，才记作目标进展。仿真器自动结束时仍以官方判定为准。

`o.guidance` 是返回时的静态副本。运动、重新测量、切换目标或更改手臂后，不可继续依赖旧建议。运行时会撤下过期几何，但无法使模型保存在 Python 变量中的数值自动消失。开始新的搜索时撤下临时候选。对同一测量、同一操作复用已计算结果，显式指定不同约束时重新检查。

### 双臂动作回执

`both()` 停止时，按左、右两侧的实际回执更新状态。左侧掉落而右侧仍持有物体时，保留右侧的持物记录。没有分臂信息的旧轨迹只记录能确认的事实。零步拒绝不推进动作版本，也不算作已执行的闭爪。单臂、双臂和移动中的闭爪共用阶段判断。夹爪回执只能描述当前持物情况，任务完成仍需独立证据。

## 连续操作与复测

`robot.operation()` 返回当前操作的副本，`robot.operation("left")` 和 `robot.operation("right")` 按臂查询。没有当前操作时返回空字典。读取不会移动机器人、拍照或请求模型。显式指定目标后，第一次查询可能进行只读几何预检。`robot.action_status(arm)["operation"]`、测量时的 `o.guidance["operation"]` 和模型上下文里的 `adaptive.operation` 用同一份状态。另一只手有独立记录时可在 `adaptive.arm_operations` 中看到。已有 Python 变量保留旧快照，每次执行、复测或换目标后都应重新读取。

| 字段 | 用法 |
|---|---|
| `operation_id`、`revision` | 会话内的操作编号和状态版本。判断是否仍在处理同一次操作。 |
| `instance_id`、`arm`、`reference`、`operation` | 目标、手臂、参考物和操作意图。`provisional` 表示暂定目标。 |
| `source`、`reference_source` | 对应测量的编号、版本和步数。它们可用于追溯，不能用来恢复旧坐标。 |
| `plan_revision`、`plan_source`、`revision_mode` | 本次操作下的方案版本、来源和更新方式。每次发布新快照都会增加方案版本，即使复用了计算结果。 |
| `phase`、`waypoint` | 当前阶段和仅供预检的下一段。没有通过检查的下一段时，`waypoint` 为空或省略。 |
| `arrival`、`result`、`verification` | 最近的到位记录、夹持或松爪回执、已收到的效果核查。各自带步数。实际关联编号看 `result.instance_id`，它可能与意图不同或未知。当前效果看 `robot.action_status(arm)["effect"]`。 |
| `recovery` | 异常类别、建议的下一类动作和依据当前状态的提示。不会自动重试或宣布任务成功。 |

举例，若 `o` 是刚测量到的目标，可通过以下代码查看当前阶段并预检。代码不会驱动机器人。

```python
robot.focus(o, arm="left")
op = robot.operation("left")
if op.get("recovery"):
    print(op["recovery"])
elif op.get("waypoint"):
    leg = op["waypoint"]
    print(op["operation_id"], op["revision"], leg["stage"])
    print(robot.goto(**leg["preview"], dry_run=True))
```

预抓到位后，读取的新记录可以提供接触段。接触到位不代表已经夹住，闭爪要单独执行。实际报告持物后切换到 `holding`，松爪后进入 `released` 并等待观测。换目标或清空焦点会撤回旧计划，仍在持物的另一只手继续保留自己的编号和结果。自动关联失败时，不能用意图编号补齐持物编号。

### 区分目标、参考物和其他观测

每次测量的 `o.guidance["role"]` 和 `object_observation.role` 标明用途。当前操作的目标为 `target`，显式指定的参考物为 `reference`，尚未确认的临时候选为 `candidate`，与操作无关的测量为 `observation`。前三种可按 `operation_id` 找到对应操作，普通观测没有操作编号。需要比较两个编号时，先检查它们的角色。重新测量参考物只更新参考信息，不改变正在夹持的对象。

新抓取和显式更换相对操作意图会得到独立编号。改变放置意图后仍保留手里物体的实际回执。双臂分别跟踪夹持，空闲手臂的抓姿预检不会接管另一只手的对象。核对动作效果时可用 `object_effect.operation_id` 关联产生该回执的操作。边移动边闭爪时，驱动可能只知道夹住了东西。没有独立回执时不要把最后测到的物体当成当前持物。

### 持物位姿和搬运预检

启用 OpenVL 后，`robot.held_pose()` 按臂返回估计，`robot.held_pose(side)` 与 `robot.action_status(side)["held_pose"]` 查询一侧。没有跟踪记录时返回空字典。系统用多视角测量和实际夹爪位姿估计物体相对夹爪的变换，结合夹爪开度、随动检查和后续观测更新。夹持结束或撤销时清除相应估计。

- `observed` 表示有当前持物观测，`predicted` 表示假设物体随手刚性运动推算的中心。遮挡期间的预测只能暂用。`uncertainty_m` 是启发式误差估计，没有统计置信保证。
- `unknown` 表示缺少可用几何，`suspect` 表示已有冲突或风险过高。这两种情况不提供搬运建议。短轴朝向 `yaw` 按世界坐标系的角度表示，相差 180° 等价。对称性或倾斜可能使朝向不可用，高度也仅在可信时给出。

如果持物复测只覆盖原物体的局部，且仍有原生身份和预测范围支持，系统会保留误差更大的预测中心。此时 `lift_check` 记为 `unknown`，局部轮廓无法核实整体移动。已经出现的夹距突变、滑移或身份矛盾仍要核查。

高风险时查看 `held_pose.recheck`。`remeasure_in_hand` 提示先复测手中对象。`probe_then_remeasure` 提示在净空允许时做小幅试抬并再次复测。恢复需要同一夹持期间的两次独立多视角观测，原生持物编号唯一、尺寸与开度稳定、实际手位变化足以区分误差且目标随动一致。恢复后中心仍按预测处理，先前高度不再复用。没有有效观测就保留限制。

同时启用 GAPH 后，可传入目标物体的世界中心坐标（米）和可选短轴角度。以下示例假设已知 `side`、目标编号和期望物体中心。

```python
p = robot.carry_preview(side, center_xyz, instance_id=o.id)
if p["status"] == "preview":
    print(p["suggestion"], p["held_pose"], p["center_error_m"])
else:
    print(p["status"], p["reason"])
```

系统从物体中心反推手位，用原生 `goto(dry_run=True)` 预检单段直线。返回的 `suggestion` 不含夹爪开合。执行者需另行核对路径净空、实际到位和夹持状态。`needs_observation` 提示缺少依据，`unreachable` 表示当前预检没有通过。只有明确用 `robot.focus(o, arm=side, reference=base, operation="stack")` 指定支撑关系，且参考物当前多视角有效、持物高度可用、合计估计误差不超过 10 mm，才可省略中心，让系统按参考物顶面估计目标中心。

单独松爪前有可用估计时，系统保留预测释放位置。后续步骤对同一编号得到有效多视角复测后，`placement_check` 和日志 `adaptive_release_displacement` 给出中心位移。如果位移超过两倍容差，提示 `inspect_displacement`。容差取两次误差之和与 5 mm 中较大者。位移较小时仍记为 `unverified`。落下、滚动、测量变化都可能造成位移，支撑关系和任务完成需要另外核验。

### 动作前检查和单次确认

`robot.action_status(side)["gate"]` 列出当前臂是否受限、原因、可用证据及单次许可。身份丢失或冲突、驱动失持、随动矛盾、持物估计高风险，或显式依赖先前释放但尚未核验的参考物，都会限制大幅搬运与松爪。缺少光流本身不会触发限制。关闭 PoS 后仍检查原生动作。

`goto`、`both`、`gripper` 和 `home` 在执行前检查，双臂先一起检查。拒绝抛出 `RobotError`，不消耗仿真步。仍可预检、查看和小幅探测。相对首次受限时的手位，非摆动探测的目标横移最多 20 mm、上移 50 mm、下移 15 mm、转角 15°，分成多次不能累计扩大范围。没有目标或持物线索的试探闭爪可立即原地撤销。

先用 `robot.look()` 并在下一轮查看实际收到的当前原图，或对相关编号做有效复测。只有确实看清夹持或支撑状态、判断风险已解除后，才调用下列代码。不要在异常处理里自动确认。

```python
g = robot.action_status(side)["gate"]
print(g["reason"], g["evidence"])
# 人或执行模型核实证据后，按需确认下一次搬运
robot.confirm_action(side, "transport", evidence=g["evidence"])
```

确认仅适用于当前臂、操作版本、证据和一种动作。后续动作或证据变化可使确认失效。释放要单独确认 `"release"` 并用 `robot.gripper` 单独执行。仅在必须原地应急释放时使用 `robot.confirm_action(side, "release", emergency=True)`。日志 `adaptive_execution_gate` 区分拒绝、确认和实际使用许可。许可不改变身份和成功判定，也不替代真机安全措施。

### 自动抓姿如何更新

- `reuse` 表示同一帧、同一实例、相同约束的重复测量。几何、图像掩码、相机、机器人遮挡、关节和夹爪等输入均未变时，复用上次有效结果，更新测量来源。
- `refine` 仅复核上一方案的局部截面。限于可靠的多视角测量、相同的支撑关系和手臂、尺寸相近、中心及顶面变化均不超过 10 mm、闭合轴变化不超过 10°。重新求居中位置、指尖净空和夹持余量，重新预检受影响的运动。预抓已匹配且实测姿态与修正后的预抓仍在 10 mm 和 5° 内，开度与余量也足够时，`resume_contact=true`。这时从实际关节位置开始预检接触与提起路径，不重复求解预抓。
- 其余情况回到完整查询或撤下建议。换目标、动作失败、警告、单视角、误差过大或历史失败都会限制复用。显式 `robot.task_geometry` 仍按调用参数生成候选。快速抓姿仅提供可编辑的预抓和接触提议，不进入增量缓存。

尺寸变化超过原尺寸的 20% 且超过 5 mm 时，GAPH 会比较两次测量的误差范围。两次误差之和必须小于 10 mm，中心、轴向转动引起的边缘移动、支撑面和接触平面的变化都必须在误差范围内。拟合高度与顶面额外考虑一个高度网格间隔。新接触高度还必须落在两次测量扣除各自误差后的内部区间。重新求截面后，检查边缘变化、可见性和实际开度，扣除运动学偏差后的单侧余量必须大于两次误差之和。误差只用于估计分辨能力，不代表成功概率。

`geometry.revision_check.basis` 分别以 `exact`、`local` 和 `uncertainty_overlap` 标记同帧复用、常规局部修正和误差范围相容的局部修正。有缓存但未通过复核时，日志 `gaph_revision_fallback` 记录具体原因。没有缓存时直接完整查询。

### OpenVL 如何核查复测身份

开启 OpenVL 身份核查后，原生 Scene 在写回测量前把候选交给 OpenVL 比较。原生基线和 minimal 不启用该检查。系统只读取测量已有的图像和掩码，排除机械臂遮挡像素，不会为核查额外调用模型或相机。

复测后先看 `o.found`，再看 `robot.object_memory(o.id)["source"].get("identity_check")`。首次观测可能没有比较结果。测量回执中的 `current_eligible` 表示新几何是否可用，不能证明身份连续。

| 状态 | 含义与处理 |
|---|---|
| `consistent` | 已比较的观测相容。保留编号，仍需核对任务目标。 |
| `unverified` | 缺少可比较的像素、共同视角或连续观测等。新几何可能有效。若任务要求原件，先查历史图和操作证据，必要时请求确认。 |
| `uncertain` | 外观或尺寸可疑，或上次冲突尚未解决。暂停复用旧编号的几何。 |
| `conflict` | 可比较视角的外观明显不符。暂停复用旧编号的几何，撤销依赖该身份的持物关联。 |

后两种状态下，按旧编号复测会返回 `found=False`。检查 `identity_check.baseline` 和当前测量的 `view_image_ids`，把上一次可信测量与新视图对照。可以移开遮挡后再复测，也可以调用 `Visual_Grounding_Tool` 查看编号，并用 `robot.locate_candidate(binding_id, n)` 重新选取。新选择可能分配新编号，核对后再用 `robot.focus` 表达操作意图。多次重复错误候选不会使它成为旧编号的参照。

参照最多保留 64 个实例。发生过争议且参照已被淘汰时，需要重新选择。对比使用可见像素的颜色中位数、色度、离散度和多视角尺寸，阈值来自合成场景。换光源、反光、翻面会影响结果。外观相同的物体在遮挡下交换时，仅凭画面无法确认哪个是原件。

同类物在画面中同时出现时，OpenVL 还会检查其他独立区域。只有颜色比较均匀、色彩明显的区域才参与这项检查。两个以上共同视角同时看到近似颜色对调时，系统报告 `competing_appearance_exchange` 并暂停复用旧编号。多个几乎同色的物体无法区分时，`indistinguishable_peers` 表示身份未经核实。它仍可能返回有效位置和旧编号。若任务要求原件，需要其他标识或连续动作证据。区域对照本身不创建新实例。

复测没有找到目标时，先检查 `p.found`，直接读取 `p.center` 会触发 `NotFound`。旧位置没有可靠匹配时，按描述重新搜索整个画面，核对结果后使用新对象。若出现多个候选，用当前画面的编号进行选择。核实对象前不要继续按旧坐标执行动作。读取某只手的状态时使用 `robot.state().right` 或 `robot.state().left`。

### 身份冲突后的重新关联

`robot.focus` 只表达意图。发生冲突时，同时查看操作的 `instance_id`、回执里的 `result.instance_id` 和 `result.intended_instance_id`。后续动作使用的身份还可能发生变化。

- `rebound_carry` 表示闭爪时已有同臂连续接近、可追溯多视角测量、唯一的实际接触位置以及一致的场景和驱动估计。两种估计共享几何信息，关联仍标为 `provisional`。其他物体或部件对同一接触位置有竞争时，不据此重绑。
- `identity_lost` 表示尚无可靠关联。只有一个未核实的线索时可先复测该编号。保持同一夹持记录、原生持物估计持续一致、手中目标的新多视角轮廓与位置通过核查后，`rebound_measurement` 才会更新匿名夹持。系统记录 `adaptive_reassociated`，从本次观测和实际手位重新比较位移，保留最初闭爪步数 `close_step`，不补记之前的移动。
- `target_mismatch` 表示结果指向其他物体。先核对身份、任务要求和夹持稳定性。确认需要改变当前意图时，显式调用 `robot.focus(actual_id, arm=side)`。新焦点保留夹持回执，撤下原目标的抓姿。松爪后，再次测量同一目标用于核查效果。如需再次抓取，重新指定目标。

### 根据结果恢复

| 观测 | 恢复建议 |
|---|---|
| 定位失败或多目标冲突 | 换视角、检查掩码和身份，明确目标后复测。 |
| 路径不可达或下降受阻 | 前者改接近姿态或换空闲手臂后预检，后者先检查实际受阻位置。 |
| 漏下探 | 若预抓证据仍有效，保留接触段供预检，提前闭爪仍由原有检查器拒绝。 |
| 空抓 | 核对目标是否移位，复测并检查接触高度、中心和宽度。 |
| 滑落或持物矛盾 | 暂停转运，重新定位物体并查看受影响的支撑。 |
| 放置后位移或支撑关系矛盾 | 同时复测目标与参考物，核对支撑后再决定纠正。只有松爪回执时保留未验证状态。 |

当 `adaptive.next.check` 存在时，执行者可以直接调用 `robot.check_recovery()`。系统优先检查仍在持物的手臂上未解决的冲突，另一只手的焦点不会覆盖它。也可以传入 `"left"` 或 `"right"` 单独核查。检查只调用原生复测、查看图像或一次 `goto(..., dry_run=True)`。它不会改变焦点、闭爪或自动移动。未开启 OpenVL 时按编号找回原生 Thing，再传给 `robot.measure`。

```python
r = robot.check_recovery()
print(r["check"], r["operation"])
if "preview" in r:
    print(r["preview"])  # 核对路径、到位误差和提示
if "measurements" in r:
    for thing in r["measurements"]:
        print(thing.id, thing.found, thing.warning)
```

若保存了上下文中的 `next["check"]`，可通过 `robot.check_recovery(expected=token)` 要求编号、状态版本、步数和检查内容仍然匹配。过期时在执行检查前报错。没有适用检查时返回 `check=None`。同一步、同一操作和同一原因已经请求过检查时，下一轮提示先审阅结果。日志 `adaptive_check_requested` 只统计请求，检查是否完成需查看后续原生调用。

双臂连续被拒时，动作步数不会增加。系统用拒绝顺序选择最近一次失败，仍可指定另一只手臂查看。原生 `goto` 不可达时仍抛出 `NotExecuted`。若驱动已找到另一个可达终点，`recovery.refusal.alternative_preview` 提供一组预检参数，不包含夹爪指令。持物或夹持情况不明确时，候选只调整被拒目标的高度。终点可达不保证路径可行，预检通过也不会清除真实失败。

操作变化写入 `adaptive_operation`，撤回焦点记录为 `adaptive_operation_cleared`，异常建议写入 `adaptive_recovery`。增量几何结果记录为 `gaph_revision`，同时保留统一的 `adaptive_geometry` 和测量来源。统计自动几何查询时只数 `adaptive_geometry`，避免重复计数。

### 执行者明确选择一个物体后下探

在其他条件相同、没有更多失败记录时，优先考虑 Fast 的实测闭合轴。截面重新居中引起的偏移必须在本次测量误差以内，余量和运动学仍需通过检查。竖直抓取时，`pitch=90, roll=0` 下的 `yaw=0` 沿世界 X 轴闭合，`yaw=90` 沿世界 Y 轴闭合。中心截面无法使用时，`geometry.local_geometry` 可能提供假定高度下的外轮廓法线。它不能验证另一侧接触、夹指余量或实际可达性，也不会生成抓姿。

在 `adaptive` 且开启 GAPH 时，`robot.approach(o, arm=side)` 会实际移动空手。它适用于执行者已经核对身份和空间、需要按当前抓姿接近并下探的场合。省略 `arm` 时使用已通过检查的手臂。多物体测量后由调用者明确选中一个实例，其他观测保留原角色。也可传实例编号读取最新记录。传入旧版 Thing 时，如果已经被同编号的新测量替代，会拒绝移动。

```python
# o 是核对过身份、具有当前多视角测量的 Thing
m = robot.approach(o)
print(m)
print(robot.action_status(m.arm))
```

该调用以空手预抓和接触为限，返回最后一段原生 `Move`。执行前逐段用 `goto(dry_run=True)` 预检，执行后核对实际手臂、操作编号、方案版本、到位回执和夹持余量。预抓偏离、路径拒绝、接触误差过大等都会中止。出错前已走完的动作不会回滚。执行者确认位置和净空后再单独调用 `robot.gripper(m.arm, "close")`。只看计划可用 `robot.operation()` 或 `robot.task_geometry(o)`。常规 `goto` 保留用户指定的路径和坐标。

已有连续预抓回执时，只执行当前接触段。对刚做完观察的手臂，即使没有先前预抓记录，也会重新判断实际悬停位置、姿态、夹爪开度、目标误差和净空。只有从当前关节重新预检下探和试抬、抬升路径都通过时，才可直接下探。查看 `revision_check.basis == "measured_hover"` 区分实测悬停。该判断不产生虚构的预抓回执。

原生 `Thing` 和 `Move` 的打印结果带有当前建议或实际到位提示。下一轮上下文可附带一条 `NEXT ACTION`。提示和预检不会触发动作。`adaptive_approach` 事件只表示执行者选用方案，是否实际到位按 `goto` 与 `adaptive_plan_check` 复核。

### 预抓与接触

动作开始前，系统按臂检查普通闭爪、带闭爪的移动和双臂指令。只有具备以下证据，才因漏掉下探而拒绝闭爪。

1. 当前测量能追溯到这次接近动作。初始估计没有警告，有至少两个视角、有效误差及明确的目标。
2. 张开的空爪实际到达 GAPH 首选方案或 Fast 方案的预抓位置。手臂、目标点、实际到位点和闭合轴均要匹配。接触点还需明显低于当前位置。
3. 结合夹爪长度与倾角估算的指尖余隙超过 5 mm，且超过两倍测量误差。没有实际下探到新的位置。

`arrival[arm].approach` 提供估算余隙、来源和 `missing_descent`。干跑或再次测量不能替代实际下探。复测可以撤销旧判断，不能单独建立新的拦截。没有对应方案、只有一个视角或初始测量有警告时，若能估算高度，只显示提示。检查不证明接触成功，手写位姿也不一定能被识别。拦截后先查看腕部画面并核对原图，重新预检接触段，到位后再闭爪。若改做另一项操作，用 `robot.focus()` 清除意图。严重受阻的检查独立保留。

### 每一步都可以核对实际结果

`robot.action_status("left")` 或 `robot.action_status("right")` 可以在执行动作的同一个单元内读取这只手的回执。它不会移动、拍照或请求模型。返回的 `step` 是读取时的步数，`arrival.step` 是到位记录的步数。没有记录时 `arrival` 为空。执行模型需在动作后立即读取，并在下一步前核对。

- 有关联的 GAPH 方案时，`arrival.plan_check` 给出 `stage`、`source`、命令误差、实际到位误差和建议。预抓和接触分段判断。命令位置误差至多 5 mm、角度误差至多 5°，实际位置误差至多 10 mm、角度误差至多 5°，且驱动判定到位、没有受阻或滑落，才记为 `matched`。夹爪两指交换的等价姿态也可匹配。`deviated` 表示命令经过修改，`missed` 表示指令符合方案但实际到位未通过。接触段另报闭合轴偏移和高度差。超出估算余量时显示 `outside_projected_margin`。
- 一次预抓只关联紧随其后的同臂接触移动。在两段之间复测、换目标或先执行其他动作时，旧方案不再用于接触判定。预检不能当成实际移动。通用严重受阻拦截和漏下探检查各自保留。
- `holding` 是驱动的当前判断。启用 OpenVL 时 `effect` 返回最近一次夹持或释放的核查记录。后续决策上下文中的 `effects` 按臂列出同一内容。缺少观测、身份不明、测量过期时保留 `unknown`。`consistent` 仅表示观测与运动假设相符，`inconsistent` 提醒重新检查。冲突时优先提示核查，不会把模型的操作标为完成。

### 自动关联与显式目标

临时候选以 `candidate.provisional=true` 标识。正常接近和下探后，系统会检查来源、连续动作、多视角测量和实际接触位置。持物还要求原生 carry 唯一且与驱动估计相容。自动关联标为 `provisional`，随同臂后续滑脱或松爪传递。无匹配时保留原因，`unverified_carry_ids` 只给出待核实的原生持物线索，匿名失败不会拿来惩罚某个候选。分段调节开度时，允许至多两次空爪开度调整及一次额外微调移动。中途另一只手臂也动作时，要有原生场景和驱动两者一致的唯一持物编号，不能由空抓推断对象。等待、失败的移动和新搜索都会中断接近记录。

`identity_evidence` 记录当前同帧测量的几何关系。系统剔除机械臂遮挡，要求至少两个公共视角，且每个轮廓在各视角至少有 20 个有效像素。丢失掩码来源、带测量警告或高度区间不相交时，不建立这些关系。

- `same_observation_ids` 表示各视角的掩码交并比都至少为 0.85，水平中心距离和顶面高度差各不超过 1 cm，长宽分别达到另一观测对应尺寸的 80% 以上。保留各自编号，不能把旧位置转给新编号。
- `possible_part_of` 和 `possible_parts` 表示小轮廓的可见面积至少 90% 落在大轮廓中，小轮廓面积不超过大轮廓的 80%，并通过中心距离检查。遮挡和套叠也可能形成包含关系。夹到局部不能证明拿起整体。
- 有不同目标竞争时，未显式指定目标的空抓保持匿名。持物需要原生场景和驱动同时指向唯一编号，再核对实际闭爪位置。对拟合框外的不规则延伸部分，额外要求位置仍在 3 cm 扩展范围内，且实际接触点投影通过所有测量相机的掩码核对。

运动后旧位置、历史支撑状态及带腕部位姿的历史警告不再提供为当前建议，保留来源和外观供复核。多物体或双臂动作建议用 `robot.focus(o, arm="left")` 明确意图，原生持物信息与意图冲突时，按下述条件重新关联。缺少证据就保留未知。双臂同时动作只绑定指定侧。相对几何用 `robot.focus(o, reference=base, operation="stack")`，系统在两个测量都有效时自动计算。`robot.focus()` 清除意图和当前建议。

`adaptive_geometry` 保存测量来源和几何版本。`adaptive_route` 记录实际交给模型的建议。`adaptive.events.automatic_queries` 包括同一单元内的只读计算。`gaph.task_queries` 只统计显式调用。两者都不能代表模型实际采用了建议。

同臂持续挤压且驱动保留原来的夹持记录时，再次闭爪会标为 `continued`。这时沿用最初的编号、试抬起点和观测来源。手臂移动后和测量时都会核对两臂。驱动报告丢失、发生新夹持、同侧出现另一个承载对象或对侧也声称持有同一物体时，撤销之前的关联、待确认记录和后续补抬建议。仅仅看不见目标不能证明已经滑脱。

### 停滞与抓取反馈

首次审核到期且存在多个目标时，PoS 可以比较至少两个有各自证据、无警告的多视角测量。已知重复或可能是部件的关联不参与这次自动比较。只以当前运动阶段、尚未审核的有效调用为依据。单视角、最后一个目标的测量警告或测量先后次序都不能替代选择。执行者仍需明确目标。

同一只手的持物回执与目标一致、遮挡后暂时测不到时，先查看当前原图、夹距和物体随动。每次连续夹持至多为这类失联申请一次审核，建议仅限观察。若已有身份冲突、滑落或执行限制，先处理实际问题。早期比较和失联检查都沿用既有请求上限、执行故障与最终审核预留。先用完普通审核额度后，后续普通检查会回退到本地反馈。

重复预检、探索停滞或连续路径拒绝时，PoS 可以复核本次运动后已经交付但未审核的有效观测。原图按内容摘要去重。执行前拒绝单独记录为 `execution_check`，同一臂重复受限时仍需要新的有效原图才能支持审核。审核受原有预算和次数限制。只有当前轮独立审核已提交、目标仍有效且没有更紧急的动作检查时，`next.review` 才把建议带给下一个执行回合。建议文本不作为代码执行。

每次运动后，首次交付某个相机的当前原始画面算作新增视角。标注图、裁剪图和同一单元中运动前的画面不计入。重复观察按相机和图像摘要比较，不按 `look` 调用次数判断。

同一测量上，使用或打开 AGP 累计达三个单元且没有新视角或动作时，`agp_stall` 提示核对原图像素坐标、改变观察或选择动作。在同一目标和实例下，没有新登记的信息或实际动作时，连续三个单元各有可达预检会触发 `preview_loop`。连续六个单元只做查询会触发 `exploration_stall`。调度器提示说明阻碍、比较已有方案或换一种方法，不会强制执行。单个单元预检多个姿态只计一次。已有几何结果仅支持短抬、要求补观测或无候选时，新的动作失败和反复试探提示优先，几何限制仍保留。缺失信息进展记录的旧日志不会被当成已知无进展。

关联到目标后发生空抓，重新测量并查询抓姿时，`last_contact_check` 会把同臂最近一次失败位置和闭合方向与当前几何比较。它提示检查高度、位置或可见性、闭合方向或宽度、中心偏移，也可能返回 `inconclusive`。目标可能已移动，不能据此认定之前失败的原因。

持物时用 `goto(..., grip="open")` 会在运动开始时开爪。驱动确认开口估计大于原夹持宽度且没有受阻、滑落或中止时，返回 `Move.release_report=True`，触发与单独松爪相同的复核流程。双臂动作按侧处理。预检和单纯的开爪指令都不是松爪证据，松爪也不等于放置成功。

### Python 单元示例

下面展示需要在同一单元读取完整候选列表和预检时的可选用法。`robot` 已注入。若出现竞争候选，先看编号图，使用当前绑定的 `robot.locate_candidate(binding_id, n)` 选择实例。此前完成的动作不会回滚。

```python
o = robot.measure("red block")
if o.found:
    print(o.guidance)
    robot.focus(o, arm="left")
    print(robot.object_memory(o))
    query = robot.task_geometry(o, arm="left", lift_m=0.10)
    if query["status"] == "estimated" and query["candidates"]:
        p = query["candidates"][0]
        print(p["preview"], p["min_side_margin_m"])
        print(robot.goto(**p["pregrasp"], dry_run=True))
    else:
        print(query.get("reason"))
```

上述代码只做只读查询和预检。抓姿候选会打开夹爪，持物时不要执行。试抬后或放置后的复测示例假设已经保存了正确的目标和底座实例编号。

```python
o = robot.remeasure(target_id)
base = robot.remeasure(base_id)
if o.found and base.found:
    robot.focus(o, reference=base, operation="stack")
    print(robot.object_memory(o).get("comparison"))
    print(robot.task_geometry(o, "stack", reference=base))
robot.look("head")
```

| 入口 | 返回与适用条件 |
|---|---|
| `robot.focus()` | 取消操作焦点。不会更改物体状态或证明身份。 |
| `robot.object_memory()` | 读取最多 32 个已登记实例的摘要。指定实例时读取最近 6 次测量、动作关联、外观、历史尺寸和可用的前后对比。 |
| `robot.task_geometry(o, "grasp")` | 比较闭合方向和局部截面。默认最多 3 个候选，可传 `limit=1..6`。排序考虑失败历史、中心偏移和余量。从当前关节依次预检预抓、下探、试抬与目标高度。指定 `arm` 后固定手臂。 |
| `robot.task_geometry(o, "stack", reference=b)` | 估计水平偏差、覆盖比例、支撑面间距和建议物体中心。同类 `place` 使用相同箱体近似。物体中心不能直接当夹爪目标。 |
| `robot.task_geometry(o, "align", reference=b)` | 提供平面偏差，方向可辨时返回相对轴向修正。 |
| `robot.task_geometry(o, "compare_size", reference=b, metric="height")` | 比较高度、长度、宽度或包围盒体积。两个误差区间重叠时返回未知。 |

### 如何解释证据

运动后世界坐标、朝向和支撑关系需要重测。历史外观和尺寸可辅助核对，不能用来替代当前坐标。比较结果保留位移、尺寸变化、同相机的颜色差异。只有已绑定实例且存在前后有效测量时才有对应的试抬位移检查。检查在抬升足够、视角充足且测量无警告时才给出一致性判断。发生旋转、遮挡或身份切换时需要人工或模型结合原图复核。

抓姿几何基于多视角轮廓、假定高度、竖直夹爪、分段直线逆运动学和桌面净空。预抓默认在顶部上方 90 mm，接近或下探不可达时依次检查 60、40 mm。未指定手臂时，必要时改查另一条空臂。候选扣除闭合方向的预测偏差后，每侧余量必须超过测量误差。

`lift_m` 是从接触点算起的总抬升量，单位为米。由执行模型按当前操作显式给出。例如 `robot.focus(o, arm="left", lift_m=0.06)` 表示对该目标预检从接触处抬升 6 cm 的路径。重新设置或清除焦点会撤销上一次的高度约束。`robot.task_geometry(o, lift_m=0.06)` 只做一次查询，不设置后续操作的目标。未指定时用 0.10 m 探测净空，标为 `clearance_probe`，不能当成任务要求。试抬取目标量与 30 mm 中的较小值。闭爪须单独执行。只有确认持物才考虑 `trial_lift` 和 `lift`，两者都是绝对目标且都不发开爪指令。`trial_only` 表示只有短抬通过，`lift` 为空，需要调整后续路径。

在接近竖直的抓取姿态下，若最终竖直抬升不可达，系统还会尝试保持水平坐标、偏航角和滚转角，分别以 80°、70° 俯角检查直线路径。通过时，单独返回 `tilt_preview`。这会改变物体朝向，可能导致滑脱或倾洒，不能直接执行。预抓前的结果来自预测的试抬关节位置。确认稳定夹持、允许倾斜并完成试抬后，应在实测位置重新检查路径和周围障碍。

薄物体的估计顶面低于可用接触高度时，`no_vertical_contact_below_top` 会在可计算时同时返回 `estimated_top_m` 和 `contact_floor_m`。此时没有经过检查的竖直抓姿。换角度核对高度、夹爪方向与指尖净空，不能为了得到候选而降低桌面净空约束。

若在当前焦点声明了抬升量，试抬后仍有一个关联的持物实例，`held_lift` 会从实际关节和夹爪位置重新预检。先保持腕部姿态垂直上抬，必要时分别向臂座内收 20、40 mm。只有 `status="preview"` 才包含 `suggestion`，仍需核对障碍和滑脱。固定腕姿的路径都失败时可能另有 `tilt_preview`。若检测到随动矛盾，会优先请求复核。持物待核实时，夹爪从闭合处上升至少 10 mm 后，系统会提示检查实际位移，避免重复要求试抬。夹爪位移达到要求时仍需确认物体位移。没有持物证据或关联对象的情况下不生成补抬坐标。

有可靠关联且能获取固定头部画面时，`visual_follow` 比较目标纹理的实际运动与其静止或随爪移动的预测。夹爪位移小于 12 mm、预计像素差不足 5 像素、可用纹理点不足 5 个或遮挡时可能为 `unknown`。若纹理角点不足，固定相机下的小角度运动还会尝试匹配轮廓。只比较原掩码中可见且有足够对比度的边缘。静止和随动两个假设都要有可比的未遮挡区域。至少 24 个分散的强边缘样本中，一方支持率达到 75%、另一方不超过 25% 时，才报告对应方向。深度以夹爪深度近似。复测的 `lift_check` 另用前后测量位移核查。两条证据都不能证明稳定持物。

几何预检只描述可达性，不能保证场景障碍物避碰、真实接触或夹持稳定。堆叠估计基于可见包围盒及轮廓，无法证明套叠、变形物体折叠或插接成功。所有估计都可能受标定误差影响。

**松爪后的复核**需要再次测量相同编号。首个松爪后可靠的、有支撑的多视角测量作为基准。夹爪离开松爪位置至少 2 cm 后，使用另一步的清晰测量比较位置和支撑关系。容差取 5 mm 与两次测量误差之和中的较大值。位移超过两倍容差记为矛盾，位移在容差以内、支撑关系未变且容差不超过 10 mm 时记为一致。其它情形保留未知。两次近似静止的观测无法证明长期稳定或目标位置正确。

**审核预算**按每次实际运动后的新证据分配。PoS 使用相机图像摘要、当前测量和实际异常区分已见证据。普通诊断每轮最多两次辅助请求，优先给物理异常和最终审核留出预算。只有历史证据支持的当前物理断言降为不确定后仍需独立审核。`pos_schedule.evidence_gate` 记录 `already_reviewed` 和 `no_new_evidence`，分别代表本阶段已审核、缺少新证据。审核费用仍计入共享上限。

## 独立消融

四组使用同一个 HexaShell 会话、执行模型、原生操作说明、视觉输入、运动驱动、动作检查与预算。保留模块继续通过同一个接口提供数据。关闭模块也会撤下对应工具、提示和依赖该模块的计算。差值反映撤下整个模块后的净变化，包含与其他组件的相互影响。

| 运行配置 | 保留与移除 |
|---|---|
| `adaptive` | 三个模块全部开启。 |
| `adaptive_no_pos` | 无 PoS 进展记录、额外步骤字段、独立审核、完成审核或失败历史排序。视觉、几何和到位回执通过 `ADAPTIVE_CONTEXT.adaptive` 交付。 |
| `adaptive_no_openvl` | 无 OpenVL 工具、视觉档案、重复观测与部件推断、随动检查。GAPH 可读取原生 Scene 当前有效测量。持物只保留原生线索，撤下持物位姿、释放位移和搬运预检。 |
| `adaptive_no_agp` | 只关闭模型的可编程几何工作区，保留内置几何和运动复核。通过 `--gaph-study` 单独比较。 |
| `adaptive_no_gaph` | 无 Fast、AGP、自动几何、接触段方案、补抬或搬运预检。仍提供持物位姿。保留基于原生测量的高度提示、严重受阻检查和腕部复测。缺少计划时不因高度独自拒绝闭爪。 |

下列命令默认只打印计划。追加 `--run` 启动仿真与模型调用。布局数字只是示例，正式评测前要检查使用历史和布局文件哈希。

```bash
.venvs/research/bin/python -m bench.adaptive_suite general_pickup stack_blocks \
  --ablation --seed 0 --layouts 12 13 --gpu 0 --limit 32 --seconds 480
```

在 `suite.json` 中记录批次编号、运行时代码与提示文件的哈希，以及本次新生成的结果和事件文件摘要。回放检查运行配置、模块初始化、共享请求计数及禁用模块的事件。只把同批次、同样本、同设置且每种配置恰好一局的四组写入 `summary.json` 的 `ablation.complete`。缺组、重复、未配对和不合格记录分别检查 `ablation.incomplete`、`excluded` 和原始计划。`adaptive_minus` 是完整组减去对应缺失组。成功率差为正代表完整组通过更多，请求数差为正代表完整组消耗更多。少量样本的差异只能用于诊断。

## 其他对照实验

`minimal_native` 保留全部 HexaShell 操作说明，除此之外沿用冻结的 `minimal`。比较两者能单独检查精简提示词的影响。比较 `minimal_native` 与 `adaptive` 时，调度、自动几何、执行检查和模型收到的建议同时变化。仅凭这两组无法区分各模块贡献。例子中的第一条只打印四组对照。第二条打印 4 个任务、5 个布局、5 组配置的 100 局筛选计划。加 `--run` 后会启动仿真并调用在线模型。

```bash
.venvs/research/bin/python -m bench.adaptive_suite general_pickup --seed 2 --layouts 25 \
  --profiles off minimal minimal_native adaptive --limit 32 --seconds 480
.venvs/research/bin/python -m bench.adaptive_suite general_pickup hang_mugs sort_nesting_dolls_by_size stack_blocks \
  --seed 0 --layouts 12 13 14 15 16 --profiles off pos openvl gaph adaptive --limit 100 --seconds 5400
```

每次重跑使用独立的输出目录。将选定批次交给回放工具进行配对。重复使用开发场景只能检验运行表现，正式评价还须固定代码版本、布局文件与模型参数，预先确定各组任务和重复次数。

## 如何检查三个模块有没有实际参与

在仓库根目录运行以下命令，将路径替换为本次评测目录。

```bash
.venvs/research/bin/python -m bench.replay_handoff results > /tmp/hexashell-handoff.json
```

[交接回放](../bench/replay_handoff.py)先核对正式回执，再只分析 `adaptive` 轨迹。请同时检查 `excluded`。回放按查询去重，分别统计以下证据。

- `sourced / queries` 表示几何查询中，测量编号、物体编号和版本都能追溯到 OpenVL 当前观测的比例。
- `delivered_plans / plans` 表示包含抓姿的自动查询中，有多少进入了随后收到回复的执行模型上下文。同一单元内直接读取 `o.guidance` 可能没有这段记录。
- `paired_moves` 核对后续两条实际执行的移动指令。两条都必须与预抓、接触的手臂相同，目标位置相差不超过 5 mm，姿态相差不超过 5°。中间重新定位目标、更换测量或执行其他动作会终止匹配。它只表示指令相近。编辑坐标后使用的建议可能漏计，数值相近也不能证明因果或实际到位。
- `reviews`、`committed` 与 `committed_in_context` 分别表示获准的审核轮数、已提交的状态更新数以及后续执行上下文中出现的更新数。每轮可能使用多个请求。审查中的目标进展和官方成功要分别核实。

## 持物连续性与结果核查回放

```bash
.venvs/research/bin/python -m bench.replay_outcomes results/批次目录
```

工具逐局统计 `object_effect`，同臂从首次报告持物到释放或滑落形成一段记录。仅当起点、所有重复闭爪和终点都有相同的非空编号时才计入 `same_id_through_end`。`closed_intervals` 为有始有终的记录数，另列证据被撤销或中途空抓的 `interrupted`、缺少开头的 `unpaired_ends` 和结束时仍在持物的 `open_at_end`。只看有始有终的记录会漏掉中断，统计时应一并报告。编号一致不能证明真实身份正确。

`matched_arrival_pairs` 统计运行时核对通过的连续预抓与接触到位，含 Fast 和同一单元的动作。它和 `replay_handoff` 依据命令重建的 `paired_moves` 口径不同。`adaptive_outcome` 按手臂、动作步、观测步去重，同一步后来的证据覆盖先前判断。旧版本没有发送相应事件时，应标为没有记录。

`role_*` 按测量用途计数。`routed_pose_*` 按每轮建议中的每只手计数，同一次夹持可以出现多次。`carry_*` 按显式搬运预检结果计数，`displacement_*` 按复测检查结果计数。`gate_refused`、`gate_confirmed` 和 `gate_used` 依次记录被拒、确认和许可用到的次数。确认可能过期，获准的指令仍可能因原生运动约束失败。缺少某种事件时应结合模块开关和版本判断。

## 回放与可选历史策略

```bash
python -m bench.replay_adaptive results > /tmp/hexashell-replay.json
python -m bench.replay_guard results > /tmp/hexashell-guard.json
python -m bench.fit_recovery results --output /tmp/hexashell-recovery.json
HEXASHELL_RECOVERY_POLICY=/tmp/hexashell-recovery.json HEXASHELL_RESEARCH=adaptive \
  bash scripts/run_research.sh stack_blocks 0 10 0
```

第一条读取完整的 `events.jsonl` 与 `result.json`。原生模式缺少 PoS 的公开调用窗口，只报告可观察的量。旧轨迹不推断未记录的目标、视觉进展或官方分数，窗口缺失时清空追踪器。严格配对按已记录的配置、任务和有效预算，排除重跑歧义。无布局哈希时只比对记录的布局编号等信息。汇总 Token 包含缓存，不能直接当作费用。

`observed` 各指标均返回分子、分母和比率。无样本的比率为 null。首次闭爪持物只计有明确回执的独立闭爪指令。部分收拢可能实际拿起物体，但不能由此推断上述回执。滑脱与连续空抓后再次持物按同臂计算，不证明物体身份。不可达预检与拒绝实际运动分别统计。`matched` 给出两组共同成功和各自独有的成功次数。

两种回放都按 `dropped_arms` 记录实际滑脱的手臂，包括另一臂移动时静止手的滑脱，以及回到初始位置时的滑脱。一次持物最多计一次滑脱。旧版 `goto` 仍按原有的 `dropped` 标记统计，旧版 `home` 只有总标记时不推测手臂。

第二条近似回放历史受阻后闭爪，单列已启用实时检查的局。旧记录不能还原所有驱动内部状态，无法推断拦截后的得分或误拦率。

第三条按轨迹划分训练集和留出集，也可用 `--holdout` 给出独立目录。恢复标签只看连续空抓后下次同臂闭爪是否报告持物。历史关联不证明策略的因果收益。至少两类干预各有 12 个训练样本、覆盖 3 局且 Wilson 区间能区分，留出各有 4 个样本、覆盖 2 局且方向一致，才会启用建议。文件缺失、格式错误、样本不足或留出不通过时自动回退。策略仅提供固定词表内的建议，不替代当前证据、预算和独立审核。

### 记录和源码

- `object_observation`、`object_effect` 和 `adaptive_focus` 分别记录测量来源、执行反馈和意图。见 [objects.py](../hexashell/research/openvl/objects.py)。
- `adaptive_attempt` 保存当时的本地三类进展、停滞模式和重试变化。迟到的审核单独写 `adaptive_effect_review`。见 [attempts.py](../hexashell/research/pos/attempts.py)。
- `adaptive_geometry` 记录自动查询。见 [query.py](../hexashell/research/gaph/query.py)。
- `adaptive_route` 与 `pos_schedule` 分别记录建议和审核是否获准。见 [adaptive.py](../hexashell/research/adaptive.py) 和 [routing.py](../hexashell/research/routing.py)。
- `result.json` 的 `research.adaptive` 汇总进展、路由次数和策略状态。身份正确率与真实稳定放置率仍需要独立标注或评测真值。运行时不读取这些真值。
