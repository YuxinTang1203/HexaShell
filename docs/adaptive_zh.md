# RoboDojo 自适应操作框架

`adaptive` 把 PoS 任务审核、OpenVL 物体记忆、GAPH 几何查询接入同一个 HexaShell Episode。执行模型仍在持久化 Python 沙箱内控制机器人。调度器可以选择要呈现的证据、自动做只读几何计算、申请独立审核。它不会自行移动机械臂、补拍、重放失败代码或替模型宣告成功。

原生部署默认 `off`，研究脚本默认 `full`。这两个入口的默认模式保留。使用新闭环时明确指定 `adaptive`。它需要 RoboDojo RGB、SAM3、OpenVL 依赖和 `pos_adaptive=true`。环境配置见[研究分支安装说明](research_zh.md#在其他机器安装)。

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

省略 `--profiles` 会选择九种配置，包括 off、三个单模块、三个双模块、full、adaptive。每个布局反转上一个布局的运行顺序。默认一个 GPU 依次运行。默认只生成计划，`--run` 才执行。输出写入独立的 `results/suite_时间/`，可以通过 `--output` 指定新的目录。每完成一局就检查任务、种子、布局、模式、请求上限和官方结果，更新 `summary.json`。遇到启动失败或无效记录会保留已运行的结果并停止。

单局脚本沿用 32 轮、480 秒的研究默认值。批量对照默认 100 轮、100 次共享请求、5400 秒。对照使用 `HEXASHELL_PAIRED_REQUEST_LIMIT`，正值优先于 `HEXASHELL_RESEARCH_MAX_REQUESTS`，在原生和扩展组都计算模型请求、重试和压缩。辅助审核也从同一限额扣除。设为 0 时沿用各模式原有的预算逻辑。比较时还应固定模型、采样设置、技能、任务描述、起始布局文件和代码版本。

## 从观测到下一步动作

1. 调用 `robot.measure` 或 `robot.locate_candidate`。OpenVL 保留原图和分割数据。物体索引引用原生 Thing.id、测量编号、候选绑定、相机和来源帧。候选编号只在当前绑定内有效。
2. 调用 `robot.focus(o, arm="left")` 记录接下来要操作的实例。查询多个物体不会自动切换目标。双臂同时动作时应明确手臂，未指定侧的抓取不能归到某个目标。未设置焦点仍能检测近期同臂重复失败，但无法可靠地将其用于特定物体的候选排序。
3. 每个工具单元结束后，AttemptTracker 从真实动作返回和异常更新三类进展。信息进展记录新鲜测量、视角增加等迹象。物理进展记录运动到位、夹持或松爪报告。目标进展需要独立审核明确确认当前目标，并引用审核端实际收到的当前原始图像，且审核后的状态不能仍把该目标列为未完成。缺失审核表示未知。
4. 下一次请求前，调度器在 `POS_CONTEXT.adaptive.next` 提供观察、计算、执行、验证或修复建议。它会优先提示候选歧义、掉落、待核对的试抬或放置，结合信息缺口、运动失败、重复尝试和预算决定是否申请模型审核。例行第一次测量、单次空抓通常由本地逻辑处理。审核仍受原有时间和请求预留约束。
5. 同一对象空抓后，先更新视角和实例测量。测量可用时自动比较抓姿，提供一条候选摘要或明确的不可估计原因。两物体关系查询要求两者都在当前观测中有效。实际发动作前仍需核对身份、间隙和路径。新测量或运动会使旧几何失效。
6. 试抬后重新测量原目标，必要时比较夹爪与目标的位移。松爪后退臂，获取新的无标注图。图像、几何估计或 `holding` 都不能单独证明目标完成。成功声明继续走整任务审核，最终成绩来自 RoboDojo。

### Python 单元示例

以下代码由模型在沙箱内使用。`robot` 已注入。若出现竞争候选，先看编号图，使用当前绑定的 `robot.locate_candidate(binding_id, n)` 选择实例。此前完成的动作不会回滚。

```python
o = robot.measure("red block")
if o.found:
    robot.focus(o, arm="left")
    print(robot.object_memory(o))
    query = robot.task_geometry(o, arm="left")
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
| `robot.task_geometry(o, "grasp")` | 比较闭合方向和局部截面。默认最多 3 个候选，可传 `limit=1..6`。排序考虑失败历史、中心偏移和余量。先检查预抓位姿，再从预测关节状态检查下探。 |
| `robot.task_geometry(o, "stack", reference=b)` | 估计水平偏差、覆盖比例、支撑面间距和建议物体中心。同类 `place` 使用相同箱体近似。物体中心不能直接当夹爪目标。 |
| `robot.task_geometry(o, "align", reference=b)` | 提供平面偏差，方向可辨时返回相对轴向修正。 |
| `robot.task_geometry(o, "compare_size", reference=b, metric="height")` | 比较高度、长度、宽度或包围盒体积。两个误差区间重叠时返回未知。 |

### 如何解释证据

运动后世界坐标、朝向和支撑关系需要重测。历史外观和尺寸可辅助核对，不能用来替代当前坐标。比较结果保留位移、尺寸变化、同相机的颜色差异。只有已绑定实例且存在前后有效测量时才有对应的试抬位移检查。检查在抬升足够、视角充足且测量无警告时才给出一致性判断。发生旋转、遮挡或身份切换时需要人工或模型结合原图复核。

抓姿几何基于多视角轮廓、假定高度、竖直夹爪、两段直线逆运动学和桌面净空。它不能保证场景障碍物避碰、真实接触或夹持稳定。堆叠估计基于可见包围盒及轮廓，无法证明套叠、变形物体折叠或插接成功。所有估计都可能受标定误差影响。

## 回放与可选历史策略

```bash
python -m bench.replay_adaptive results > /tmp/hexashell-replay.json
python -m bench.fit_recovery results --output /tmp/hexashell-recovery.json
HEXASHELL_RECOVERY_POLICY=/tmp/hexashell-recovery.json HEXASHELL_RESEARCH=adaptive \
  bash scripts/run_research.sh stack_blocks 0 10 0
```

第一条读取完整的 `events.jsonl` 与 `result.json`。原生模式缺少 PoS 的公开调用窗口，只报告可观察的量。旧轨迹不推断未记录的目标、视觉进展或官方分数，窗口缺失时清空追踪器。严格配对按已记录的配置、任务和有效预算，排除重跑歧义。无布局哈希时只比对记录的布局编号等信息。汇总 Token 包含缓存，不能直接当作费用。

第二条按轨迹划分训练集和留出集，也可用 `--holdout` 给出独立目录。恢复标签只看连续空抓后下次同臂闭爪是否报告持物。历史关联不证明策略的因果收益。至少两类干预各有 12 个训练样本、覆盖 3 局且 Wilson 区间能区分，留出各有 4 个样本、覆盖 2 局且方向一致，才会启用建议。文件缺失、格式错误、样本不足或留出不通过时自动回退。策略仅提供固定词表内的建议，不替代当前证据、预算和独立审核。

### 记录和源码

- `object_observation`、`object_effect` 和 `adaptive_focus` 分别记录测量来源、执行反馈和意图。见 [objects.py](../hexashell/research/openvl/objects.py)。
- `adaptive_attempt` 保存当时的本地三类进展、停滞模式和重试变化。迟到的审核单独写 `adaptive_effect_review`。见 [attempts.py](../hexashell/research/pos/attempts.py)。
- `adaptive_geometry` 记录自动查询。见 [query.py](../hexashell/research/gaph/query.py)。
- `adaptive_route` 与 `pos_schedule` 分别记录建议和审核是否获准。见 [adaptive.py](../hexashell/research/adaptive.py) 和 [routing.py](../hexashell/research/routing.py)。
- `result.json` 的 `research.adaptive` 汇总进展、路由次数和策略状态。身份正确率与真实稳定放置率仍需要独立标注或评测真值。运行时不读取这些真值。
