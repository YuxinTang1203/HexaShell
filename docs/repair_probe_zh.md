# 空抓后，下一轮代码改了什么？

[原始两轮程序](../results/paired-live/5-1.json)来自旧版分组提示的 CPU 恢复实验。第二轮注释已指出右手空抓，代码仍在 0.931 m 闭爪。程序自己写出的物体中心高度为 0.786 m，相差 145 mm。

[离线脚本](../bench/repair_probe.py)重新运行原始第一轮，核对起始输入摘要和逐步物理历史。第二轮剩余 69 步，交叉改变三个因素。抓取高度改为中心高度，放置高度改为底座顶面加半个物高，或删去第二轮所有显式 wait。所有改动由实验者指定，未请求模型，也未改运行时。

| 改抓取高度 | 删除等待 | 闭爪持物 | 原放置高度 0.951 m | 改放置高度 0.8495 m |
|---|---|---|---|---|
| 否 | 否 | 否 | 失败，69 步 | 失败，69 步 |
| 否 | 是 | 否 | 失败，55 步 | 失败，65 步 |
| 是 | 否 | 是 | 失败，69 步 | 失败，69 步 |
| 是 | 是 | 是 | 成功，64 步 | 物理成功，69 步，程序触及步数上限 |

[八条记录](../results/repair_probe.jsonl)来自一个布局。成功按最后连续五步的接触、姿态、速度、偏移、松爪及下层关系评分。删等待同时改变物理节奏与步数，不能据此推荐通用删除等待或从高处释放。

下一步固定失败后的对话与观测，比较原生输出、单独补充夹持事实、补充夹持事实和同一坐标系的抓点与目标测量差。各组给相同剩余步数，不提供修复答案。目标来源必须可追溯，不用最近邻猜意图。分别记录生成程序是否改变有效参数、闭爪是否持物、最终成功及损坏。配对重复采样，同时纳入成功轨迹以衡量误导风险。

复现时从 Native Lite 根目录执行，依赖本机已有的配对台架和归档程序。

```bash
repo=$PWD
cd "$HOME/code/HexaShell-paired-v1"
export PYTHONPATH="$repo:$repo/tests:$HOME/code/HexaShell-counterexamples/.venvs/mj:$HOME/code/RUA-v2.14/bench/gaph_physics:$PWD"
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$HOME/code/HexaShell/.venvs/research/bin/python" -B "$repo/bench/repair_probe.py"
```
