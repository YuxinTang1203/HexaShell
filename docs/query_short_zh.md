# 一次回复的积木恢复测试

在 RoboDojo 策略进程设置 HEXASHELL_QUERIES，可分别选择 openvl、gaph、pos，或用英文逗号组合。当前 native-lite 的 RoboDojo 默认启用 openvl、gaph 和 pos，原生对照需显式设置 HEXASHELL_QUERIES=""。已归档的短测按各组原始配置运行。短测使用原生提示主体和同一张图，不启用自动反馈、额外动作或动作拦截。启用的组只追加对应接口说明。单次 Python 执行可以直接用返回值计算或分支。

```python
robot.query("openvl", red)
robot.query("gaph", red, blue, offset=(0.01, 0), yaw=45)
robot.query("pos", blue, green)
```

OpenVL 比较同一编号首次清楚的外观与当前复测。不能证明原物身份。GAPH 的偏移量沿世界坐标轴，以底座中心为原点，单位为米。返回轮廓边距，负值表示超出，旧尺寸仅供假设计算。PoS 查询当前两个编号之间的支撑关系，记住上次明确查询的时间和估计。运动后缺少复测时当前关系未知。三个查询都不产生新测量。

## 复现

使用本机既有 HexaShell-paired-v1、RUA-v2.14 和原生测试夹具。从 native-lite 仓库根目录调用。dry 重建起点，verify 在隔离的 Python 内核回放已有代码。这两项均不调用在线模型。live 会对五个条件各请求一次校园模型，使用新目录。

```bash
bash bench/query_short.sh dry /path/to/trial
bash bench/query_short.sh live /path/to/trial
bash bench/query_short.sh verify /path/to/trial
```

台架先复现布局 5 的放偏状态，前 57 步与历史物理轨迹逐步一致。余下 83 步由模型在一次回复内编程控制右臂。成功要求最后连续五步红块接触蓝块、中心水平偏差小于 20 mm、直立低速、已松爪且下层保持。下层连续三步不满足支撑判据记为损坏。报告模型实际用量，未换算费用。相同起点的一个样本只能检查调用与行为差异。

固定程序另用 bench/query_cpu.py 检验 20 个布局的动作、观测和轨迹哈希。它只检查接口是否干扰动作，不能估计自主决策收益。
