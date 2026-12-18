# HexaShell 的 PoS 任务记忆

在 codex/native-lite 的普通 RoboDojo 会话里，默认启用 openvl,gaph,pos。单独验证可设 HEXASHELL_QUERIES=pos，原生对照设为 HEXASHELL_QUERIES=""。旧反馈和影子实验保持隔离。

```python
green = robot.measure("green block")
blue = robot.measure("blue block")
pos.remember("蓝块在绿块上", relation="on", objects=[blue, green])
pos.remember("两块相邻", relation="near", objects=[blue, green], radius=0.10)
pos.check()                        # 所有已登记目标
pos.check("蓝块在绿块上")           # 单个目标
pos.history(3, action="gripper")   # 最近三次夹爪操作，包含开爪
```

同名登记更新目标。文字只是名称，成立与否来自原生测量。on 判断上方物体与支撑物的关系，near 比较三维中心距离，半径单位是米。两者都要有同帧观测。自动更新复用原生测量，不触发额外拍摄。previous 表示更早物理步的最近一次明确估计。current 可能为 satisfied、unsatisfied 或 unknown。原生支撑标签保留在 native_on，纯几何推断附 geometry_only。身份争议、缺测或证据不足会返回未知。所有结果只供 Agent 参考。

按会话保留最近 64 条动作回执，默认返回 10 条。双臂分项记录。height_mm 是动作结束时夹爪抓取中心在世界坐标系中的高度。empty_grasp 表示闭爪回执未检测到夹持，held_unverified 只表示夹住了东西。预演不写入，原生报错仍交给 Agent。没有额外审核、动作拦截、自动重试或后台模型请求。

## 短测

运行 bash bench/pos_smoke.sh。默认连接本机 18300 端口的 SAM3 服务，可通过 SAM3_URL 覆盖。合成图像使用 RTX 5080 上的 SAM3 分割，抓取动力学由 MuJoCo 模拟。

- 3 次空抓分别记录 916.20、906.11、896.12 mm，目标中心测得 785.6 mm。3 次预演均未进入历史。
- 3 个朝向分别测试默认机位两种文字提示和腕部近看，共 9 组。起始均实际堆叠，4 次误报未满足，5 次未知。人工更改场景，把底座移开并将上块放回桌面，未复测时 9 次都为未知，复测后 2 次未满足、7 次未知。这是受控状态变化，未模拟碰撞过程。
- 独立回放 results/continuity/A-place-*.json 的 40 条旧轨迹，按原生编号 1 在 2 上检查。动作后复测前全部为未知，复测后 2 次满足、6 次未满足、32 次未知。这是历史测量回放的判断分布，没有按真值计算成功率。
