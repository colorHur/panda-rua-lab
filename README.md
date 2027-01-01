# Panda RUA Lab｜机械臂技能规划、后训练与故障恢复

**夹爪报警，托盘还在移动。Panda 应该先扫描、复位，还是停下来求助？**

这个项目用 MuJoCo 和 robosuite 研究机器人操作智能体（Robot Use Agent，RUA）。方孔装配中，扩散策略负责常规动作，掉件后由智能体接管。移动托盘分拣中，Qwen3-0.6B 读取空间记忆、执行回执和剩余时间，从八项技能里选下一步。Python 控制器检查位置、动作和时限，再下发指令。所有结果来自 Panda 仿真。

[装配视频](panda-assembly/media/assembly.mp4) · [技能接口](recovery-7j/skill_gate.py) · [LoRA 微调](recovery-7j/apprentice/) · [首步回报优化](recovery-7j/reward/) · [CUDA Graph](recovery-7j/graph_runner/) · [复算六组实验](recovery-7j/paired/)

## 模型更早给出指令，机械臂就能按时交付吗？

用规划器的 **937 条决策**微调末层 Q/V 和工具头，48 个故障起点的按时交付率从冻结模型的 **6.3% 升至 41.7%**。手写规则仍领先。换一批起点，再单独测推理加速，结果不同。

[![左图比较同一批 48 个起点下的冻结模型、微调模型、规则和规划器。右图展示另 72 个起点中，推理加速后有 12 次求助变成迟到。](recovery-7j/paired/overview.svg)](recovery-7j/paired/)

**12 次提议赶上了时限，机械臂却没赶上。** 逐一对齐两次运行，原本因超时回退而求助的 12 次任务都继续执行，最后全部迟到。于是给控制器加上[完工时间检查](recovery-7j/#time)。在独立的一批起点上，它拦下了 11 次迟到，也误拦了 2 次本来能按时完成的操作。

[从一次重抓读懂控制器](#retry) · [装配对照](#results) · [分拣规划](#sorting) · [回执与后训练](#recovery-j) · [本地复算](#reproduce) · [视觉抓取基线](#lift)

<a id="retry"></a>

## 一次空抓后，为什么要先撤回夹爪？

Panda 搬运方孔件时，零件从夹爪里滑落。机械臂按旧位置重抓，又抓空了。加入回撤与重定位后，36 次掉件仿真中，20 秒内恢复率从 **52.8% 升到 86.1%**。

<p align="center">
  <a href="panda-assembly/media/assembly.mp4"><img src="panda-assembly/media/assembly.gif" width="660" alt="来料偏移 8 毫米时，左侧示教路径补偿使工件挂在柱顶，右侧双目扩散策略完成装配"></a>
  <br>
  方孔装配基线，来料偏移 +8 mm。左侧为示教路径补偿，右侧为双目扩散策略。<a href="panda-assembly/media/assembly.mp4">播放视频</a>
</p>

[方孔装配策略](panda-assembly/)从 12 条示范学习抓取、对孔、下插和松手。工件掉落后，旧坐标可能已经失效。下面这条[二次开爪轨迹](recovery-rua/)记录了控制器如何在 400 步的任务时限内恢复。

| 控制步 | 当时的观测和决策 | 实现 |
|---:|---|---|
| 112 | 视觉报警通过夹爪开度复核，恢复控制器接管。 | [接管入口](recovery-rua/online_rua.py) |
| 178 | 第一次 `GRAB` 抓空，控制器把定位版本 v1 标为无效，生成失败回执。 | [技能与空间记忆](recovery-rua/skills.py) |
| 183 | 模型根据上一动作和回执选出 `RETRY`。机械臂回撤，给相机让出视野。 | [少样本提示与语法约束](recovery-rua/planner.py) |
| 213 → 218 | 连续四帧观测得到新定位 v3。控制器复核位置与方向后，再次执行 `GRAB`。 | [抓取前校验](recovery-rua/skills.py) |
| 387 | 方孔件完成装配，通过验收。 | [验收与失败分析](panda-assembly/) |

模型只能选择 `GRAB`（抓取装配）、`SHIFT`（侧推）、`RETRY`（回撤重定位）和 `STOP`（停止）。Python 控制器负责检查可达性、定位版本和位姿变化，再生成机械臂动作。这个分工也让同一套技能可以接入固定规则，检验模型选技能的实际收益。

<a id="results"></a>

## 哪些改动提高了恢复率？

每行独立比较两种方法。前三行的时限均为从任务开始计时的 20 秒，样本量和故障条件各不相同。

| 实验 | 改动 | 指标 | 对照 | 改进后 |
|---|---|---|---:|---:|
| [空抓后重试](recovery-rua/) | 在开度复核和侧移基础上，允许重新定位后再抓一次 | 掉件恢复率 | 52.8%（19/36） | **86.1%（31/36）** |
| [护栏旁避障](recovery-clearance/) | 限制侧推距离，缩短回撤路径，以 500 Hz 检查接触 | 全程无工装接触的装配成功率 | 77.1%（37/48） | **97.9%（47/48）** |
| [技能异步调度](recovery-rtc/) | 请求延迟下限为 600 ms，回撤时提前请求技能，执行前丢弃过期指令 | 掉件恢复率 | 41.7%（10/24） | **79.2%（19/24）** |
| [分拣主动诊断](recovery-belief/) | 启用 0.45 秒闭爪探测，更新故障概率 | 至少发生一次空抓的任务占比 | 31.3%（15/48） | **12.5%（6/48）** |

**重抓带来了多少收益？** 在第一组的 36 次掉件中，固定规则和 Qwen3 使用相同技能时都恢复了 31 次，技能序列逐条一致。比原来多成功的 12 次都来自空抓后的重试。把时限缩到 12 秒，两种方法都来不及完成恢复。[查看五组消融与延迟测试](recovery-rua/)

**少空抓就能多完成任务吗？** 在第四组中，启用探测后，平均用时从 8.15 秒降至 7.39 秒，两组均按时完成 23/48 个任务。[查看五种策略的对照](recovery-belief/results.svg)

<a id="sorting"></a>

## 移动托盘分拣中，什么时候值得再测一次？

补货后，两个外观相同的红色工件可能交换位置。此时夹爪又发出报警，托盘仍在移动。规划器要同时判断目标的位置、夹爪是否需要复位，以及剩余时间够不够。

1. **更新空间记忆。** [记忆模块](recovery-composer/memory_f.py)记录工件身份、位置和操作历史。补货或推移后使旧定位失效，重新读标和定位。
2. **每次只执行计划的第一步。** [多步规划器](recovery-composer/plan_f.py)用轨迹拟合的动作耗时与故障转移模型评估候选序列，在最多七次工具调用内选择抓取、转腕、推移、复位或求助。拿到回执后重新计算。
3. **区分夹爪故障与读数偏差。** [贝叶斯诊断](recovery-belief/policy_g.py)根据开度变化和执行结果更新故障概率。[在线校准](recovery-calibration/)估计传感器偏移，[自适应复测](recovery-adaptive/policy_i.py)结合闭爪、松爪反馈与剩余时间，决定是否再花 0.60 秒测量。

在 8 套新料架的 64 个配对任务中，自适应策略将固定策略的 **39 次复测减少到 12 次**，按时完成的任务从 29 个增加到 33 个。已有校准策略完成了 31 个，二者的差距仍有不确定性。一个典型失败是传感器偏差在两次采样之间反向，此时用新读数修正早先的闭爪测量，反而会放大误差。

[配对结果](recovery-adaptive/results.svg) · [复测决策模型](recovery-adaptive/fit_i.py) · [采样时序分析](recovery-adaptive/timing_i.py) · [消融与限制](recovery-adaptive/)

<a id="recovery-j"></a>

## 新校准能改写旧回执吗？

在一次固定复测失败中，夹爪第 4 拍采样，第 21 拍才收到新校准。这期间传感器偏差反向，用新值回算，闭爪时的零偏误差从 **0.422 mm 放大到 19.463 mm**。7J 用采样时间和松爪反馈检查两次测量能否共用校准。保留旧证据后，规划器先扫描确认位置，再转腕取件，在 212 拍预算内用 204 拍完成。

另取 48 个故障起点配对测试，固定复测加保护后从 10 单交付增至 12 单，新增两单都来自同一料架。自适应复测加保护前后均为 19 单。[保护判据](recovery-7j/guard_j.py) · [失败分析与实验边界](recovery-7j/#receipts)

### 从工具调用轨迹到闭环交付

从 500 个分拣起点采集轨迹，按料架划分为 360 个训练、80 个验证和 60 个留出起点。Qwen3-0.6B 根据已收到的回执给八个技能打分，Python 控制器限制合法动作、检查时限并负责下发。下面各行使用各自的评测起点。

| 问题 | 配对结果 |
|---|---|
| [监督微调能学会选工具吗？](recovery-7j/apprentice/) | 48 个故障起点中，冻结系统交付 3 单，微调系统 20 单，手工规则 25 单，概率规划器 26 单。冻结系统的 3 单成功都用过规则回退。 |
| [用整单回报优化首步有用吗？](recovery-7j/reward/) | 采集 2,112 条四选一首步分支。在另 144 个起点，监督模型交付 73 单，期望回报优化 77 单，REINFORCE 80 单，固定先扫描 85 单。后续均由同一规划器接管。 |
| 补充空抓示范能多救回订单吗？ | 在 18 个可复位起点，原模型救回 4 单。继续普通训练、混入恢复示范两组都救回相同的 10 单，未观察到补充示范的额外交付收益。 |

### 模型按时回复，机械臂还来得及完成动作吗？

[推理队列](recovery-7j/service/worker.py)防止过期提案被下一次操作取用。[CUDA Graph](recovery-7j/graph_runner/)缩短了技能打分时间。[完工检查](recovery-7j/guard_j.py)则判断当前任务还剩多少执行时间。下图对比这两次独立实验的结局。

![两个独立的 72 单实验。加速前后均按时交付 31 单，另批加入完工预测后从 37 单降到 35 单](recovery-7j/results.svg)

[八技能约束与训练目标](recovery-7j/posttrain.py) · [空抓后的受控对照](recovery-7j/#recovery) · [匿名统计](recovery-7j/evidence.json) · [复算结果](recovery-7j/report.py)

<a id="reproduce"></a>

## 本地复算

从仓库根目录运行下列命令。脚本读取已发布的汇总数据，只用 Python 标准库即可核对表中数字，无需 GPU、模型权重或仿真器。重新训练和闭环仿真所需的环境见各实验目录。

```bash
python3 recovery-rua/report.py
python3 recovery-clearance/report.py
python3 recovery-rtc/report.py
python3 recovery-belief/report.py
python3 recovery-adaptive/report_i.py --table recovery-adaptive/evidence.json
python3 recovery-7j/report.py
python3 recovery-7j/paired/report.py
```

在第一条命令的输出中，比较 `rule_plus`、`matched`、`rua` 三行，分别对应增强规则、具备重试能力的固定规则和 Qwen3 调度。

最后两条命令分别从汇总矩阵和匿名记录核对交付结果。后者还会从每次模型调用的耗时复算 P50、P95。要试用合成回执、检查过期指令或运行训练目标的单元测试，见 [7J 运行说明](recovery-7j/#run)。

<details>
<summary>更多对照实验与源码</summary>

| 问题 | 结果与入口 |
|---|---|
| 如何判断何时接管？ | [异常预警](recovery-risk/)在提前至少 0.20 秒的条件下比较阈值规则与神经网络，附[漏报率复算](recovery-risk/report.py)。 |
| 掉件后如何恢复？ | [回撤与重抓](recovery-regrasp/)比较不介入、固定触发与学习式触发，记录视觉误差导致的误放。 |
| 剩余时间够不够侧推？ | [工具价值估计](recovery-budget/)比较五种时限下的规则、价值模型与 Qwen。[价值网络](recovery-budget/value.py) · [工具接口](recovery-budget/rua.py) |
| 两步规划优于始终重抓吗？ | [重抓时间预算](recovery-horizon/)中两组均完成 15/36 个任务，两步规划平均少占用 3.44 秒，同时增加了求助次数。 |
| 相同观测能否对应不同故障？ | [多技能恢复](recovery-composer/)从相同起点比较自行恢复和必须复位两种分支。[对照图](recovery-composer/results.svg) |
| 如何验证路径和调度？ | [护栏旁的路径控制器](recovery-clearance/clearance.py) · [异步调度示例](recovery-rtc/demo.py) · [时延对照](recovery-rtc/results.svg) |
| 校准后偏差还会变化吗？ | [固定校准](recovery-calibration/)将偏移估计平均绝对误差从 3.21 mm 降至 1.70 mm。[自适应复测](recovery-adaptive/)继续测试漂移和反向故障。 |

</details>

## 视觉策略与装配基线

在 16 组新组合工况下，双目扩散策略通过 16 组，动作块行为克隆（BC）通过 14 组。两者使用同一工位、感知方法和验收标准，每组各测一次。开头动图展示的是示教路径补偿与扩散策略，下面的配对数据用于比较 BC 和扩散策略。

[装配方法与失败分析](panda-assembly/) · [32 条配对记录](panda-assembly/evidence/paired.json) · [复算脚本](panda-assembly/report.py)

<a id="lift"></a>

### Panda Lift · 视觉模仿学习与动作扩散

在 MuJoCo / robosuite 的 Panda Lift 任务中，对比单步行为克隆（BC）与扩散策略（Diffusion Policy）。两种策略都只使用 **84×84 单目 RGB 和 9 维本体状态**，正常画面下成功率均超过 97%。

[复算结果](#复算结果) · [训练与评测](franka-visual/docs/REPRODUCING.md) · [遮挡消融](franka-visual/docs/OCCLUSION.md) · [CUDA Graph 推理](franka-visual/docs/INFERENCE.md)

### 遮住画面中央，机械臂还能抓起方块吗？

<p align="center">
  <a href="franka-visual/media/occlusion-24.mp4"><img src="franka-visual/media/occlusion-24.gif" width="512" alt="同一次 Panda 抓取回放，左侧为原始相机画面，右侧为扩散策略接收的中央遮挡画面"></a>
  <br>
  <b>左侧为原始画面，右侧为策略实际输入</b> · <a href="franka-visual/media/occlusion-24.mp4">播放 MP4</a>
</p>

上图是增强后的扩散策略在初态 65000 上的一次成功抓取。对同一段观测序列施加相同大小的遮挡后重新训练，在 50 个共享初态上，中央 24×24 遮挡下的成功率从 **4.0% 提升至 64.0%**，正常画面下从 **99.3% 降至 92.0%**。[查看七种条件的配对结果](franka-visual/docs/OCCLUSION.md)

### 同一初态下的成功与失败

| BC · 成功 | Diffusion Policy · 成功 | Diffusion Policy · 失败 |
|:---:|:---:|:---:|
| [![BC 抬升物块](franka-visual/media/bc-success.png)](franka-visual/media/bc-success.mp4) | [![扩散策略抬升物块](franka-visual/media/diffusion_policy-success.png)](franka-visual/media/diffusion_policy-success.mp4) | [![扩散策略未能抬升](franka-visual/media/diffusion_policy-failure.png)](franka-visual/media/diffusion_policy-failure.mp4) |

点击图片查看轨迹。三段均来自任务 50000、训练种子 7。后两段使用同一扩散模型和初态，仅改变采样噪声。[视频索引](franka-visual/evidence/video-index.json)

### 同一批初态，两种控制方式

| 输入 | BC | Diffusion Policy | 成功率差值及配对 95% 区间 |
|---|---:|---:|---:|
| [单目 RGB + 9 维本体状态](franka-visual/RESULTS.md) | 97.67% | 98.78% | +1.11 pp [−0.44, +3.00] |
| [19 维状态，含物体真值](franka-sim/RESULTS.md) | 89.67% | 96.67% | +7.00 pp [+3.00, +11.22] |

每行独立使用 100 个初态。行内共享初态，行间使用不同任务集。每个模型训练 10,000 次更新，用 20 个验证初态选权重。测试时先在训练种子内平均扩散采样结果，再按任务配对计算差值。**视觉条件下，两种方案的差距尚不明确。** 低维条件下，扩散配置领先 7 个百分点。

- **BC** 用当前帧直接回归 7 维动作，每个控制步更新一次。
- **Diffusion Policy** 用两帧历史作为条件，EMA U-Net 经 10 步 DDIM 生成 16 步动作。第一个预测对应上一时刻，取第 2 至第 9 项执行，然后重新观测。
- **成功判定** 沿用 Lift 定义，方块中心高于桌面 4 cm。控制频率为 20 Hz，最长 400 步。

### 用 CUDA Graph 加速重规划

保留 EMA 权重与 DDIM 步数，将视觉编码和去噪循环捕获为 CUDA Graph。在 RTX 3060 Laptop GPU 上，300 对同输入计时的中位延迟从 **56.35 ms 降至 43.93 ms**，降幅 **22.0%**。三份权重在一个开发初态上逐步比对，121 个动作和 124 个仿真状态全部相同。[计时边界与复现命令](franka-visual/docs/INFERENCE.md)

### 复算结果

只需 Python 和 NumPy。命令从仓库内的逐任务成功计数与计时样本重新计算 30 组比较、配对区间和延迟分位数，无需 GPU、模型或原始轨迹。

```bash
cd franka-visual
python -m pip install numpy==1.26.4
python -m lift.results
```

| 想看什么 | 代码与材料 |
|---|---|
| 200 条演示如何生成 9,666 帧 RGB | [状态恢复与对齐](franka-visual/scripts/visual_prepare.py) · [数据清单](franka-visual/evidence/data-preparation.json) |
| 如何训练、选模和评估 | [视觉主流程](franka-visual/scripts/visual_study.py) · [实验配置](franka-visual/configs/VISUAL-STUDY-PLAN.md) · [独立审计](franka-visual/scripts/visual_audit.py) |
| 如何施加扰动和测量收益 | [相机与训练增强](franka-visual/lift/vision.py) · [消融入口](franka-visual/lift/ablation.py) · [统计复算](franka-visual/lift/results.py) |
| 如何加速动作生成 | [规划与动作队列](franka-visual/lift/planner.py) · [配对计时](franka-visual/lift/benchmark.py) · [闭环回归](franka-visual/lift/check_rollout.py) |

策略基于 [robomimic](https://github.com/ARISE-Initiative/robomimic) 的 BC 和 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 实现。项目保留了[视觉实验冻结源码](franka-visual/frozen/)、[低维对照](franka-sim/)和早期 [二维机械臂实验](PLANAR.md)。

完整环境中，在仓库根目录执行 `PYTHON=franka-visual/.venv/bin/python ./verify.sh`，分别运行视觉抓取、低维控制、方孔装配与二维测试。
