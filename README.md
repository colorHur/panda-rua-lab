# Panda 机器人学习 · 从视觉抓取到精密装配

[方孔装配与失败分析](panda-assembly/) · [32 条配对结果](panda-assembly/evidence/paired.json) · [抓取与遮挡实验](#lift) · [推理优化](franka-visual/docs/INFERENCE.md)

## [RUA 持续在线自校准 · 值得再花 0.60 秒复测吗？](recovery-adaptive/)

Panda 在移动托盘分拣时，用闭爪和松爪反馈判断是否需要复测，再决定是否采纳新校准。8 套新料架、两种此前未用的工件排列、64 个随机漂移或反向故障订单中，7H 按时恢复 **31 单**，固定复测 **29 单**，自适应复测 **33 单**。自适应组将固定组的 39 次复测降至 12 次，空抓订单从 4 单降至 0 单。相对 7H 的恢复率差仍有不确定性。另测了 90 和 260 ms 链路延迟，以及屏蔽松爪反馈后重训的效果。

[配对结果与局限](recovery-adaptive/) · [训练](recovery-adaptive/fit_i.py) · [RUA 工具选择](recovery-adaptive/policy_i.py) · [结果图](recovery-adaptive/results.svg) · [匿名汇总](recovery-adaptive/evidence.json)

## [RUA 鲁棒主动诊断 · 当传感器偏低时，夹爪真的卡住了吗？](recovery-calibration/)

7H 从自检的四段读数中估计差分偏移，结合两次探测的联合后验重新规划。在另一批 48 个带偏差的故障订单中，未校准完成 **19 单**，均值和鲁棒校准均完成 **21 单**。鲁棒校准将偏移估计 MAE 从 3.21 降至 1.70 mm。自检后偏差反向时，旧参考会误导诊断，这也促成了 7I 的任务中复测。

[校准方法与消融](recovery-calibration/) · [结果图](recovery-calibration/results.svg) · [匿名汇总](recovery-calibration/evidence.json)

## [RUA 主动诊断 · 夹爪报警后，值得花 0.45 秒试一下吗？](recovery-belief/)

用 128 条物理仿真轨迹训练和校准夹爪观测模型。Panda 根据探测回执更新故障概率，再结合剩余时间选择抓取、复位或求助。六套新料架上，强规则按时恢复 **15/48**，冻结的 7F 多步和 7G 主动诊断均为 **23/48**。相比 7F，主动诊断将出现空抓的订单从 **15 单降至 6 单**，平均少占用 0.76 秒，求助仍为 23 单。另做差分读数偏移测试，发现 3 次本可按时完成的求助，并从相同求助点继续执行予以验证。

[五组对照与复现](recovery-belief/) · [信念空间规划](recovery-belief/policy_g.py) · [结果图](recovery-belief/results.svg) · [匿名汇总](recovery-belief/evidence.json)

## [RUA 多技能恢复 · 何时值得跳过夹爪复位？](recovery-composer/)

用 240 条反事实轨迹训练工具耗时和故障转移模型，让 Panda 在移动托盘前重定位、转腕、推移脱困、复位或求助。36 个复合故障任务上，强规则按时恢复 **13 单**，单步和多步各 **10 单**。多步平均少占用 3.03 秒，同时多求助 5 次。另取 12 个起点检验相同观测下的两种隐藏故障。夹爪自愈时，多步跳过复位，按时完成 **12/12**。必须复位时，同样的决定造成 12 次空抓。额外延迟 260 ms 时，38 次工具提案全部过期并回退到本地规则。

[主测试与分叉对照](recovery-composer/) · [多步规划](recovery-composer/plan_f.py) · [结果图](recovery-composer/results.svg) · [匿名汇总](recovery-composer/evidence.json)

## [RUA 空抓恢复 · 还值得再抓一次吗？](recovery-horizon/)

在 Panda 移动托盘分拣任务上，用 208 条配对反事实分支训练重抓耗时和失败转移模型。36 个随机故障任务中，两步规划和始终重抓都按时完成 **15 单**，两步规划平均少占用 **3.44 秒**，求助由 7 单增至 21 单。另 12 个临界时限任务上，两步规划完成 7 单，预算规则和旧打分器各完成 6 单。单步与两步的实际动作相同，尚未证明规划深度带来独立收益。

[实测对照与复现](recovery-horizon/) · [规划器](recovery-horizon/horizon.py) · [结果图](recovery-horizon/results.svg) · [匿名汇总](recovery-horizon/evidence.json)

## [RUA 工具决策 · 剩余时间够不够先侧推？](recovery-budget/)

用同一掉件状态的不同动作结果训练价值网络，在 12 个新来源、48 次掉件上与规则及本地 Qwen 配对比较。18 秒内，保守规则、时间规则、价值网络分别救回 **7、16、16 次**，工装接触分别为 **8、9、8 次**。20 秒内三者均救回 40 次，价值网络平均少占用 0.80 秒。只有 11 次能在两个工具之间选择。19 秒时，给 Qwen 加入估值提示反而少救回了 10 次。

[五种时限下的结果与局限](recovery-budget/) · [价值模型](recovery-budget/value.py) · [工具接口](recovery-budget/rua.py) · [复算汇总](recovery-budget/report.py)

## [RUA 恢复规划 · 掉件靠近护栏，先侧推还是直接抓？](recovery-clearance/)

12 个新来源，五组配对对照。20 秒内，限幅侧推和重新定位将无工装接触救回从 **37/48 提到 47/48**。逐物理子步检查还发现一次控制周期漏掉的短暂接触。时限缩至 18 秒后，原路径反而多完成 5 次。相同技能下 Qwen 与查表动作一致。

[时间预算曲线和漂移测试](recovery-clearance/) · [控制器](recovery-clearance/clearance.py)

## [推理变慢时，机器人还能及时重抓吗？](recovery-rtc/)

把 FR3 部署中的异步调度思路接到 RUA 恢复技能上。新一批 24 次物理掉件中，请求至少等待 600 ms 时，定位后才请求工具救回 **10/24**，提前请求和加入超时回退均救回 **19/24**。加入回退后，平均等待从 0.575 秒降到 0.192 秒，全部有效决策由本地规则完成。另做了墙钟发令测试和按重抓阶段对齐的故障对照。

[查看延迟对照图、控制器与实时性能](recovery-rtc/) · [运行合成异步示例](recovery-rtc/demo.py)

## [第一次重抓又失败，机器人该怎么办？](recovery-rua/)

在 72 个 MuJoCo 配对场景中，原固定规则救回 16/36 次掉件，加入开度复核与侧移后救回 19/36 次。允许空抓后重新定位和重试，Qwen 工具调度和同技能固定调度均救回 **31/36 次**。两者选了相同的技能序列。将每次工具决策等待固定为 600 ms 后，救回数降至 16/36。

[查看空间记忆、失败回执、误干预与延迟实验](recovery-rua/) · [复算匿名汇总](recovery-rua/report.py)

## [掉件后，机器人能自己捡回来吗？](recovery-regrasp/)

Panda 在 MuJoCo 中完成回撤、重新定位、重抓和装配。首轮 36 次搬运掉件，不介入通过 0 次，固定规则和学习式触发各救回 29 次。完成恢复需要额外时间，原 12 秒预算内均为 0 次。

独立压力测试中，加入开度复核与一次侧移后，两种触发方式均从 9/16 提升至 10/16。两帧 75 mm 视觉误差引发的误放从 8/8 降至 0/8。[查看配对结果、误干预代价与控制器](recovery-regrasp/)。

## [装配异常发生后，何时介入？](recovery-risk/)

新增 108 条闭环仿真，与原有 72 条按示范来源整组划分。54 条新测试中，按终止前至少 0.20 秒报警计，阈值规则和三种子神经网络均误报 3/31 条成功轨迹，分别及时识别 19/23 和 22/23 条失败。另在 4 条验证组长缺测轨迹上，立即延长刚体估计有 4 条通过，延后 0.8 秒有 0 条通过。

[查看实验、失败案例与限制](recovery-risk/) · [复算不同反应时间下的漏报率](recovery-risk/report.py)

## 方孔装配 · 学习对孔、下插与松手

在 MuJoCo 工位中，两台相机观测带标记的方孔件与方柱。策略从 12 条示范学习夹取、搬运、下插、松手和退出。**16 组新组合工况中，扩散策略通过 16 组，动作块 BC 通过 14 组**。含失败的最终水平偏差中位数分别为 0.907 mm 和 1.075 mm。两种模型共用同一工位、感知方法和验收条件，每组各测一次。

<p align="center">
  <a href="panda-assembly/media/assembly.mp4"><img src="panda-assembly/media/assembly.gif" width="620" alt="同一来料偏移下，左侧示教补偿使工件挂在柱顶，右侧双目扩散策略完成装配"></a>
</p>

上图为 +8 mm 来料偏移的早期调试案例。左侧为示教路径补偿，右侧为双目扩散策略。动作块 BC 对照来自独立的配对评测。[查看两次失败和验收标准](panda-assembly/) · [播放 MP4](panda-assembly/media/assembly.mp4)

仅用 Python 标准库即可复算装配结果。

```bash
python3 panda-assembly/report.py
```

<a id="lift"></a>

## Panda Lift · 视觉模仿学习与动作扩散

在 MuJoCo / robosuite 的 Panda Lift 任务中，对比单步行为克隆（BC）与扩散策略（Diffusion Policy）。两种策略都只使用 **84×84 单目 RGB 和 9 维本体状态**，正常画面下成功率均超过 97%。

[复算结果](#复算结果) · [训练与评测](franka-visual/docs/REPRODUCING.md) · [遮挡消融](franka-visual/docs/OCCLUSION.md) · [CUDA Graph 推理](franka-visual/docs/INFERENCE.md)

## 遮住画面中央，机械臂还能抓起方块吗？

<p align="center">
  <a href="franka-visual/media/occlusion-24.mp4"><img src="franka-visual/media/occlusion-24.gif" width="512" alt="同一次 Panda 抓取回放，左侧为原始相机画面，右侧为扩散策略接收的中央遮挡画面"></a>
  <br>
  <b>左侧为原始画面，右侧为策略实际输入</b> · <a href="franka-visual/media/occlusion-24.mp4">播放 MP4</a>
</p>

上图是增强后的扩散策略在初态 65000 上的一次成功抓取。对同一段观测序列施加相同大小的遮挡后重新训练，在 50 个共享初态上，中央 24×24 遮挡下的成功率从 **4.0% 提升至 64.0%**，正常画面下从 **99.3% 降至 92.0%**。[查看七种条件的配对结果](franka-visual/docs/OCCLUSION.md)

## 同一初态下的成功与失败

| BC · 成功 | Diffusion Policy · 成功 | Diffusion Policy · 失败 |
|:---:|:---:|:---:|
| [![BC 抬升物块](franka-visual/media/bc-success.png)](franka-visual/media/bc-success.mp4) | [![扩散策略抬升物块](franka-visual/media/diffusion_policy-success.png)](franka-visual/media/diffusion_policy-success.mp4) | [![扩散策略未能抬升](franka-visual/media/diffusion_policy-failure.png)](franka-visual/media/diffusion_policy-failure.mp4) |

点击图片查看轨迹。三段均来自任务 50000、训练种子 7。后两段使用同一扩散模型和初态，仅改变采样噪声。[视频索引](franka-visual/evidence/video-index.json)

## 同一批初态，两种控制方式

| 输入 | BC | Diffusion Policy | 成功率差值及配对 95% 区间 |
|---|---:|---:|---:|
| [单目 RGB + 9 维本体状态](franka-visual/RESULTS.md) | 97.67% | 98.78% | +1.11 pp [−0.44, +3.00] |
| [19 维状态，含物体真值](franka-sim/RESULTS.md) | 89.67% | 96.67% | +7.00 pp [+3.00, +11.22] |

每行独立使用 100 个初态。行内共享初态，行间使用不同任务集。每个模型训练 10,000 次更新，用 20 个验证初态选权重。测试时先在训练种子内平均扩散采样结果，再按任务配对计算差值。**视觉条件下，两种方案的差距尚不明确。** 低维条件下，扩散配置领先 7 个百分点。

- **BC** 用当前帧直接回归 7 维动作，每个控制步更新一次。
- **Diffusion Policy** 用两帧历史作为条件，EMA U-Net 经 10 步 DDIM 生成 16 步动作。第一个预测对应上一时刻，取第 2 至第 9 项执行，然后重新观测。
- **成功判定** 沿用 Lift 定义，方块中心高于桌面 4 cm。控制频率为 20 Hz，最长 400 步。

## 用 CUDA Graph 加速重规划

保留 EMA 权重与 DDIM 步数，将视觉编码和去噪循环捕获为 CUDA Graph。在 RTX 3060 Laptop GPU 上，300 对同输入计时的中位延迟从 **56.35 ms 降至 43.93 ms**，降幅 **22.0%**。三份权重在一个开发初态上逐步比对，121 个动作和 124 个仿真状态全部相同。[计时边界与复现命令](franka-visual/docs/INFERENCE.md)

## 复算结果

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
