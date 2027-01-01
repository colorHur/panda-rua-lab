# Panda Lift | 固定训练预算下的行为克隆与动作扩散

在 MuJoCo 和 robosuite 的 Panda Lift 仿真中，用 robomimic 训练行为克隆（BC）和扩散策略。两者接收相同的 19 维低维观测，包含物块真实状态，输出 7 维 OSC_POSE 控制指令。物块中心离桌面超过 4 cm 即判定成功并结束回合。

| 方法 | 种子 7 / 17 / 27 成功率 | 平均成功率 | 参数量 | 三模型训练合计 |
|---|---|---|---|---|
| BC，两层 1024 单元的 MLP | 92% / 87% / 90% | 89.67% | 1.08 M | 1.5 分钟 |
| 动作扩散，U-Net + EMA + DDIM 10 步 | 98.67% / 97% / 94.33% | 96.67% | 65.76 M | 27.3 分钟 |

两种策略共用 180 条训练演示，另外留出 20 条。每个模型更新 10,000 次，批量大小为 32。在 20 个仿真验证任务上选定六个模型后，冻结权重，在相同的 100 个测试初态上分别回放。BC 共回放 300 次，扩散策略共回放 900 次。

**扩散策略的平均成功率高出 7.00 个百分点**。固定这六个模型，按 100 个配对任务重采样，差值的 95% 区间为 [+3.00, +11.22] 个百分点。扩散策略平均每次重规划耗时约 56 ms，超过 20 Hz 控制周期的 50 ms，执行时由动作块分摊推理成本。

![正式对照](media/comparison.png)

## 实验资料

- [完整结果与计时](RESULTS.md)给出不同噪声条件下的成功率、显存占用和推理耗时。
- [固定实验协议](configs/STUDY-PLAN.md)与[环境准备和复现](docs/REPRODUCING.md)说明训练预算、选模标准与运行顺序。
- [源码版本](evidence/provenance.json) · [结果汇总](evidence/summary.json) · [实验审计](evidence/audit.json)

## 视频

视频按实验保存的轨迹重放。[视频索引](evidence/video-index.json)记录了对应的原始轨迹，索引中的 `videos/` 对应当前目录下的 `media/`。

| 方法 | 成功 | 失败 |
|---|---|---|
| BC | [播放](media/bc-success.mp4) | [播放](media/bc-failure.mp4) |
| 扩散 | [播放](media/diffusion_policy-success.mp4) | [播放](media/diffusion_policy-failure.mp4) |

## 复现实验

按环境说明准备 Python 3.11、GPU、EGL、固定版本的依赖和演示数据，在本目录执行以下命令。

```bash
.venv/bin/python -m pytest -q tests
./sim preflight --out runs/NEW-PREFLIGHT
./sim study --preflight runs/NEW-PREFLIGHT --out runs/NEW-STUDY
./sim audit --out runs/NEW-STUDY
```

每次预检和正式实验都使用新目录。预检按 8 小时预算估算训练耗时，优先选择 10,000 次更新，若超时则统一改用 6,000 次，两档都超时则停止。训练失败或超时时保留原配置和未完成状态。正式实验进度记录在新目录的 `status.json` 中，`./sim status` 用于早期冒烟测试。

仓库提供源码、配置、结果汇总和审计报告。完整审计读取本地训练生成的模型、轨迹及运行日志。
