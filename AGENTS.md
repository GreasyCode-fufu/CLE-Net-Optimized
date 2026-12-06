# CLE-Net-Optimized 项目导航

本项目位于 ubuntu-server。请先阅读 README.md 与 INNOVATIONS.md。它保存相对 CLE-Net-Repro 的最终最优版本 `cle_bicubic_bias`，以及 CLE_ac_v1 的固定划分、三个种子 42、43、44 的权重和评估证据。

- 最优网络入口是 `models/cle_net.py` 的 `OptimizedCLENet`，评估入口是 `bash run.sh SEED val|test`。运行环境为 Conda `sunfuxiang`。
- `checkpoints/` 的权重已包含 EGB ×0.85、SCG ×1.15 和种子对应的类别偏置。加载时不要重复乘系数或再加偏置。
- `experiments/` 为已有结果和来源记录。新运行写入独立目录。固定 test 已参与挑选方案，比较时保留该实验口径。
- 原始项目是同级 `CLE-Net-Repro`，完整实验来源是同级 `CLE-Net-Repro-copy` 的 `codex/cle-continuous` 分支、提交 `035bf8f`。详细创新、结果和限制在 INNOVATIONS.md。
