# CLE-Net-Optimized

**最新续轮结果**　种子 42、43、44 的平均 Macro-F1 为 **97.6827%**。轻量版平均每图 3.160 次前向。[发布说明与复验入口](renewed/README.md) · [详细方法](renewed/METHOD.md) · [实验结果](renewed/results/rollup.json)

独立整理的最优 CLE-Net 配置 `cle_bicubic_bias`。目录内有最终模型、三个种子的权重、CLE_ac_v1 原划分以及实验结果。原始参考项目为 `/home/login/data/cle/auto/prueNetwork/CLE-Net-Repro`。对比原项目的具体改动见 [INNOVATIONS.md](INNOVATIONS.md)。

| 路径 | 内容 |
| --- | --- |
| `models/` | ConvNeXt-T 骨干、EGB/PFESA、SCG、最优推理流程 |
| `checkpoints/seed{42,43,44}/` | 已校准的权重和拟合元数据 |
| `data/cle_ac_v1/` | 实际复制的 train 2,077、val 427、test 576 张图像 |
| `experiments/` | 最优配置的逐种子预测、混淆矩阵、统计指标，拟合偏置所用的 val 预测，以及候选排名和配对分析 |
| `provenance/` | 原始参考结果、环境规格与数据 SHA-256 清单 |

## 运行评估

```bash
conda activate sunfuxiang
for seed in 42 43 44; do
    bash run.sh "$seed" test
done
```

同样可以传入 `val`。默认写入 `runs/seed42_test/` 等目录。重新评估时可用第三个参数指定新的输出目录。代码严格加载 checkpoint，会使用本项目中的数据和权重。原评估文件中的绝对路径保留为来源记录。

本目录中的数据和权重保存在服务器文件系统。Git 版本记录代码、文档、汇总和校验清单。部署时如跨机器迁移，请一并复制 `data/` 与 `checkpoints/`。
