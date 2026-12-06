# cle_bicubic_bias 评估报告

- 权重: `/data/cle/auto/prueNetwork/CLE-Net-Repro-copy/runs/continuous_bias/cle_bicubic_bias_seed42/cle_bicubic_bias/model_best.pth`
- 测试集: `/home/login/data/cle/auto/Network/CLE-Net/datasets/cle_ac_v1/test`  (共 576 张)
- 归一化: run_meta.json(imagenet)  mean=[0.485, 0.456, 0.406]
- img_size: 224

## 主指标

| 指标 | 值 |
|---|---|
| **Macro-F1** | 0.9706 |
| Accuracy | 0.9705 |
| Macro-AUROC (OvR) | 0.9966 |

## 补充总体指标

| 指标 | 值 |
|---|---|
| Weighted-F1 | 0.9705 |
| Balanced Acc | 0.9705 |
| Macro-Sensitivity | 0.9705 |
| Macro-Specificity | 0.9851 |
| Macro-Precision | 0.9706 |
| AUC-PR (Macro) | 0.9937 |
| Cohen's Kappa | 0.9556 |
| MCC | 0.9556 |

## 模型复杂度与推理效率

| 指标 | 值 |
|---|---|
| MACs | 19.41G |
| FLOPs | 38.81G |
| Params | 31.28M |
| Pure-Inference FPS | 90.4 (11.06 ms/张) |
| End-to-End FPS | 64.6 |
| 测试样本数 | 576 |

## 每类指标 (One-vs-Rest)

| 类 | Sensitivity | Specificity | Precision | F1 | NPV | AUROC | AUC-PR | support |
|---|---|---|---|---|---|---|---|---|
| Benign_lesions | 0.9663 | 0.9783 | 0.9617 | 0.9640 | 0.9809 | 0.9957 | 0.9929 | 208 |
| Malignant_lesions | 0.9659 | 0.9850 | 0.9659 | 0.9659 | 0.9850 | 0.9953 | 0.9904 | 176 |
| body_of_stomach_normal | 0.9792 | 0.9922 | 0.9843 | 0.9817 | 0.9896 | 0.9989 | 0.9978 | 192 |

### 每类 TP/FP/TN/FN

- **Benign_lesions**: TP=201 FP=8 TN=360 FN=7
- **Malignant_lesions**: TP=170 FP=6 TN=394 FN=6
- **body_of_stomach_normal**: TP=188 FP=3 TN=381 FN=4

## 混淆矩阵 (行=真实, 列=预测)

| | Benign_lesions | Malignant_lesions | body_of_stomach_normal |
|---|---|---|---|
| Benign_lesions | 201 | 6 | 1 |
| Malignant_lesions | 4 | 170 | 2 |
| body_of_stomach_normal | 4 | 0 | 188 |

## Classification Report (sklearn)

```
                        precision    recall  f1-score   support

        Benign_lesions     0.9617    0.9663    0.9640       208
     Malignant_lesions     0.9659    0.9659    0.9659       176
body_of_stomach_normal     0.9843    0.9792    0.9817       192

              accuracy                         0.9705       576
             macro avg     0.9706    0.9705    0.9706       576
          weighted avg     0.9705    0.9705    0.9705       576

```