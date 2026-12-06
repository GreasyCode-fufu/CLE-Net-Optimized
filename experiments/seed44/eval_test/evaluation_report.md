# cle_bicubic_bias 评估报告

- 权重: `/data/cle/auto/prueNetwork/CLE-Net-Repro-copy/runs/continuous_bias/cle_bicubic_bias_seed44/cle_bicubic_bias/model_best.pth`
- 测试集: `/home/login/data/cle/auto/Network/CLE-Net/datasets/cle_ac_v1/test`  (共 576 张)
- 归一化: run_meta.json(imagenet)  mean=[0.485, 0.456, 0.406]
- img_size: 224

## 主指标

| 指标 | 值 |
|---|---|
| **Macro-F1** | 0.9739 |
| Accuracy | 0.9740 |
| Macro-AUROC (OvR) | 0.9957 |

## 补充总体指标

| 指标 | 值 |
|---|---|
| Weighted-F1 | 0.9740 |
| Balanced Acc | 0.9737 |
| Macro-Sensitivity | 0.9737 |
| Macro-Specificity | 0.9869 |
| Macro-Precision | 0.9741 |
| AUC-PR (Macro) | 0.9913 |
| Cohen's Kappa | 0.9608 |
| MCC | 0.9609 |

## 模型复杂度与推理效率

| 指标 | 值 |
|---|---|
| MACs | 19.41G |
| FLOPs | 38.81G |
| Params | 31.28M |
| Pure-Inference FPS | 107.6 (9.30 ms/张) |
| End-to-End FPS | 71.3 |
| 测试样本数 | 576 |

## 每类指标 (One-vs-Rest)

| 类 | Sensitivity | Specificity | Precision | F1 | NPV | AUROC | AUC-PR | support |
|---|---|---|---|---|---|---|---|---|
| Benign_lesions | 0.9712 | 0.9783 | 0.9619 | 0.9665 | 0.9836 | 0.9944 | 0.9846 | 208 |
| Malignant_lesions | 0.9602 | 0.9850 | 0.9657 | 0.9630 | 0.9825 | 0.9929 | 0.9899 | 176 |
| body_of_stomach_normal | 0.9896 | 0.9974 | 0.9948 | 0.9922 | 0.9948 | 0.9998 | 0.9995 | 192 |

### 每类 TP/FP/TN/FN

- **Benign_lesions**: TP=202 FP=8 TN=360 FN=6
- **Malignant_lesions**: TP=169 FP=6 TN=394 FN=7
- **body_of_stomach_normal**: TP=190 FP=1 TN=383 FN=2

## 混淆矩阵 (行=真实, 列=预测)

| | Benign_lesions | Malignant_lesions | body_of_stomach_normal |
|---|---|---|---|
| Benign_lesions | 202 | 6 | 0 |
| Malignant_lesions | 6 | 169 | 1 |
| body_of_stomach_normal | 2 | 0 | 190 |

## Classification Report (sklearn)

```
                        precision    recall  f1-score   support

        Benign_lesions     0.9619    0.9712    0.9665       208
     Malignant_lesions     0.9657    0.9602    0.9630       176
body_of_stomach_normal     0.9948    0.9896    0.9922       192

              accuracy                         0.9740       576
             macro avg     0.9741    0.9737    0.9739       576
          weighted avg     0.9740    0.9740    0.9740       576

```