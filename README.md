# Retinal vessel segmentation on [DRIVE](https://drive.grand-challenge.org/)

This repository will detail how you can train and deploy a U-Net for retinal vessel segmentation on the [DRIVE](https://drive.grand-challenge.org/) dataset using Docker.

💡 To use the pre-trained model and wrap it in a Docker container, follow the instructions provided in the [documentation](https://grand-challenge.org/documentation/create-your-own-algorithm/) for grand-challenge.org.

## Requirements (for training)

* monai
* SimpleITK
* numpy
* scipy
* skimage
* torch  
* torchvision

## Training

For training the algorithm, first download the [DRIVE dataset](https://drive.grand-challenge.org/Download/) and place the files under `data/`. You'll need to sign up for the Challenge through [grand-challenge.org](https://grand-challenge.org) to access the link to the dataset.

For the original training workflow only (overwrites the default local weights):
```bash
python train.py
```

## Pre-trained weights

Supply your own local weights under the name `best_metric_model_segmentation2d_dict.pth`.

## Inference

Run `inference.py` to take a test image and plot the prediction along with the input image.
## 本地学习记录

本地工作副本基于 [DIAGNijmegen/drive-vessels-unet](https://github.com/DIAGNijmegen/drive-vessels-unet)，原仓库的 Apache-2.0 LICENSE 已保留。训练代码按 `data/DRIVE/training` 读取图片与人工标注。当前脚本默认 1000 轮，可用 `RETINA_EPOCHS` 设置训练轮数，也可用 `RETINA_RESUME_FROM` 从已有权重继续训练。

### 在 Windows PowerShell 中训练

从项目主目录运行：

```powershell
$env:RETINA_EPOCHS = "100"
.\.venv\Scripts\python.exe .\train.py
```

### 计算验证集 Dice

```powershell
.\.venv\Scripts\python.exe .\evaluate_drive.py
```

评估使用训练集编号 31–40 的 10 张照片作为验证集，并应用视野遮罩。阈值结果仅代表这组验证图，不等于官方测试成绩。

### 预测一张 DRIVE 图片

```powershell
.\.venv\Scripts\python.exe .\predict_drive.py .\data\DRIVE\test\images\01_test.tif
```

分割图和概率图默认保存在 `outputs/`。当前本机环境使用 Python 3.11.4、PyTorch 2.7.1+cu118、TorchVision 0.22.1+cu118 和 MONAI 1.5.1。项目 `.venv` 复用了本机 CUDA 版 PyTorch。


### 基础 Agent：智桥 DeepSeek 调用本地分割函数

Agent 使用智桥 OpenAI 兼容聊天接口。模型可以选择调用本机的 segment_image 函数；U-Net 在本机读取 DRIVE 图片并写出分割图。图片本身不会发给智桥，API 只收到文字请求和简短的运行结果。

本项目的默认 Base URL 是 https://zhiqiao.ai/v1，默认模型 ID 是 deepseek-v4.1-flash。若智桥控制台显示不同的接口地址，请设置 ZHIQIAO_BASE_URL。

确认依赖：
    .\.venv\Scripts\python.exe -m pip install -r .\requirements-agent.txt

在同一个 PowerShell 窗口安全输入 API key。不要把 key 放进代码、GitHub 或聊天：
    $secureKey = Read-Host "输入智桥 API key（输入时不会显示）" -AsSecureString
    $env:ZHIQIAO_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
    Remove-Variable secureKey

启动 Agent：
    .\.venv\Scripts\python.exe .\agent.py .\data\DRIVE\test\images\01_test.tif

Agent 默认使用 deepseek-v4.1-flash，也可以设置 ZHIQIAO_MODEL。一次最多执行一次分割工具，输出写入 outputs/。API 请求会产生智桥账户用量；Agent 仅作学习演示，不提供临床诊断。



### 本地可视化界面

安装界面依赖：
    .\.venv\Scripts\python.exe -m pip install -r .\requirements-ui.txt

启动本机页面：
    .\.venv\Scripts\python.exe -m streamlit run .\app.py

界面支持图片上传、基础输入检查、本机 U-Net 分割和 Agent 对话。图片像素不会发送给智桥；Agent 收到的是基础检查信息与分割结果摘要。普通聊天会使用智桥 API 额度；如果 Agent 调用本地分割，通常会再请求 API 总结结果。本地分割本身不消耗 API 额度。

### 多指标模型评价

在页面打开“模型评价”，点击“运行验证集多指标评价”。评价使用 DRIVE 训练集编号 31–40 的验证图，只统计 FOV 视野内像素，并扫描 0.05 到 0.95 的阈值。页面展示逐图 Dice、IoU、敏感度、精确率、特异度、Accuracy、宏平均/像素汇总、阈值曲线、典型错误叠加图和推理速度。Accuracy 受背景像素占比影响，不能单独作为结论。

报告保存到 `outputs/evaluation_v11/`：
- `per_image_metrics.csv`：逐图、逐阈值指标；
- `threshold_summary.csv`：各阈值的宏平均和 pooled 指标；
- `evaluation_report.json`：数据划分、固定阈值、耗时和错误案例信息；
- `error_*.png`：Dice 最低、中位和最高样本的错误叠加图（绿=预测正确血管，红=误画，蓝=漏画）。

也可以在 PowerShell 主目录运行：
    .\.venv\Scripts\python.exe .\evaluate_drive.py

正式评分固定为 0.35。阈值来自历史验证集，扫描曲线只供观察。单图页面可调整阈值，不改变批量评价。用于选择阈值和权重的验证集不能提供独立测试分数。

### B0 实验复现

保留原版 train.py 供学习。正式实验使用独立入口，默认权重和之前的训练结果均保留。先准备 DRIVE 训练数据和本地 V1.0 权重。汇总脚本另需 scikit-learn。

```powershell
.\.venv\Scripts\python.exe drive_protocol.py
.\.venv\Scripts\python.exe evaluate_drive.py --weights models/baselines/V1.0/best_metric_model_segmentation2d_dict.pth --output-dir outputs/E04
.\.venv\Scripts\python.exe train_baseline.py
# 将 RUN_ID 换成上一步生成的时间戳目录名
.\.venv\Scripts\python.exe baseline_summary.py outputs/E05/RUN_ID
```

编号 21–30 用于训练，31–40 用于验证。按编号配对并记录文件校验值。输入为双三次缩放的 RGB 512×512，除以 255。训练标签采用最近邻插值，训练使用全图 BCE，不做增强。验证时将浮点概率双线性还原到原图尺寸，再按 ≥0.35 二值化，只在 FOV 内逐图评分。

每个种子从零训练 200 轮，批大小 4，Adam 学习率 0.001，权重衰减 0.00005。保存验证集平均 Dice 最高的权重，同分取最早一轮。各次运行分别保存 history.csv、best.pth 和评价报告。比较表中 AP 为逐图平均精度的均值，vessel_band 为真实血管中预测概率落在 [0.35, 0.40) 的比例，先逐图计算再平均。

### V1.1 内部验证记录

| 模型 / 种子 | 保存轮次 | Dice | IoU | 灵敏度 | 精确率 | AP | vessel_band |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1.0 重评 | 未核实 | 0.6684 | 0.5044 | 0.8130 | 0.5694 | 0.6520 | 72.37% |
| B0 / 42 | 199 | 0.6693 | 0.5058 | 0.7999 | 0.5794 | 0.7734 | 1.59% |
| B0 / 123 | 137 | 0.7198 | 0.5650 | 0.7148 | 0.7296 | 0.7708 | 8.20% |
| B0 / 2026 | 194 | 0.6692 | 0.5050 | 0.8180 | 0.5693 | 0.7809 | 1.55% |
| B0 均值 | — | 0.6861 | 0.5253 | 0.7776 | 0.6261 | 0.7750 | 3.78% |

B0 的 Dice 种子间样本标准差为 0.0292。V1.0 的旧版 512×512 评分为 0.6496，同一权重还原至原分辨率后得到 0.6684。历史训练条件未完全核实。后续消融以 B0 的对应种子为对照，保留固定阈值。三次训练共用同一组验证图，结果不能代表独立测试表现。

### B1 消融实验 · 视野内 BCE

B0 对整张图求平均损失，B1 用最近邻插值缩放视野掩膜，只累加掩膜内像素的 BCE，再除以该批次有效像素总数。输入仍是整张 RGB 图。训练图缩放后平均约 68.84% 的像素在视野内。两组均在原尺寸视野内评价，固定阈值 0.35。

先运行上面的 B0 流程，再执行以下命令。B0_ID 与 B1_ID 分别替换为两次运行的时间戳。可去掉 --plot 跳过绘图，绘图需要 matplotlib。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --fov-only
.\.venv\Scripts\python.exe baseline_summary.py outputs/B1/B1_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B1/B1_ID --plot
```

逐图配对结果保存在 B1 目录的 paired.csv。paired.json 记录差值和区间，comparison.png 标出每组最高 Dice 和逐图变化。每张图先平均三个种子的配对差值，然后按图有放回抽样 10,000 次，取 2.5% 和 97.5% 分位数。区间只反映这组验证图上的抽样波动，未涵盖重复选取权重造成的偏差。

| 种子 | B0 Dice | B1 Dice | B1 − B0 |
|---|---:|---:|---:|
| 42 | 0.6693 | 0.7089 | +0.0396 |
| 123 | 0.7198 | 0.7120 | −0.0077 |
| 2026 | 0.6692 | 0.7017 | +0.0325 |
| 平均 | 0.6861 | 0.7075 | +0.0214 |

逐图平均后 10 张中有 9 张改善，34 号下降 0.0039。平均 Dice 差值的配对 Bootstrap 95% 区间为 [+0.0135, +0.0288]。B1 种子间 Dice 样本标准差为 0.0053。AP 从 0.7750 增至 0.7803，精确率从 62.61% 增至 68.77%，灵敏度从 77.76% 降至 73.43%。每图平均误检减少约 4519 个像素，漏检增加约 1250 个像素。灵敏度下降超过预定的 2 个百分点，暂不替换默认权重。后续几何增强仍单独与 B0 对照。

### B2 消融实验 · 水平翻转与随机旋转

训练时对每张图独立抽取水平翻转（概率 50%）和旋转角度（均匀分布，−15° 至 +15°）。两个变换合并成一个采样网格，图像使用双线性插值，血管标注使用最近邻插值，越界位置填零。增强随机数种子为训练种子加 10000，与样本顺序分开。验证时使用原图。B2 保留 B0 的全图 BCE，不能与 B1 的 `--fov-only` 同时启用。

按 B0 流程准备数据后运行以下命令，分别将 B0_ID 和 B2_ID 换成对应目录名。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --geometry
.\.venv\Scripts\python.exe baseline_summary.py outputs/B2/B2_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B2/B2_ID --plot
```

| 种子 | B0 Dice | B2 Dice | B2 − B0 |
|---|---:|---:|---:|
| 42 | 0.6693 | 0.7005 | +0.0311 |
| 123 | 0.7198 | 0.7691 | +0.0494 |
| 2026 | 0.6692 | 0.7047 | +0.0355 |
| 平均 | 0.6861 | 0.7248 | +0.0387 |

三个种子均在第 198 轮取得各自最高验证 Dice。逐图平均后 10 张均改善，Dice 差值的逐图配对 Bootstrap 95% 区间为 [+0.0309, +0.0452]。每图平均少误检 1075 个像素、少漏检 1374 个像素。灵敏度从 77.76% 升至 82.73%，精确率从 62.61% 升至 65.54%，AP 从 0.7750 升至 0.8302。

B2 的 Dice 种子间样本标准差从 0.0292 增至 0.0385。三次最佳轮次都接近训练上限，尚不能确认收敛。该结果来自参与选权重的 10 张验证图，只支持将几何增强组合列入下一阶段候选，无法分离翻转与旋转各自的贡献。

### B3 消融实验 · 亮度与对比度

以 B0 的全图 BCE 为对照，关闭几何增强和 FOV 损失。每次读取训练图时有 50% 的概率同时调整对比度和亮度。先围绕各通道的空间均值调整对比度，再乘亮度系数，最后裁剪到 [0, 1]。两个系数分别从 [0.9, 1.1] 均匀独立抽取，同一张图的 RGB 三通道共用系数。增强随机数种子为训练种子加 10000。金标与验证图保持原样。

按 B0 流程准备数据后运行以下命令，分别将 B0_ID 和 B3_ID 换成对应目录名。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --lighting
.\.venv\Scripts\python.exe baseline_summary.py outputs/B3/B3_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B3/B3_ID --plot
```

| 种子 | B0 Dice | B3 Dice | B3 − B0 |
|---|---:|---:|---:|
| 42 | 0.6693 | 0.6593 | −0.0100 |
| 123 | 0.7198 | 0.7232 | +0.0034 |
| 2026 | 0.6692 | 0.6686 | −0.0006 |
| 平均 | 0.6861 | 0.6837 | −0.0024 |

固定阈值 0.35 下，B3 的 Dice 种子间样本标准差为 0.0345。三个种子先逐图取平均，10 张验证图中仅 35 和 37 号改善。逐图配对 Bootstrap 95% 区间为 [−0.00413, −0.00067]，只描述这组图像上的差值波动。每张图平均增加约 209 个误检像素和 42 个漏检像素。灵敏度从 77.76% 降至 77.62%，精确率从 62.61% 降至 62.45%，AP 从 0.77501 变为 0.77475。

该增强组合未达到预设提升标准，暂不纳入默认训练。实验未单独考察亮度或对比度，也未评价外部设备或异常曝光下的泛化能力。

### B4 消融实验 · BCE 与 Soft Dice 等权组合

B4 仅替换 B0 的训练损失。全图 BCE 直接使用 logits，Soft Dice 使用 sigmoid 后的连续概率。对每张图按下式计算重合损失，再在批内取均值。平滑项为 1e-6。

```text
L_dice = 1 - (2 Σ(p × y) + 1e-6) / (Σp + Σy + 1e-6)
L_train = 0.5 × BCE + 0.5 × mean(L_dice)
```

训练不做数据增强。验证仍在原尺寸 FOV 内按固定阈值 0.35 计算逐图 Dice，以验证均值最高的最早轮次保存权重。history.csv 分列记录 train_bce、train_soft_dice_loss、train_combined_loss 和 validation_macro_dice。跨方案比较使用验证指标，训练总损失的量纲随配方变化。

按 B0 流程准备数据后执行以下命令，分别将 B0_ID 和 B4_ID 替换为对应目录名。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --bce-dice
.\.venv\Scripts\python.exe baseline_summary.py outputs/B4/B4_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B4/B4_ID --plot
```

| 种子 | 保存轮次 | B0 Dice | B4 Dice | B4 − B0 |
|---|---:|---:|---:|---:|
| 42 | 192 | 0.66934 | 0.66486 | −0.00449 |
| 123 | 172 | 0.71975 | 0.72408 | +0.00433 |
| 2026 | 198 | 0.66917 | 0.66942 | +0.00025 |
| 平均 | — | 0.68609 | 0.68612 | +0.00003 |

B4 的 Dice 种子间样本标准差为 0.03295。先对同一图的三个种子取平均，10 张中有 4 张 Dice 提高。按图配对重复抽样 10,000 次，平均 Dice 差值的 95% 区间为 [−0.00261, +0.00363]。AP 从 0.77501 变为 0.77698。

灵敏度从 77.76% 升至 79.39%，精确率从 62.61% 降至 61.41%。10 张图的灵敏度均提高，除 34 号外其余 9 张图精确率下降。每图平均少漏检约 462 个血管像素，多误检约 852 个背景像素。该配方未达到预设的 Dice 提升 0.010 标准，保留为对照结果。验证图参与权重选择，结论仅适用于本次内部验证。

### B5 消融实验 · Tversky Loss

B5 将 B0 的全图 BCE 替换为逐图 Tversky Loss。训练时 p 为 sigmoid 输出，y 为二值金标，逐图求和后在批内平均损失。误检项的权重为 0.6，漏检项为 0.4。

```text
TP = Σ(p × y)
FP = Σ(p × (1 − y))
FN = Σ((1 − p) × y)
L = 1 − (TP + 1e−6) / (TP + 0.6 × FP + 0.4 × FN + 1e−6)
```

沿用 B0 的数据划分、网络、优化器、随机种子和 200 轮预算，关闭数据增强。验证时将浮点概率还原到原图尺寸，在 FOV 内按 0.35 评分。以下命令中的 B0_ID 和 B5_ID 分别替换为对应目录名。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --tversky
.\.venv\Scripts\python.exe baseline_summary.py outputs/B5/B5_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B5/B5_ID --plot
```

| 种子 | 保存轮次 | B0 Dice | B5 Dice | B5 − B0 |
|---|---:|---:|---:|---:|
| 42 | 200 | 0.66934 | 0.65153 | −0.01781 |
| 123 | 199 | 0.71975 | 0.65591 | −0.06384 |
| 2026 | 200 | 0.66917 | 0.63931 | −0.02986 |
| 平均 | — | 0.68609 | 0.64892 | −0.03717 |

B5 的 Dice 种子间样本标准差为 0.00860。逐图先平均三个种子，10 张验证图的 Dice 均下降。按图配对重复抽样 10,000 次，平均差值的 95% 区间为 [−0.04496, −0.02797]。该区间仅描述当前验证图的抽样波动。

精确率从 62.61% 降至 53.90%，灵敏度从 77.76% 升至 82.26%。每图平均多误检约 5933 个背景像素，少漏检约 1266 个血管像素。AP 从 0.7750 降至 0.6805。当前设置未实现减少误检的目标。三组的最优轮次均在预算末尾，尚不能确认收敛。B0 与 B5 同时改变了损失形式和误检、漏检的相对惩罚，无法单独归因于权重比例。保留原默认权重。

### B6 消融实验 · 余弦退火学习率

本次检验在相同的 200 轮预算内，逐步缩小 Adam 的更新步长能否提高验证集 Dice。B0 的学习率恒为 0.001。B6 采用 CosineAnnealingLR，无预热、无重启，每轮完成后更新下一轮学习率。第 1 轮使用 0.001，第 200 轮使用 0.00001，两者之间共 199 次调度。

沿用 B0 的全图 BCE、U-Net、批大小 4、权重衰减 0.00005 和相同种子，不使用数据增强。DRIVE 21–30 用于训练，31–40 用于验证。在原图尺寸的 FOV 内按固定阈值 0.35 计算逐图 Dice，取均值最高的最早轮次保存。两组使用相同验证集选权重和报告结果，不能据此推断独立测试表现。

以下命令中的 B0_ID 和 B6_ID 替换为各自的运行目录名。对比脚本会核对配置和每一轮实际记录的学习率。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --cosine
.\.venv\Scripts\python.exe baseline_summary.py outputs/B6/B6_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B6/B6_ID --plot
```

| 种子 | B6 保存轮次 | B0 Dice | B6 Dice | B6 − B0 | B6 预测血管占比 |
|---|---:|---:|---:|---:|---:|
| 42 | 200 | 0.66934 | 0.28681 | −0.38253 | 69.37% |
| 123 | 107 | 0.71975 | 0.68452 | −0.03524 | 15.80% |
| 2026 | 200 | 0.66917 | 0.22137 | −0.44780 | 99.04% |
| 平均 | — | 0.68609 | 0.39757 | −0.28852 | 61.40% |

B6 的 Dice 种子间样本标准差为 0.25065。逐图先平均三个种子，10 张验证图的 Dice 均下降。按图配对重采样 10,000 次，平均差值的 95% 区间为 [−0.30926, −0.25718]，仅反映这批图像的抽样波动，未涵盖随机初始化的不确定性。

平均精确率从 62.61% 降至 30.14%，灵敏度从 77.76% 升至 91.04%。金标平均血管占比为 12.38%，种子 2026 却把约 99% 的视野判为血管。AP 从 0.7750 降至 0.7322，降幅比固定阈值下的 Dice 小。提示需区分像素排序能力和固定阈值下的误检。

三个种子的首轮训练 BCE 和验证 Dice 与 B0 分别一致。末轮训练 BCE 按表中种子顺序分别为 0.429、0.288、0.522，均高于 B0 的 0.185、0.133、0.210。学习率可能在模型充分拟合前就已过低，需另做延迟衰减实验验证。本轮保留原默认权重，不调整阈值。

### B7 消融实验 · 延迟余弦衰减

检验在 200 轮预算内，保留较长的固定学习率阶段、再缩小更新步长，能否超过 B0。第 1–150 轮使用 0.001，第 150 轮训练结束后首次调度。第 151–200 轮按余弦曲线衰减，第 175 轮为 0.00055，第 200 轮为 0.0001。

沿用 B0 的全图 BCE、U-Net、Adam、批大小 4、权重衰减 0.00005、无增强、训练图 21–30 和验证图 31–40。按原图尺寸在 FOV 内以固定阈值 0.35 计算逐图 Dice，保存验证均值最高的最早轮次。B0 为主对照，B6 为辅助对照。相较 B6，B7 同时改变了衰减起点和最低学习率，无法分别确定两者的贡献。

将 B0_ID 和 B7_ID 替换为运行目录名。对比脚本核对了全部 600 条学习率记录，三个种子在前 150 轮的训练 BCE 和验证 Dice 均逐轮复现 B0。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --delayed-cosine
.\.venv\Scripts\python.exe baseline_summary.py outputs/B7/B7_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B7/B7_ID --plot
```

| 种子 | B0 Dice | B6 Dice | B7 Dice | B7 保存轮次 | B7 − B0 |
|---|---:|---:|---:|---:|---:|
| 42 | 0.66934 | 0.28681 | 0.64719 | 175 | −0.02216 |
| 123 | 0.71975 | 0.68452 | 0.71975 | 137 | 0.00000 |
| 2026 | 0.66917 | 0.22137 | 0.64621 | 185 | −0.02296 |
| 平均 | 0.68609 | 0.39757 | 0.67105 | — | −0.01504 |

B7 的 Dice 种子间样本标准差为 0.04218。种子 123 的最佳轮次早于衰减，持平不能归功于调度。作为补充，直接比较第 200 轮时，三个种子的 B7 Dice 均低于 B0，均值分别为 0.66192 和 0.67279。

按最佳轮次评估，B7 相比 B0 平均每图少漏检约 201 个血管像素，多误检约 1987 个背景像素。灵敏度从 77.76% 升至 78.46%，精确率从 62.61% 降至 60.15%，AP 从 0.77501 降至 0.77104。种子 2026 的预测血管占比从 B6 的 99.04% 回落到 B7 的 19.12%。

逐图先平均三个种子，10 张验证图的 Dice 均低于 B0。按图配对重采样 10,000 次，平均差值的 95% 区间为 [−0.01691, −0.01321]。该区间仅反映当前验证图的抽样波动，未涵盖随机初始化和选取最佳轮次的不确定性。B7 改善了 B6 的过度预测，未超过固定学习率基线。保留原默认权重与阈值。

### B8 消融实验 · 提高输入分辨率

DRIVE 原图为 565 × 584。B0 将图像缩小至 512 × 512，B8 改用 592 × 592。592 是不小于原图长边且能被 16 整除的最小边长，适配 U-Net 的四次下采样。输入像素数增加约 33.7%。插值不会产生新的拍摄细节，本实验检验的是整个缩放流程对分割的影响。

保持全图 BCE、Adam、固定学习率 0.001、权重衰减 0.00005、批大小 4、200 轮、无增强和种子 42、123、2026。训练图 21–30 采用双三次插值，训练金标采用最近邻插值。验证图 31–40 的浮点概率图双线性还原至原尺寸，按固定阈值 0.35 在 FOV 内评分。保存验证集逐图平均 Dice 最高的最早轮次。

将 B0_ID 和 B8_ID 替换为运行目录名。可选的 `--thin` 需要 SciPy 和 scikit-image，会读取两组的最佳权重并输出 `thin_centerlines.csv`。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --high-res
.\.venv\Scripts\python.exe baseline_summary.py outputs/B8/B8_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B8/B8_ID --plot --thin
```

| 种子 | B8 保存轮次 | B0 Dice | B8 Dice | B8 − B0 |
|---|---:|---:|---:|---:|
| 42 | 197 | 0.66934 | 0.68528 | +0.01593 |
| 123 | 133 | 0.71975 | 0.73831 | +0.01856 |
| 2026 | 196 | 0.66917 | 0.68826 | +0.01908 |
| 平均 | — | 0.68609 | 0.70395 | +0.01786 |

B8 的 Dice 种子间样本标准差为 0.02979。逐图先平均三个种子，10 张验证图的 Dice 均提高。按图配对重采样 10,000 次，平均差值的 95% 区间为 [+0.01571, +0.02015]。该区间仅反映当前验证图的抽样波动，未包含初始化和选取最佳轮次的不确定性。验证集也用于选权重，结果不能代替独立测试。

精确率从 62.61% 升至 64.57%，灵敏度从 77.76% 升至 78.76%，AP 从 0.77501 升至 0.78999。平均每图少误检约 1194 个背景像素、少漏检约 276 个血管像素。两批评估记录的平均单图推理耗时从 6.09 ms 增至 7.91 ms，未做同场交替测速，仅供参考。

为探索细分支漏检，在原尺寸人工金标上提取骨架，选取视野内距最近背景像素不超过 2 像素的骨架点，计算其中被预测为血管的比例。该比例从 57.33% 升至 59.44%，按种子平均后 9/10 张图有提升。种子 2026 从 62.03% 降至 61.74%，说明收益存在波动。该指标是细血管覆盖的近似，不能证明分支连通性改善。保留 B8 供后续组合实验使用，应用默认权重和输入尺寸不变。

### B9 消融实验 · Attention U-Net

检验空间注意力门能否减少背景误检，同时保留细分支。先构建 B0 的 MONAI 残差 U-Net，再将四处直接拼接改为带加性空间注意力门的跳跃连接。对三个种子逐一核对，共有参数的初始化与 B0 一致。参数量从 1,625,420 增至 1,655,736（+1.87%）。

每层将编码特征 x 和同尺寸深层特征 g 分别通过 1 × 1 卷积映射至编码通道数的一半，相加并经 ReLU 激活，再用 1 × 1 卷积和 sigmoid 产生单通道空间权重 α。将 α × x 和 g 沿通道拼接送入解码器。α 控制特征传递强度，最终的血管概率仍由网络输出层计算。

输入回到 B0 的 512 × 512。保持全图 BCE、无增强、Adam、固定学习率 0.001、权重衰减 0.00005、批大小 4、200 轮、训练图 21–30 和验证图 31–40。概率图还原至原尺寸后在 FOV 内按固定阈值 0.35 评分，保存逐图平均 Dice 最高的最早轮次。

将 B0_ID 和 B9_ID 替换为对应运行目录名。可选的 `--thin` 沿用 B8 的细血管中心线定义，需要 SciPy 和 scikit-image。单独评估 B9 权重时也需给 `evaluate_drive.py` 传入 `--attention`。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --attention
.\.venv\Scripts\python.exe baseline_summary.py outputs/B9/B9_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B9/B9_ID --plot --thin
```

| 种子 | B9 保存轮次 | B0 Dice | B9 Dice | B9 − B0 |
|---|---:|---:|---:|---:|
| 42 | 192 | 0.66934 | 0.65067 | −0.01867 |
| 123 | 173 | 0.71975 | 0.73507 | +0.01531 |
| 2026 | 199 | 0.66917 | 0.66568 | −0.00350 |
| 平均 | — | 0.68609 | 0.68381 | −0.00228 |

三组最佳权重中的四个门控打分卷积权重均已更新。Dice 的种子间样本标准差从 0.02915 增至 0.04502。先对三个种子取平均，10 张验证图中有 7 张 Dice 提高，但 34 号图三个种子均下降，平均多误检 4140 个像素、多漏检约 498 个像素，Dice 下降 0.03550。保留全部图像。按图配对重采样 10,000 次，平均差值的 95% 区间为 [−0.01044, +0.00328]，跨过零。该区间仅描述这批图像的抽样波动，未计入随机初始化和选取最佳轮次的不确定性。

在固定阈值 0.35 下，平均每图多误检约 562 个背景像素，少漏检约 11 个血管像素。细血管中心线召回率从 57.33% 降至 56.88%，仅 2/10 张图提高。AP 从 0.77501 升至 0.78150。两次评估记录的平均单图推理耗时从 6.09 ms 增至 7.04 ms，仅供参考。本轮未观察到稳定的 Dice 提升或预期的误检减少。验证集同时用于选权重和报告结果，不能据此推断独立测试表现。应用默认模型保持不变。

### B10 消融实验 · 多尺度特征融合

检验扩大浅层特征的观察范围能否减少细分支漏检和中心线断裂。仅在 B0 的最高分辨率跳跃连接（256 × 256，16 通道）加入三个并行的 3 × 3 卷积分支。膨胀率为 1、2、3，对应特征图上 3 × 3、5 × 5、7 × 7 的采样跨度。每支输出 8 通道，经 ReLU 后拼接，再用 1 × 1 卷积融合为 16 通道，加回原跳跃特征。融合卷积权重从零开始。参数量从 1,625,420 增至 1,629,284（+0.24%）。三个种子下共有参数相同，训练前用相同随机输入核对输出一致。

输入 512 × 512，无注意力门和数据增强。沿用 B0 全图 BCE、Adam、固定学习率 0.001、权重衰减 0.00005、批大小 4、200 轮、训练图 21–30 和验证图 31–40。在原尺寸 FOV 内按固定阈值 0.35 评分，保存逐图平均 Dice 最高的最早轮次。

将 B0_ID 和 B10_ID 替换为对应运行目录名。单独评估 B10 权重时给 `evaluate_drive.py` 传入 `--multiscale`。可选的 `--thin` 需要 SciPy 和 scikit-image。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --multiscale
.\.venv\Scripts\python.exe baseline_summary.py outputs/B10/B10_ID
.\.venv\Scripts\python.exe compare_fov.py outputs/E05/B0_ID outputs/B10/B10_ID --plot --thin
```

| 种子 | B10 保存轮次 | B0 Dice | B10 Dice | B10 − B0 |
|---|---:|---:|---:|---:|
| 42 | 197 | 0.66934 | 0.65937 | −0.00997 |
| 123 | 171 | 0.71975 | 0.72083 | +0.00108 |
| 2026 | 199 | 0.66917 | 0.66545 | −0.00372 |
| 平均 | — | 0.68609 | 0.68188 | −0.00421 |

三组最佳权重的三个分支及融合卷积均已更新。B10 的 Dice 种子间样本标准差为 0.03386。逐图先平均三个种子，仅 1/10 张图 Dice 提高，34 号图下降最多（−0.02305）。按图配对重采样 10,000 次，平均差值的 95% 区间为 [−0.00878, −0.00118]，仅描述这批图的抽样波动，未涵盖初始化和选取最佳轮次的不确定性。验证集同时用于选权重，结果不能代替独立测试。

平均每图多误检约 138 个背景像素，多漏检约 192 个血管像素。AP 从 0.77501 降至 0.77293。两次评估记录的平均单图推理耗时从 6.09 ms 增至 8.54 ms，仅供参考。

沿用 B8 的原尺寸人工金标骨架，在 FOV 内按距最近背景像素的距离划分细（≤ 2 像素）和较粗（> 2 像素）中心线点。细中心线召回率从 57.33% 降至 56.62%，较粗中心线召回率从 96.88% 降至 96.42%。另用八邻域统计被预测覆盖的骨架连通块数，减去至少被命中一次的金标骨架连通块数，按每千个金标骨架点归一化。该额外片段数从 22.61 降至 21.51。整段漏检也可能减少片段数，结合覆盖率下降，无法确认连通性改善。本轮不采用 B10，应用默认权重与阈值不变。

### B11 组合实验 · 几何增强 × 输入分辨率

本轮从头训练 B11，复用已完成的 B0、B2、B8 作为 2 × 2 对照。主比较 B11 − B2 检验已有几何增强时提高分辨率的增益。B11 − B8 衡量高分辨率下加入增强的变化。交互项为 (B11 − B2) − (B8 − B0)，用于判断两种设置下分辨率带来的 Dice 增益是否不同。

B11 使用 592 × 592 输入，每张训练图以 50% 概率水平翻转，并在 ±15° 内随机旋转。图像和金标共享采样网格，分别使用双线性与最近邻插值，越界填零。验证集不做增强。四组均使用原始残差 U-Net、全图 BCE、Adam、学习率 0.001、权重衰减 0.00005、批大小 4，每个种子训练 200 轮。DRIVE 21–30 用于训练，31–40 用于验证。在原图尺寸的 FOV 内按固定阈值 0.35 评分，保留逐图平均 Dice 最高的最早轮次。

以下目录中的 ID 替换为对应运行目录名。`--thin` 使用 SciPy 和 scikit-image 对四组权重计算 B10 中定义的中心线指标。

```powershell
.\.venv\Scripts\python.exe train_baseline.py --geometry-high-res
.\.venv\Scripts\python.exe baseline_summary.py outputs/B11/B11_ID
.\.venv\Scripts\python.exe compare_combination.py outputs/E05/B0_ID outputs/B2/B2_ID outputs/B8/B8_ID outputs/B11/B11_ID --plot --thin
```

| 种子 | B0 原始 | B2 增强 | B8 高分辨率 | B11 组合 | B11 保存轮次 | B11 − B2 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0.66934 | 0.70046 | 0.68528 | 0.72331 | 199 | +0.02284 |
| 123 | 0.71975 | 0.76913 | 0.73831 | 0.77569 | 180 | +0.00656 |
| 2026 | 0.66917 | 0.70469 | 0.68826 | 0.71241 | 193 | +0.00772 |
| 平均 Dice | 0.68609 | 0.72476 | 0.70395 | 0.73713 | — | +0.01237 |

B11 的 Dice 种子间样本标准差为 0.03383。B11 相对 B0 提高 0.05104，相对 B8 提高 0.03319。无增强时提高分辨率带来 0.01786 增益，有增强时为 0.01237。交互项为 −0.00548，组合优于任一单项，收益低于两项单独增益之和。

逐图先平均三个种子，B11 在 9/10 张图上超过 B2，34 号图下降 0.00094。按图配对重采样 10,000 次，B11 − B2 的 95% 区间为 [+0.00881, +0.01524]。区间仅描述当前图像抽样波动，未涵盖初始化、选权重及反复比较方案的不确定性。此处为内部验证结果。

相对 B2，B11 平均每图少误检约 1197 个背景像素，多漏检约 64 个血管像素。精确率从 65.54% 升至 67.48%，灵敏度从 82.73% 降至 82.52%。细中心线召回率从 66.86% 升至 67.04%，较粗中心线召回率从 96.88% 降至 96.84%，每千点额外片段从 17.85 增至 18.24。主要收益在减少误检，连通性未见改善。两批记录的平均单图推理耗时为 6.13 ms 和 8.01 ms，仅供参考。B11 作为后续验证候选，软件默认权重、输入尺寸和阈值保持不变。

### B12 · B2 与 B11 配对五折交叉验证

检验几何增强条件下，输入从 512 × 512 提高到 592 × 592 的收益能否在不同数据划分上重复。使用 DRIVE 中 21–40 号的 20 张带标注图，按图像编号用 NumPy 随机种子 42 打乱后均分为五折。三个训练种子共享同一组划分，各折各模型均从头训练。每折只在 16 张训练图上做几何增强，另外 4 张只用于最后评价，任何一张图都只在其留出折参与评分。

沿用 B11 的网络、全图 BCE、Adam、批大小 4 和增强设置。每个模型固定用第 200 轮权重，不通过外折评分选轮次。概率图还原至原图尺寸后，在 FOV 内按 0.35 评分。每张图先平均 42、123、2026 三个训练种子的指标，再对图像等权平均。这里没有平均概率图或做模型集成。

复现时先运行训练命令，将 B12_ID 替换为输出目录名。评估依赖 SciPy、scikit-image、scikit-learn 和 Matplotlib。

```powershell
.\.venv\Scripts\python.exe train_cv.py
.\.venv\Scripts\python.exe evaluate_cv.py outputs/B12/B12_ID
```

如训练中断，可用 `train_cv.py --resume outputs/B12/B12_ID` 跳过已写入最终权重的模型，未完成的模型从头训练。评估会核对划分、训练记录和预测配对，输出 `oof.csv`（逐图逐种子）、`images.csv`、`folds.csv`、`seeds.csv`、`fold_seed.csv`、`summary.json` 和 `comparison.png`。

| 折 | 留出图编号 | B2 Dice | B11 Dice | B11 − B2 |
|---|---|---:|---:|---:|
| 1 | 28、30、35、36 | 0.77870 | 0.79059 | +0.01188 |
| 2 | 27、31、33、40 | 0.75376 | 0.76820 | +0.01444 |
| 3 | 21、24、26、37 | 0.78508 | 0.78640 | +0.00132 |
| 4 | 23、25、32、39 | 0.73551 | 0.73855 | +0.00305 |
| 5 | 22、29、34、38 | 0.70920 | 0.72049 | +0.01130 |
| 平均 | 全部 20 张 | 0.75245 | 0.76084 | +0.00840 |

完成 30 个模型共 6000 轮，取得 120 条留出预测。B2 和 B11 的折间样本标准差分别为 0.03128 和 0.03048。种子 42、123、2026 的平均 Dice 增益分别为 0.01228、0.00857、0.00434。15 个折与种子组合中 13 个提高，下降的两组为种子 2026 的第 3 和第 4 折。按图平均后 18/20 张提高，25 号下降 0.00197，26 号下降 0.00802。

B11 相比 B2，平均每图少误检约 346 个背景像素，少漏检约 233 个血管像素。精确率从 70.70% 升至 71.36%，灵敏度从 82.21% 升至 83.03%，AP 从 0.84633 升至 0.85444。按 B10 定义的细中心线召回率从 65.77% 升至 68.21%，较粗中心线召回率从 98.02% 变为 97.99%，每千点额外片段从 16.49 增至 16.65。覆盖率提高，连通性未见改善。

本次内部验证支持优先保留 B11。图像此前已参与方案探索，折间训练集重叠，不能把 120 条预测视作独立样本。每折训练图数及权重选择规则与 B11 单次划分不同，请用本表中的配对差值判断分辨率增益。未使用 DRIVE 测试集，未替换应用默认模型。

### 人工金标对比

在页面左侧上传同一张原图和人工血管金标，先运行 U-Net，再到“金标对比”页点击“计算 Dice 并生成差异图”。原图、AI 二值预测、人工二值标注和差异叠加会同屏显示：绿色是 TP，红色是 FP/误检，蓝色是 FN/漏检。程序要求金标与原图尺寸完全一致，不会静默缩放或裁剪；还需要人工确认来源、方向和裁剪范围相同。若预测有对应 DRIVE FOV 遮罩，指标只在视野内计算。

页面计算 TP、FP、FN、TN、Dice、IoU、敏感度、精确率和特异度。点击“让 Agent 解释这组差异”会把这些数字和阈值发给智桥 API；图像、预测图和金标像素不会发送。Agent 会解释可能的误检/漏检原因，并把解释加入对话记录。该按钮会消耗 API 额度。

最近一次对比文件写入 `outputs/comparison/`。本地演示可以用验证集配对文件：`data/DRIVE/training/images/31_training.tif` 与 `data/DRIVE/training/1st_manual/31_manual1.gif`。只可在确认原图与金标编号匹配时使用。
