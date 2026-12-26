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

Start training your algorithm by executing the following:
```bash
python train.py
```

## Pre-trained weights

Pre-trained weights are available in this repository under the name `best_metric_model_segmentation2d_dict.pth`.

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

评估使用训练集最后 10 张照片作为验证集，并应用视野遮罩。阈值结果仅代表这组验证图，不等于官方测试成绩。

### 预测一张 DRIVE 图片

```powershell
.\.venv\Scripts\python.exe .\predict_drive.py .\data\DRIVE\test\images\01_test.tif
```

分割图和概率图默认保存在 `outputs/`。当前本机环境使用 Python 3.11.4、PyTorch 2.7.1+cu118、TorchVision 0.22.1+cu118 和 MONAI 1.5.1。项目 `.venv` 复用了本机 CUDA 版 PyTorch。


### Agent：云端云端 DeepSeek DeepSeek 与本地 Qwen 两种模式

Agent 可以选择调用本机的 segment_image 函数；U-Net 在本机读取 DRIVE 图片并写出分割图。图片本身不会发送给模型服务，只发送文字请求和简短的运行结果。

#### 模式一：云端 DeepSeek DeepSeek（默认）

默认 Base URL 是 https://zhiqiao.ai/v1，默认模型 ID 是 deepseek-v4.1-flash。若云端 DeepSeek控制台显示不同的接口地址，请设置 ZHIQIAO_BASE_URL。

确认依赖：
    .\.venv\Scripts\python.exe -m pip install -r .\requirements-agent.txt

在同一个 PowerShell 窗口安全输入 API key。不要把 key 放进代码、GitHub 或聊天：
    $secureKey = Read-Host "输入云端 DeepSeek API key（输入时不会显示）" -AsSecureString
    $env:ZHIQIAO_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
    Remove-Variable secureKey

启动 Agent：
    .\.venv\Scripts\python.exe .\agent.py .\data\DRIVE\test\images\01_test.tif

默认使用 deepseek-v4.1-flash，也可以设置 ZHIQIAO_MODEL。一次最多执行一次分割工具，输出写入 outputs/。API 请求会产生云端 DeepSeek账户用量；Agent 仅作学习演示，不提供临床诊断。

#### 模式二：本地 Qwen3 1.7B（无需云端 DeepSeek API key）

项目提供 `start_local_qwen.ps1`，通过 llama.cpp 在本机启动 Qwen3 1.7B 的 OpenAI 兼容服务。模型文件和运行器放在 `models/` 下，已被 `.gitignore` 排除，不会上传到 GitHub。

准备本地文件：
- `models/llama.cpp/llama-server.exe`：llama.cpp 运行器；
- `models/qwen3/Qwen3-1.7B-Q4_K_M.gguf`：Qwen3 1.7B 量化模型。

在项目主目录启动本地模型服务：
    .\start_local_qwen.ps1

脚本会在 `http://127.0.0.1:8081` 启动服务，使用 CPU 推理，上下文长度为 2048。保持该窗口运行，在另一个 PowerShell 窗口设置本地接口并启动 Agent：
    $env:ZHIQIAO_BASE_URL = "http://127.0.0.1:8081/v1"
    $env:ZHIQIAO_API_KEY = "local-no-key"
    $env:ZHIQIAO_MODEL = "qwen3-1.7b"
    .\.venv\Scripts\python.exe .\agent.py .\data\DRIVE\test\images\01_test.tif

本地模式不消耗云端 DeepSeek API 额度，也不需要联网调用模型；分割仍由本机 U-Net 完成。Qwen3 1.7B 能力有限，工具调用和回答质量可能不如云端大模型，适合本地学习与离线演示。



### 本地可视化界面

安装界面依赖：
    .\.venv\Scripts\python.exe -m pip install -r .\requirements-ui.txt

启动本机页面：
    .\.venv\Scripts\python.exe -m streamlit run .\app.py

界面支持图片上传、基础输入检查、本机 U-Net 分割和 Agent 对话。图片像素不会发送给云端 DeepSeek；Agent 收到的是基础检查信息与分割结果摘要。普通聊天会使用云端 DeepSeek API 额度；如果 Agent 调用本地分割，通常会再请求 API 总结结果。本地分割本身不消耗 API 额度。

### 多指标模型评价

在页面打开“模型评价”，点击“运行验证集多指标评价”。评价使用 DRIVE 训练集最后 10 张验证图，只统计 FOV 视野内像素，并扫描 0.05 到 0.95 的阈值。页面展示逐图 Dice、IoU、敏感度、精确率、特异度、Accuracy、宏平均/像素汇总、阈值曲线、典型错误叠加图和推理速度。Accuracy 受背景像素占比影响，不能单独作为结论。

报告保存到 `outputs/evaluation/`：
- `per_image_metrics.csv`：逐图、逐阈值指标；
- `threshold_summary.csv`：各阈值的宏平均和 pooled 指标；
- `evaluation_report.json`：数据划分、候选阈值、耗时和错误案例信息；
- `error_*.png`：Dice 最低、中位和最高样本的错误叠加图（绿=预测正确血管，红=误画，蓝=漏画）。

也可以在 PowerShell 主目录运行：
    .\.venv\Scripts\python.exe .\evaluate_drive.py

当前 test 目录只有图片和 FOV 遮罩，没有本地人工血管标注，因此该页面显示的是验证集调参证据，不是独立 test 分数。候选阈值根据验证集 macro Dice 选出，不能将同一验证集上的最佳分数冒充独立测试成绩。所有结果仅用于算法学习，不是临床诊断或临床合格判断。

### 当前基线结果（验证集）

在当前权重、10 张验证图和 FOV 内评价下，阈值 0.30 的 macro Dice 为 0.6131、IoU 为 0.4438、敏感度为 0.8583、精确率为 0.4784、特异度为 0.8683。阈值扫描中，0.35 的 macro Dice 最高，为 0.6496；对应 IoU 0.4832、敏感度 0.8210、精确率 0.5393、特异度 0.9013。它体现了敏感度与精确率之间的取舍，只是验证集候选阈值，不能当独立测试结果或临床结论。

### 人工金标对比

在页面左侧上传同一张原图和人工血管金标，先运行 U-Net，再到“金标对比”页点击“计算 Dice 并生成差异图”。原图、AI 二值预测、人工二值标注和差异叠加会同屏显示：绿色是 TP，红色是 FP/误检，蓝色是 FN/漏检。程序要求金标与原图尺寸完全一致，不会静默缩放或裁剪；还需要人工确认来源、方向和裁剪范围相同。若预测有对应 DRIVE FOV 遮罩，指标只在视野内计算。

页面计算 TP、FP、FN、TN、Dice、IoU、敏感度、精确率和特异度。点击“让 Agent 解释这组差异”会把这些数字和阈值发给云端 DeepSeek API；图像、预测图和金标像素不会发送。Agent 会解释可能的误检/漏检原因，并把解释加入对话记录。该按钮会消耗 API 额度。

最近一次对比文件写入 `outputs/comparison/`。本地演示可以用验证集配对文件：`data/DRIVE/training/images/31_training.tif` 与 `data/DRIVE/training/1st_manual/31_manual1.gif`。只可在确认原图与金标编号匹配时使用。
