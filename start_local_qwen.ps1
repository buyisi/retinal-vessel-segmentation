$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$serverPath = Join-Path $projectRoot 'models\llama.cpp\llama-server.exe'
$modelPath = Join-Path $projectRoot 'models\qwen3\Qwen3-1.7B-Q4_K_M.gguf'

if (-not (Test-Path -LiteralPath $serverPath)) {
    throw "找不到本地运行器：$serverPath"
}
if (-not (Test-Path -LiteralPath $modelPath)) {
    throw "找不到 Qwen 模型文件：$modelPath"
}

Write-Host '正在启动本地 Qwen3 1.7B。服务地址：http://127.0.0.1:8081' -ForegroundColor Cyan
Write-Host '本步骤使用 CPU。要停止服务，请在此窗口按 Ctrl+C。' -ForegroundColor DarkGray

& $serverPath --model $modelPath --host 127.0.0.1 --port 8081 --ctx-size 4096 --parallel 1 --reasoning off --n-gpu-layers 0