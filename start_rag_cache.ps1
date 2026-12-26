$ErrorActionPreference = 'Stop'
$server = Join-Path $PSScriptRoot 'models\redis\redis-server.exe'
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    throw 'Optional Redis binary missing. See docs/B16.md. Search works without Redis.'
}

# Empty save schedule under Windows PowerShell 5.1. No log of prompts or answers.
$saveSchedule = if ($PSVersionTable.PSVersion -lt [version]'7.3' -or $PSNativeCommandArgumentPassing -eq 'Legacy') {
    '""'
} else {
    ''
}
& $server --bind 127.0.0.1 --port 6381 --protected-mode yes --save $saveSchedule --appendonly no --maxmemory 32mb --maxmemory-policy allkeys-lru
