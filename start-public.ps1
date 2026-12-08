# campus-rag 公网演示启动脚本
#
# 一条命令同时启动本地服务 + 公网隧道，得到一个 https 地址。
# 不需要服务器、不需要绑卡、不需要下载任何工具（用 Windows 自带的 ssh）。
#
# 用法（在 campus-rag 目录下）：
#   powershell -ExecutionPolicy Bypass -File start-public.ps1
#
# 保持窗口开着——关闭窗口即断开，公网地址失效。

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$port = 8000

Write-Host ""
Write-Host "===== campus-rag public demo =====" -ForegroundColor Cyan
Write-Host ""

# ---------- 1. start local service ----------
Write-Host "[1/2] starting local service on port $port ..." -ForegroundColor Yellow

$already = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($already) {
    Write-Host "      port busy, reusing existing service" -ForegroundColor DarkYellow
    $service = $null
} else {
    $service = Start-Process -FilePath 'python' `
        -ArgumentList 'main.py', '--web', '--hybrid' `
        -WorkingDirectory $here `
        -WindowStyle Hidden `
        -PassThru

    $ready = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 500
        if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
            $ready = $true
            break
        }
    }
    if (-not $ready) {
        Write-Host "      service failed to start. run manually: python main.py --web --hybrid" -ForegroundColor Red
        if ($service) { Stop-Process -Id $service.Id -ErrorAction SilentlyContinue }
        Read-Host "press enter to exit"
        exit 1
    }
    Write-Host "      service ready (PID $($service.Id))" -ForegroundColor Green
}

# ---------- 2. open public tunnel ----------
Write-Host "[2/2] opening public tunnel ..." -ForegroundColor Yellow
Write-Host ""
Write-Host "  Look for a line with  https://xxxx.app.lhr.life  below." -ForegroundColor Cyan
Write-Host "  That is your public URL - copy and share it." -ForegroundColor Cyan
Write-Host ""
Write-Host "  Note: the URL changes every restart; free tier bandwidth is limited." -ForegroundColor DarkGray
Write-Host ""

try {
    & ssh -o StrictHostKeyChecking=no `
          -o UserKnownHostsFile=NUL `
          -o ServerAliveInterval=15 `
          -R "80:localhost:$port" `
          nokey@localhost.run
}
finally {
    Write-Host ""
    Write-Host "stopping ..." -ForegroundColor Yellow
    if ($service) { Stop-Process -Id $service.Id -ErrorAction SilentlyContinue }
    Write-Host "stopped. public URL is now invalid." -ForegroundColor Green
}