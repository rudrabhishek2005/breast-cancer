# OncoBench AI - Setup from Scratch & Launch Script for PowerShell
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "          OncoBench AI - Setup from Scratch & Launch" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[1/4] Installing Python Backend Dependencies..." -ForegroundColor Green
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Failed to install Python dependencies. Please verify Python is installed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[2/4] Installing Frontend NPM Dependencies..." -ForegroundColor Green
Set-Location frontend
npm install
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Failed to install npm dependencies. Please verify Node.js is installed." -ForegroundColor Red
    Set-Location ..
    exit 1
}

Write-Host ""
Write-Host "[3/4] Building Frontend Production Bundle..." -ForegroundColor Green
npm run build
Set-Location ..

Write-Host ""
Write-Host "[4/4] Launching Servers in Separate Windows..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location frontend; npm run dev"

Write-Host ""
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "Project is running!" -ForegroundColor Green
Write-Host "- Web Dashboard:  http://localhost:5176" -ForegroundColor White
Write-Host "- Production App: http://127.0.0.1:8001" -ForegroundColor White
Write-Host "- Swagger API:    http://127.0.0.1:8001/docs" -ForegroundColor White
Write-Host "=====================================================================" -ForegroundColor Cyan
