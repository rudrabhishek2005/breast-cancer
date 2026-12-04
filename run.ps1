# OncoBench AI - PowerShell Startup Script
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "               Starting OncoBench AI Platform" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[1/2] Starting FastAPI Backend on http://127.0.0.1:8001 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001"

Write-Host "[2/2] Starting Vite Frontend Dev Server on http://localhost:5176 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location frontend; npm run dev"

Write-Host ""
Write-Host "Both servers are launching in background PowerShell sessions!" -ForegroundColor Yellow
Write-Host "- Web Dashboard:      http://localhost:5176" -ForegroundColor White
Write-Host "- Unified App & API:  http://127.0.0.1:8001" -ForegroundColor White
Write-Host "- Swagger API Docs:   http://127.0.0.1:8001/docs" -ForegroundColor White
