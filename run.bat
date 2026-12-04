@echo off
echo =====================================================================
echo                Starting OncoBench AI Platform
echo =====================================================================
echo.
echo [1/2] Starting FastAPI Backend on http://127.0.0.1:8001 ...
start "OncoBench Backend (FastAPI)" cmd /k "python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001"

echo [2/2] Starting Vite Frontend on http://localhost:5176 ...
start "OncoBench Frontend (Vite)" cmd /k "cd frontend && npm run dev"

echo.
echo Both servers have been launched in separate terminal windows!
echo - Web Dashboard:      http://localhost:5176
echo - Unified App:        http://127.0.0.1:8001
echo - Swagger API Docs:   http://127.0.0.1:8001/docs
echo.
pause
