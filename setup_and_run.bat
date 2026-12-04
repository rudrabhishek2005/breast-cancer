@echo off
echo =====================================================================
echo           OncoBench AI - Setup from Scratch & Launch
echo =====================================================================
echo.

echo [1/4] Installing Python Backend Dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install Python dependencies. Please check Python installation.
    pause
    exit /b 1
)

echo.
echo [2/4] Installing Frontend NPM Dependencies...
cd frontend
call npm install
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install npm dependencies. Please check Node.js installation.
    pause
    exit /b 1
)

echo.
echo [3/4] Building Frontend Production Bundle...
call npm run build
cd ..

echo.
echo [4/4] Launching Servers...
echo Starting FastAPI Backend on http://127.0.0.1:8001 ...
start "OncoBench Backend" cmd /k "python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8001"

echo Starting Vite Frontend on http://localhost:5176 ...
start "OncoBench Frontend" cmd /k "cd frontend && npm run dev"

echo.
echo =====================================================================
echo Project is now running!
echo - Web Dashboard:  http://localhost:5176
echo - Production App: http://127.0.0.1:8001
echo - Swagger API:    http://127.0.0.1:8001/docs
echo =====================================================================
pause
