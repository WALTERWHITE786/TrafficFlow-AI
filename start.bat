@echo off
echo ========================================================
echo   TrafficFlow AI - Full Stack Dashboard Startup Script
echo ========================================================
echo.
echo Starting FastAPI Backend (Port 8000)...
start cmd /k "uvicorn backend.api:app --reload"

echo Starting Vite React Frontend (Port 5173)...
start cmd /k "cd frontend && npm run dev"

echo.
echo ========================================================
echo   Servers are booting up.
echo   - Backend: http://localhost:8000/docs
echo   - Frontend: http://localhost:5173
echo   Note: Ensure train.py has been run at least once 
echo         to generate the machine learning models.
echo ========================================================
pause
