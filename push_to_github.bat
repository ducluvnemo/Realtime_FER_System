@echo off
chcp 65001 >nul
cls

echo.
echo ========================================
echo   PUSH CODE LEN GITHUB
echo ========================================
echo.

cd /d "C:\Users\du_nguyen\source\repos\Realtime_FER_System\Realtime_FER_System\"

echo [1/7] Checking Git status...
git status

echo.
echo [2/7] Initializing Git repository...
git init

echo.
echo [3/7] Adding remote origin...
git remote remove origin 2>nul
git remote add origin https://github.com/ducluvnemo/Realtime_FER_System.git

echo.
echo [4/7] Configuring Git user...
git config user.name "du_nguyen"
git config user.email "du.nguyen@example.com"

echo.
echo [5/7] Adding all files...
git add .

echo.
echo [6/7] Creating commit...
git commit -m "Initial commit: FER2013 MobileNetV3 training with Streamlit app"

echo.
echo [7/7] Pushing to GitHub...
git branch -M main
git push -u origin main

echo.
echo ========================================
echo   SUCCESS! Code pushed to GitHub
echo ========================================
echo.
pause
