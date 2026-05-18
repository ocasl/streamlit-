@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================
echo 钓鱼网站检测系统启动脚本
echo ========================================
echo.
echo 当前目录: %CD%
echo.

echo [1/3] 检查依赖...
python -c "import xgboost" 2>nul
if errorlevel 1 (
    echo 依赖未安装，开始安装...
    pip install -r requirements.txt
    echo.
)

echo [2/3] 检查模型文件...
if not exist "models\xgboost_model.json" (
    echo 模型文件不存在，开始训练...
    python scripts\train.py
    echo.
)

echo [3/3] 启动 Streamlit 界面...
echo.
echo 系统将在浏览器中打开，地址: http://localhost:8501
echo 按 Ctrl+C 可停止服务
echo.
streamlit run app.py --server.headless true

pause
