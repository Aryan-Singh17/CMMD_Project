# Quick Start Script for CMMD_Project
# Run this after installing Python 3.11

Write-Host "🚀 CMMD Project Quick Start" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan

# Check if .venv exists
if (Test-Path ".venv") {
    Write-Host "✅ Virtual environment found" -ForegroundColor Green
} else {
    Write-Host "⚠️  Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
    Write-Host "✅ Virtual environment created" -ForegroundColor Green
}

# Activate and install
Write-Host "`n📦 Installing dependencies..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Test GPU
Write-Host "`n🎮 Testing GPU availability..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__); gpus = tf.config.list_physical_devices('GPU'); print('GPUs found:', len(gpus)); [print(f'  - {gpu.name}') for gpu in gpus]"

Write-Host "`n✅ Setup complete!" -ForegroundColor Green
Write-Host "💡 Next steps:" -ForegroundColor Yellow
Write-Host "   1. Add your DICOM files to data/ folder"
Write-Host "   2. Implement model in src/model.py"
Write-Host "   3. Run: .\.venv\Scripts\python.exe src\train.py"
