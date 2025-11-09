# Quick run script for full pipeline
Write-Host "╔════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║   CMMD Full Pipeline Executor                             ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

$projectPath = "D:\CMMD_Project"
$scriptPath = "$projectPath\src\full_pipeline.py"

# Check if script exists
if (!(Test-Path $scriptPath)) {
    Write-Host "❌ Error: full_pipeline.py not found!" -ForegroundColor Red
    Write-Host "   Expected location: $scriptPath" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit
}

# Check if environment exists
$venvPath = "$projectPath\.venv"
if (!(Test-Path $venvPath)) {
    Write-Host "⚠️  Virtual environment not found!" -ForegroundColor Yellow
    Write-Host "   Creating virtual environment..." -ForegroundColor Cyan
    cd $projectPath
    python -m venv .venv
    Write-Host "✅ Virtual environment created" -ForegroundColor Green
}

# Check Python executable
$pythonExe = "$venvPath\Scripts\python.exe"
if (!(Test-Path $pythonExe)) {
    Write-Host "❌ Python executable not found in virtual environment!" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit
}

Write-Host "✅ Virtual environment found: $venvPath" -ForegroundColor Green

# Check dataset
$dataPath = "$projectPath\data\CMMD"
if (!(Test-Path $dataPath)) {
    Write-Host "⚠️  CMMD data folder not found!" -ForegroundColor Yellow
    Write-Host "   Expected location: $dataPath" -ForegroundColor Yellow
    Write-Host "   Run .\organize_dataset.ps1 first to set up your data" -ForegroundColor Cyan
    $continue = Read-Host "`n   Continue anyway? (y/n)"
    if ($continue -ne "y") {
        exit
    }
}

# Display system info
Write-Host "`n" + "="*70 -ForegroundColor Cyan
Write-Host "SYSTEM INFORMATION" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan
Write-Host "Project Path: $projectPath" -ForegroundColor White
Write-Host "Python: $pythonExe" -ForegroundColor White
$version = & $pythonExe --version 2>&1
Write-Host "Version: $version" -ForegroundColor White
Write-Host "="*70 -ForegroundColor Cyan

# Ask for confirmation
Write-Host "`n💡 This script will:" -ForegroundColor Yellow
Write-Host "   1. Load and preprocess all DICOM images (~10-30 minutes)" -ForegroundColor White
Write-Host "   2. Train hybrid ResNet50 + Swin Transformer model (~2-6 hours with GPU)" -ForegroundColor White
Write-Host "   3. Evaluate on test set and generate visualizations" -ForegroundColor White
Write-Host "   4. Save all outputs to D:\CMMD_Project\" -ForegroundColor White

Write-Host "`n⏱️  Estimated total time: 3-7 hours (with GPU)" -ForegroundColor Yellow
Write-Host "   (Much longer on CPU - GPU strongly recommended)" -ForegroundColor Gray

$confirm = Read-Host "`n🚀 Start training? (y/n)"
if ($confirm -ne "y") {
    Write-Host "❌ Cancelled by user" -ForegroundColor Yellow
    exit
}

# Run the pipeline
Write-Host "`n" + "="*70 -ForegroundColor Cyan
Write-Host "🔥 STARTING FULL PIPELINE" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan
Write-Host ""

cd $projectPath

try {
    & $pythonExe $scriptPath
    $exitCode = $LASTEXITCODE
    
    if ($exitCode -eq 0) {
        Write-Host "`n" + "="*70 -ForegroundColor Green
        Write-Host "✅ PIPELINE COMPLETED SUCCESSFULLY!" -ForegroundColor Green
        Write-Host "="*70 -ForegroundColor Green
        Write-Host "`n📂 Check outputs in: $projectPath" -ForegroundColor Cyan
        Write-Host "`n📁 Generated files:" -ForegroundColor Yellow
        Write-Host "   • *.npy - Preprocessed datasets" -ForegroundColor White
        Write-Host "   • best_hybrid_model.weights.h5 - Best model weights" -ForegroundColor White
        Write-Host "   • final_optimized_model.keras - Full model" -ForegroundColor White
        Write-Host "   • *.png - Training plots and visualizations" -ForegroundColor White
        Write-Host "   • model_evaluation_report.txt - Detailed results" -ForegroundColor White
    } else {
        Write-Host "`n❌ Pipeline exited with error code: $exitCode" -ForegroundColor Red
        Write-Host "   Check the output above for error messages" -ForegroundColor Yellow
    }
} catch {
    Write-Host "`n❌ Error running pipeline: $_" -ForegroundColor Red
}

Write-Host "`n" + "="*70 -ForegroundColor Gray
Read-Host "Press Enter to exit"
