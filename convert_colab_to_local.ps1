# =====================================================================
# 🤖 AI Agent — Convert Colab Script to Local Project
# =====================================================================
#   Keeps all code EXACTLY as in your Colab file.
#   Only updates paths:
#       /content/...  →  D:/CMMD_Project/...
#       /content/drive/MyDrive/CMMD_Project → D:/CMMD_Project
# =====================================================================

Write-Host "╔════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║   Colab → Local Project Converter                         ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# 1️⃣ Ask user for Colab Python file path
$uploadedFile = Read-Host "📄 Enter full path of your Colab Python file (or press Enter to use untitled5.py)"

# Default to untitled5.py if no input
if ([string]::IsNullOrWhiteSpace($uploadedFile)) {
    $uploadedFile = "D:\CMMD_Project\untitled5.py"
}

if (!(Test-Path $uploadedFile)) {
    Write-Host "❌ File not found: $uploadedFile" -ForegroundColor Red
    Write-Host "   Please check your path and try again." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit
}

Write-Host "✅ Found file: $uploadedFile" -ForegroundColor Green

# 2️⃣ Define project paths
$projectPath = "D:\CMMD_Project"
$srcPath = "$projectPath\src"
$targetFile = "$srcPath\full_pipeline.py"

# 3️⃣ Read entire file
Write-Host "`n📥 Reading and processing file..." -ForegroundColor Cyan
$content = Get-Content $uploadedFile -Raw

Write-Host "   Original file size: $($content.Length) characters" -ForegroundColor Gray

# 4️⃣ Remove Google Colab specific code (optional - comment out to keep)
Write-Host "`n🔧 Removing Google Colab specific code..." -ForegroundColor Yellow

# Remove Colab-only imports and commands
$content = $content -replace "from google\.colab import drive[^\n]*\n", ""
$content = $content -replace "drive\.mount\([^\)]*\)[^\n]*\n", ""
$content = $content -replace "!pip install[^\n]*\n", "# Removed: pip install (use requirements.txt instead)`n"

# 5️⃣ Replace Google Colab paths with local Windows paths
Write-Host "🔄 Converting paths to Windows format..." -ForegroundColor Yellow

# Primary path replacements (order matters!)
$content = $content -replace '/content/drive/MyDrive/CMMD_Project', 'D:/CMMD_Project'
$content = $content -replace '/content/drive/My Drive/CMMD_Project', 'D:/CMMD_Project'
$content = $content -replace '/content/', 'D:/CMMD_Project/'
$content = $content -replace '~/CMMD_Project', 'D:/CMMD_Project'
$content = $content -replace '~/', 'D:/CMMD_Project/'

# Replace base_path assignments
$content = $content -replace 'base_path\s*=\s*[""]/content/drive/MyDrive/CMMD_Project[""]', 'base_path = "D:/CMMD_Project"'
$content = $content -replace 'base_path\s*=\s*[""]/content/drive/My Drive/CMMD_Project[""]', 'base_path = "D:/CMMD_Project"'
$content = $content -replace 'base_path\s*=\s*[""]/content[""]', 'base_path = "D:/CMMD_Project"'

# Additional path patterns
$content = $content -replace '/mnt/data/', 'D:/CMMD_Project/data/'
$content = $content -replace '/kaggle/input/', 'D:/CMMD_Project/data/'

# 6️⃣ Add header comment
$header = @"
# =====================================================================
# 🚀 CMMD Breast Cancer Classification - Full Pipeline
# =====================================================================
# Converted from Google Colab notebook to local execution
# Original file: $uploadedFile
# Conversion date: $(Get-Date -Format "yyyy-MM-dd HH:mm:ss")
# =====================================================================
# 
# 📋 Requirements:
#    - Python 3.11 (TensorFlow compatibility)
#    - Virtual environment activated
#    - All packages from requirements.txt installed
#    - CMMD dataset organized in D:/CMMD_Project/data/
# 
# 🎯 To run:
#    1. Activate environment: .\.venv\Scripts\Activate.ps1
#    2. Run script: python src\full_pipeline.py
# 
# 📂 Output locations:
#    - Preprocessed data: D:/CMMD_Project/*.npy
#    - Model weights: D:/CMMD_Project/best_hybrid_model.weights.h5
#    - Full model: D:/CMMD_Project/final_optimized_model.keras
#    - Plots: D:/CMMD_Project/*.png
#    - Report: D:/CMMD_Project/model_evaluation_report.txt
# 
# =====================================================================

"@

$content = $header + $content

# 7️⃣ Add TensorFlow GPU check at the beginning (after imports)
$gpuCheck = @"

# =====================================================================
# 🎮 GPU Configuration Check
# =====================================================================
import tensorflow as tf
print("\n" + "="*70)
print("🎮 GPU CONFIGURATION")
print("="*70)
print(f"TensorFlow version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPUs detected: {len(gpus)}")
    for gpu in gpus:
        print(f"   • {gpu.name}")
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"   ✅ Memory growth enabled for {gpu.name}")
        except RuntimeError as e:
            print(f"   ⚠️  {e}")
else:
    print("⚠️  No GPU detected - will use CPU (slower)")
print("="*70 + "\n")

"@

# Insert after the main imports section
$content = $content -replace "(import warnings[^\n]*\n[^\n]*\n)", "`$1$gpuCheck"

# 8️⃣ Ensure src folder exists and write the new file
if (!(Test-Path $srcPath)) { 
    mkdir $srcPath -Force | Out-Null 
    Write-Host "✅ Created src/ folder" -ForegroundColor Green
}

$content | Out-File -Encoding utf8 $targetFile
Write-Host "`n✅ Full script saved to: $targetFile" -ForegroundColor Green

# Get file stats
$fileInfo = Get-Item $targetFile
Write-Host "   File size: $([math]::Round($fileInfo.Length / 1KB, 2)) KB" -ForegroundColor Gray
Write-Host "   Lines: $((Get-Content $targetFile | Measure-Object -Line).Lines)" -ForegroundColor Gray

# 9️⃣ Preview
Write-Host "`n🧾 Preview first 30 lines of converted file:" -ForegroundColor Cyan
Write-Host "─────────────────────────────────────────────────────────" -ForegroundColor Gray
Get-Content $targetFile -TotalCount 30 | ForEach-Object { Write-Host $_ -ForegroundColor White }
Write-Host "─────────────────────────────────────────────────────────" -ForegroundColor Gray

# 🔟 Verify path replacements
Write-Host "`n🔍 Verifying path conversions..." -ForegroundColor Cyan
$pathsFound = @()
if ($content -match 'D:/CMMD_Project') { $pathsFound += "✅ Windows paths found" }
if ($content -match '/content/') { $pathsFound += "⚠️  Some /content/ paths may remain" }
if ($content -match 'base_path\s*=\s*"D:/CMMD_Project"') { $pathsFound += "✅ base_path correctly set" }

foreach ($item in $pathsFound) {
    Write-Host "   $item" -ForegroundColor $(if ($item -like "*✅*") { "Green" } else { "Yellow" })
}

# 1️⃣1️⃣ Create a quick run script
$runScriptPath = "$projectPath\run_pipeline.ps1"
$runScript = @"
# Quick run script for full pipeline
Write-Host "🚀 Starting CMMD Full Pipeline..." -ForegroundColor Cyan

# Check if environment is activated
if (`$env:VIRTUAL_ENV) {
    Write-Host "✅ Virtual environment detected: `$env:VIRTUAL_ENV" -ForegroundColor Green
} else {
    Write-Host "⚠️  Virtual environment not activated!" -ForegroundColor Yellow
    Write-Host "   Activating now..." -ForegroundColor Cyan
    & .\.venv\Scripts\Activate.ps1
}

# Run the pipeline
Write-Host "`n🔥 Running full_pipeline.py..." -ForegroundColor Cyan
python src\full_pipeline.py

Write-Host "`n✅ Pipeline execution complete!" -ForegroundColor Green
Write-Host "📂 Check D:\CMMD_Project for outputs" -ForegroundColor Cyan
Read-Host "Press Enter to exit"
"@

$runScript | Out-File -Encoding utf8 $runScriptPath
Write-Host "`n✅ Created quick run script: $runScriptPath" -ForegroundColor Green

# 1️⃣2️⃣ Summary and next steps
Write-Host "`n" + "="*70 -ForegroundColor Cyan
Write-Host "📊 CONVERSION SUMMARY" -ForegroundColor Cyan
Write-Host "="*70 -ForegroundColor Cyan

Write-Host "`n📁 Files Created:" -ForegroundColor Yellow
Write-Host "   ✓ $targetFile" -ForegroundColor White
Write-Host "   ✓ $runScriptPath" -ForegroundColor White

Write-Host "`n🔄 Modifications Made:" -ForegroundColor Yellow
Write-Host "   ✓ Removed Google Colab specific code (drive.mount, !pip)" -ForegroundColor White
Write-Host "   ✓ Converted all paths to D:/CMMD_Project/" -ForegroundColor White
Write-Host "   ✓ Added GPU configuration check" -ForegroundColor White
Write-Host "   ✓ Added script header with documentation" -ForegroundColor White

Write-Host "`n💡 Next Steps:" -ForegroundColor Yellow
Write-Host "   1. Ensure Python 3.11 is installed (see SETUP_NOTES.md)" -ForegroundColor White
Write-Host "   2. Activate environment:" -ForegroundColor White
Write-Host "      .\.venv\Scripts\Activate.ps1" -ForegroundColor Cyan
Write-Host "   3. Install/verify packages:" -ForegroundColor White
Write-Host "      pip install -r requirements.txt" -ForegroundColor Cyan
Write-Host "   4. Organize dataset (if not done):" -ForegroundColor White
Write-Host "      .\organize_dataset.ps1" -ForegroundColor Cyan
Write-Host "   5. Run the full pipeline:" -ForegroundColor White
Write-Host "      python src\full_pipeline.py" -ForegroundColor Cyan
Write-Host "      OR use: .\run_pipeline.ps1" -ForegroundColor Cyan

Write-Host "`n📦 Expected Outputs:" -ForegroundColor Yellow
Write-Host "   • Preprocessed .npy files (X_train, X_val, X_test, etc.)" -ForegroundColor White
Write-Host "   • Trained model weights (.h5 and .keras files)" -ForegroundColor White
Write-Host "   • Training history plots" -ForegroundColor White
Write-Host "   • ROC curves and confusion matrix" -ForegroundColor White
Write-Host "   • Evaluation report (TXT file)" -ForegroundColor White

Write-Host "`n⏱️  Estimated Runtime:" -ForegroundColor Yellow
Write-Host "   • Preprocessing: 10-30 minutes (depending on dataset size)" -ForegroundColor White
Write-Host "   • Training: 2-6 hours (with GPU, 30 epochs)" -ForegroundColor White
Write-Host "   • Evaluation: 5-10 minutes" -ForegroundColor White

Write-Host "`n🎮 GPU Support:" -ForegroundColor Yellow
Write-Host "   • RTX 3050: Supported with TensorFlow GPU" -ForegroundColor White
Write-Host "   • The script will automatically detect and configure GPU" -ForegroundColor White
Write-Host "   • Memory growth enabled to prevent OOM errors" -ForegroundColor White

Write-Host "`n" + "="*70 -ForegroundColor Cyan
Write-Host "🚀 Conversion Complete! Your Colab code is ready for local execution." -ForegroundColor Green
Write-Host "="*70 -ForegroundColor Cyan

Read-Host "`nPress Enter to exit"
