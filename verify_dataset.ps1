# =====================================================================
# 🔍 CMMD Dataset Verification Script
# =====================================================================
# Run this to verify your CMMD dataset is properly organized
# =====================================================================

Write-Host "╔════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║        CMMD Dataset Structure Verification                 ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

$projectPath = "D:\CMMD_Project"
$dataPath = "$projectPath\data"
$metaPath = "$dataPath\metadata"
$cmmdPath = "$dataPath\CMMD"

$allOk = $true

# === 1️⃣ CHECK PROJECT STRUCTURE ===
Write-Host "📂 Checking project structure..." -ForegroundColor Yellow

if (Test-Path $projectPath) {
    Write-Host "   ✅ Project folder exists: $projectPath" -ForegroundColor Green
} else {
    Write-Host "   ❌ Project folder not found: $projectPath" -ForegroundColor Red
    $allOk = $false
}

if (Test-Path $dataPath) {
    Write-Host "   ✅ Data folder exists" -ForegroundColor Green
} else {
    Write-Host "   ❌ Data folder missing" -ForegroundColor Red
    $allOk = $false
}

# === 2️⃣ CHECK METADATA FILES ===
Write-Host "`n📄 Checking metadata files..." -ForegroundColor Yellow

if (Test-Path $metaPath) {
    Write-Host "   ✅ Metadata folder exists" -ForegroundColor Green
    
    # Check for CSV
    $csvFiles = Get-ChildItem -Path $metaPath -Filter "*.csv" -ErrorAction SilentlyContinue
    if ($csvFiles) {
        foreach ($csv in $csvFiles) {
            $rows = (Import-Csv $csv.FullName | Measure-Object).Count
            Write-Host "   ✅ Found CSV: $($csv.Name) ($rows rows)" -ForegroundColor Green
        }
    } else {
        Write-Host "   ⚠️  No CSV files found in metadata folder" -ForegroundColor Yellow
        $allOk = $false
    }
    
    # Check for Excel
    $xlsxFiles = Get-ChildItem -Path $metaPath -Filter "*.xlsx" -ErrorAction SilentlyContinue
    if ($xlsxFiles) {
        foreach ($xlsx in $xlsxFiles) {
            $sizeMB = [math]::Round($xlsx.Length / 1MB, 2)
            Write-Host "   ✅ Found Excel: $($xlsx.Name) ($sizeMB MB)" -ForegroundColor Green
        }
    } else {
        Write-Host "   ⚠️  No Excel files found in metadata folder" -ForegroundColor Yellow
        $allOk = $false
    }
} else {
    Write-Host "   ❌ Metadata folder not found: $metaPath" -ForegroundColor Red
    $allOk = $false
}

# === 3️⃣ CHECK CMMD DICOM FOLDER ===
Write-Host "`n📦 Checking CMMD DICOM folder..." -ForegroundColor Yellow

if (Test-Path $cmmdPath) {
    Write-Host "   ✅ CMMD folder exists" -ForegroundColor Green
    
    # Count D1 folders (malignant)
    $d1Folders = Get-ChildItem -Path $cmmdPath -Directory -Filter "D1-*" -ErrorAction SilentlyContinue
    $d1Count = ($d1Folders | Measure-Object).Count
    
    if ($d1Count -gt 0) {
        Write-Host "   ✅ D1 (malignant) patients: $d1Count folders" -ForegroundColor Green
    } else {
        Write-Host "   ⚠️  No D1 patient folders found" -ForegroundColor Yellow
        $allOk = $false
    }
    
    # Count D2 folders (benign)
    $d2Folders = Get-ChildItem -Path $cmmdPath -Directory -Filter "D2-*" -ErrorAction SilentlyContinue
    $d2Count = ($d2Folders | Measure-Object).Count
    
    if ($d2Count -gt 0) {
        Write-Host "   ✅ D2 (benign) patients: $d2Count folders" -ForegroundColor Green
    } else {
        Write-Host "   ⚠️  No D2 patient folders found" -ForegroundColor Yellow
        $allOk = $false
    }
    
    # Count total DICOMs
    Write-Host "   ⏳ Counting DICOM files (this may take a moment)..." -ForegroundColor Gray
    $dicomFiles = Get-ChildItem -Path $cmmdPath -Filter "*.dcm" -Recurse -ErrorAction SilentlyContinue
    $dicomCount = ($dicomFiles | Measure-Object).Count
    
    if ($dicomCount -gt 0) {
        Write-Host "   ✅ Total DICOM files: $dicomCount" -ForegroundColor Green
        
        # Calculate total size
        $totalSizeGB = [math]::Round(($dicomFiles | Measure-Object -Property Length -Sum).Sum / 1GB, 2)
        Write-Host "   📊 Total size: $totalSizeGB GB" -ForegroundColor Cyan
    } else {
        Write-Host "   ❌ No DICOM files found!" -ForegroundColor Red
        $allOk = $false
    }
    
    # Sample a random patient folder
    if ($d1Folders -or $d2Folders) {
        $sampleFolder = if ($d1Folders) { $d1Folders | Get-Random } else { $d2Folders | Get-Random }
        $sampleDicoms = Get-ChildItem -Path $sampleFolder.FullName -Filter "*.dcm" -Recurse
        $sampleCount = ($sampleDicoms | Measure-Object).Count
        Write-Host "   📋 Sample patient: $($sampleFolder.Name) has $sampleCount DICOM files" -ForegroundColor Cyan
    }
    
} else {
    Write-Host "   ❌ CMMD folder not found: $cmmdPath" -ForegroundColor Red
    Write-Host "   💡 Run organize_dataset.ps1 to set up your dataset" -ForegroundColor Yellow
    $allOk = $false
}

# === 4️⃣ CHECK SOURCE CODE ===
Write-Host "`n💻 Checking source code files..." -ForegroundColor Yellow

$srcPath = "$projectPath\src"
$requiredFiles = @(
    "model.py",
    "train.py",
    "preprocess.py",
    "evaluate.py"
)

foreach ($file in $requiredFiles) {
    $filePath = "$srcPath\$file"
    if (Test-Path $filePath) {
        $lines = (Get-Content $filePath | Measure-Object -Line).Lines
        Write-Host "   ✅ $file ($lines lines)" -ForegroundColor Green
    } else {
        Write-Host "   ❌ $file missing" -ForegroundColor Red
        $allOk = $false
    }
}

# === 5️⃣ CHECK VIRTUAL ENVIRONMENT ===
Write-Host "`n🐍 Checking Python environment..." -ForegroundColor Yellow

$venvPath = "$projectPath\.venv"
if (Test-Path $venvPath) {
    Write-Host "   ✅ Virtual environment exists" -ForegroundColor Green
    
    $pythonExe = "$venvPath\Scripts\python.exe"
    if (Test-Path $pythonExe) {
        $version = & $pythonExe --version 2>&1
        Write-Host "   ✅ Python: $version" -ForegroundColor Green
        
        # Check for TensorFlow
        $tfCheck = & $pythonExe -c "import tensorflow; print(tensorflow.__version__)" 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Host "   ✅ TensorFlow: $tfCheck" -ForegroundColor Green
        } else {
            Write-Host "   ⚠️  TensorFlow not installed or incompatible Python version" -ForegroundColor Yellow
            Write-Host "      See SETUP_NOTES.md for installation instructions" -ForegroundColor Gray
        }
    }
} else {
    Write-Host "   ⚠️  Virtual environment not created" -ForegroundColor Yellow
    Write-Host "      Run: python -m venv .venv" -ForegroundColor Gray
}

# === 6️⃣ FINAL SUMMARY ===
Write-Host "`n╔════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║                    VERIFICATION RESULT                     ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan

if ($allOk -and $dicomCount -gt 0) {
    Write-Host "✅ All checks passed! Your dataset is properly organized." -ForegroundColor Green
    
    Write-Host "`n📊 Dataset Summary:" -ForegroundColor Yellow
    if ($d1Count) { Write-Host "   • Malignant (D1): $d1Count patients" -ForegroundColor White }
    if ($d2Count) { Write-Host "   • Benign (D2): $d2Count patients" -ForegroundColor White }
    if ($dicomCount) { Write-Host "   • Total DICOMs: $dicomCount files ($totalSizeGB GB)" -ForegroundColor White }
    
    Write-Host "`n💡 Ready to proceed:" -ForegroundColor Yellow
    Write-Host "   1. Fix Python environment (see SETUP_NOTES.md)" -ForegroundColor White
    Write-Host "   2. Install packages: .\setup.ps1" -ForegroundColor White
    Write-Host "   3. Run preprocessing: python src\preprocess.py" -ForegroundColor White
    Write-Host "   4. Train model: python src\train.py" -ForegroundColor White
    
} else {
    Write-Host "⚠️  Some issues detected. Please review the warnings above." -ForegroundColor Yellow
    
    Write-Host "`n💡 Common fixes:" -ForegroundColor Yellow
    if (-not (Test-Path $cmmdPath)) {
        Write-Host "   • No CMMD data: Run .\organize_dataset.ps1" -ForegroundColor White
    }
    if (-not (Test-Path "$metaPath\*.csv")) {
        Write-Host "   • Missing metadata: Copy metadata.csv to data\metadata\" -ForegroundColor White
    }
    if (-not (Test-Path $venvPath)) {
        Write-Host "   • No environment: Run python -m venv .venv" -ForegroundColor White
    }
}

Write-Host "`n─────────────────────────────────────────────────────────" -ForegroundColor Gray
Read-Host "Press Enter to exit"
