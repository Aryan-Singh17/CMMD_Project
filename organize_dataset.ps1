# =====================================================================
# 🤖 AI Agent — Auto-Organize CMMD Dataset inside D:\CMMD_Project\data
# =====================================================================
# Place this script in the same system where your dataset currently exists.
# It will detect CMMD folder, metadata CSV, and clinical Excel automatically
# and move them into the correct structure under CMMD_Project\data\
# =====================================================================

Write-Host "╔════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║   CMMD Dataset Auto-Organizer for D:\CMMD_Project         ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# === 1️⃣ DEFINE SOURCE AND DESTINATION ===
$sourcePath = Read-Host "🔍 Enter full path to your dataset folder (where CMMD, metadata.csv, etc. exist)"

if (-not (Test-Path $sourcePath)) {
    Write-Host "❌ Error: Source path does not exist: $sourcePath" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit
}

$projectPath = "D:\CMMD_Project"
$dataPath = "$projectPath\data"
$metaPath = "$dataPath\metadata"
$cmmdPath = "$dataPath\CMMD"

Write-Host "`n📂 Project Path: $projectPath" -ForegroundColor Cyan
Write-Host "📂 Data Path: $dataPath" -ForegroundColor Cyan

# === 2️⃣ CREATE TARGET FOLDERS IF THEY DON'T EXIST ===
Write-Host "`n🔨 Creating directory structure..." -ForegroundColor Yellow
mkdir $dataPath -Force | Out-Null
mkdir $metaPath -Force | Out-Null
Write-Host "✅ Created: $metaPath" -ForegroundColor Green

# === 3️⃣ MOVE METADATA FILES ===
Write-Host "`n📄 Searching for metadata files..." -ForegroundColor Yellow

$metadataCSV = Get-ChildItem -Path $sourcePath -Filter "*.csv" -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "metadata" } | Select-Object -First 1
$clinicalXLSX = Get-ChildItem -Path $sourcePath -Filter "*.xlsx" -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "clinical" } | Select-Object -First 1

if ($metadataCSV) {
    Write-Host "   Found: $($metadataCSV.Name)" -ForegroundColor Gray
    Write-Host "   📄 Moving metadata.csv to $metaPath" -ForegroundColor Yellow
    Copy-Item -Path $metadataCSV.FullName -Destination "$metaPath\$($metadataCSV.Name)" -Force
    Write-Host "   ✅ Copied: $($metadataCSV.Name)" -ForegroundColor Green
} else {
    Write-Host "   ⚠️  metadata.csv not found in $sourcePath" -ForegroundColor Red
}

if ($clinicalXLSX) {
    Write-Host "   Found: $($clinicalXLSX.Name)" -ForegroundColor Gray
    Write-Host "   📊 Moving clinical Excel to $metaPath" -ForegroundColor Yellow
    Copy-Item -Path $clinicalXLSX.FullName -Destination "$metaPath\$($clinicalXLSX.Name)" -Force
    Write-Host "   ✅ Copied: $($clinicalXLSX.Name)" -ForegroundColor Green
} else {
    Write-Host "   ⚠️  CMMD_clinicaldata_revision.xlsx not found in $sourcePath" -ForegroundColor Red
}

# === 4️⃣ MOVE CMMD DICOM FOLDER ===
Write-Host "`n📦 Searching for CMMD folder with DICOMs..." -ForegroundColor Yellow

# Check if CMMD folder already exists in destination
if (Test-Path $cmmdPath) {
    $existingFiles = Get-ChildItem -Path $cmmdPath -Recurse -File | Measure-Object
    if ($existingFiles.Count -gt 0) {
        Write-Host "   ℹ️  CMMD folder already exists with $($existingFiles.Count) files" -ForegroundColor Cyan
        $overwrite = Read-Host "   Do you want to merge/overwrite? (y/n)"
        if ($overwrite -ne "y") {
            Write-Host "   ⏭️  Skipping CMMD folder copy" -ForegroundColor Yellow
            $cmmdFolder = $null
        }
    }
}

$cmmdFolder = Get-ChildItem -Path $sourcePath -Directory -Filter "CMMD" -ErrorAction SilentlyContinue | Select-Object -First 1

if ($cmmdFolder) {
    Write-Host "   Found: $($cmmdFolder.FullName)" -ForegroundColor Gray
    Write-Host "   📦 Copying CMMD folder with all subfolders (D1-*, D2-*) to $dataPath" -ForegroundColor Yellow
    Write-Host "   ⏳ This may take several minutes..." -ForegroundColor Yellow
    
    # Copy instead of move to preserve original
    Copy-Item -Path $cmmdFolder.FullName -Destination $dataPath -Recurse -Force
    
    # Count files
    $dicomCount = (Get-ChildItem -Path "$dataPath\CMMD" -Recurse -Filter "*.dcm" | Measure-Object).Count
    Write-Host "   ✅ Copied CMMD folder with $dicomCount DICOM files" -ForegroundColor Green
} else {
    Write-Host "   ⚠️  CMMD folder not found in $sourcePath" -ForegroundColor Red
}

# === 5️⃣ VERIFY FILE PLACEMENT ===
Write-Host "`n🔍 Verifying final dataset structure..." -ForegroundColor Cyan
Write-Host "─────────────────────────────────────────────────────────" -ForegroundColor Gray

$metadataExists = Get-ChildItem -Path $metaPath -Filter "*.csv" -ErrorAction SilentlyContinue | Measure-Object
$clinicalExists = Get-ChildItem -Path $metaPath -Filter "*.xlsx" -ErrorAction SilentlyContinue | Measure-Object
$cmmdExists = Test-Path "$dataPath\CMMD"

if ($metadataExists.Count -gt 0) {
    $csvFile = Get-ChildItem -Path $metaPath -Filter "*.csv" | Select-Object -First 1
    Write-Host "✅ Metadata CSV: $($csvFile.Name)" -ForegroundColor Green
} else {
    Write-Host "❌ Metadata CSV: Missing" -ForegroundColor Red
}

if ($clinicalExists.Count -gt 0) {
    $xlsxFile = Get-ChildItem -Path $metaPath -Filter "*.xlsx" | Select-Object -First 1
    Write-Host "✅ Clinical Excel: $($xlsxFile.Name)" -ForegroundColor Green
} else {
    Write-Host "❌ Clinical Excel: Missing" -ForegroundColor Red
}

if ($cmmdExists) {
    $d1Count = (Get-ChildItem -Path "$dataPath\CMMD" -Directory -Filter "D1-*" | Measure-Object).Count
    $d2Count = (Get-ChildItem -Path "$dataPath\CMMD" -Directory -Filter "D2-*" | Measure-Object).Count
    $totalDicoms = (Get-ChildItem -Path "$dataPath\CMMD" -Recurse -Filter "*.dcm" -ErrorAction SilentlyContinue | Measure-Object).Count
    Write-Host "✅ CMMD Folder: $d1Count D1 patients, $d2Count D2 patients, $totalDicoms DICOM files" -ForegroundColor Green
} else {
    Write-Host "❌ CMMD Folder: Missing" -ForegroundColor Red
}

# === 6️⃣ FINAL SUMMARY ===
Write-Host "`n╔════════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║                   FINAL STRUCTURE                          ║" -ForegroundColor Cyan
Write-Host "╚════════════════════════════════════════════════════════════╝" -ForegroundColor Cyan

if ($metadataExists.Count -gt 0 -and $clinicalExists.Count -gt 0 -and $cmmdExists) {
    Write-Host "✅ Dataset organized successfully!" -ForegroundColor Green
    Write-Host "`n📁 Project Structure:" -ForegroundColor Yellow
    Write-Host "   $projectPath\" -ForegroundColor White
    Write-Host "   ├── data\" -ForegroundColor White
    Write-Host "   │   ├── metadata\" -ForegroundColor White
    Write-Host "   │   │   ├── $($csvFile.Name)" -ForegroundColor Gray
    Write-Host "   │   │   └── $($xlsxFile.Name)" -ForegroundColor Gray
    Write-Host "   │   └── CMMD\" -ForegroundColor White
    Write-Host "   │       ├── D1-001/ ... D1-$d1Count/" -ForegroundColor Gray
    Write-Host "   │       └── D2-001/ ... D2-$d2Count/" -ForegroundColor Gray
    Write-Host "   ├── src\" -ForegroundColor White
    Write-Host "   ├── models\" -ForegroundColor White
    Write-Host "   └── outputs\" -ForegroundColor White
    
    Write-Host "`n💡 Next Steps:" -ForegroundColor Yellow
    Write-Host "   1. Implement preprocessing:" -ForegroundColor White
    Write-Host "      python src\preprocess.py" -ForegroundColor Cyan
    Write-Host "   2. Explore data in Jupyter:" -ForegroundColor White
    Write-Host "      jupyter notebook notebooks\exploratory_analysis.ipynb" -ForegroundColor Cyan
    Write-Host "   3. Train your model:" -ForegroundColor White
    Write-Host "      python src\train.py" -ForegroundColor Cyan
} else {
    Write-Host "⚠️  Dataset organization incomplete!" -ForegroundColor Yellow
    Write-Host "   Please check the warnings above and verify source paths." -ForegroundColor Gray
}

Write-Host "`n🏁 CMMD Dataset Organization Complete!" -ForegroundColor Green
Write-Host "─────────────────────────────────────────────────────────" -ForegroundColor Gray

# Pause to let user read results
Read-Host "`nPress Enter to exit"
