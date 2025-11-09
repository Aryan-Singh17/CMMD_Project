# 📦 CMMD Dataset Organization Guide

This guide explains how to organize your CMMD dataset for use with this project.

## 🎯 Expected Final Structure

```
D:\CMMD_Project\
└── data\
    ├── metadata\
    │   ├── metadata.csv                      # Patient metadata
    │   └── CMMD_clinicaldata_revision.xlsx   # Clinical data
    └── CMMD\
        ├── D1-001\                           # Malignant cases
        │   └── [date-folders]\
        │       └── [series-folders]\
        │           └── *.dcm files
        ├── D1-002\
        │   └── ...
        ⋮
        ├── D2-001\                           # Benign cases  
        │   └── [date-folders]\
        │       └── [series-folders]\
        │           └── *.dcm files
        └── D2-0749\
            └── ...
```

## 🚀 Quick Start: Auto-Organization Script

### Option 1: Run the Automated Script

1. **Locate your current dataset** (wherever you downloaded/extracted CMMD)
2. **Run the organization script:**
   ```powershell
   cd D:\CMMD_Project
   .\organize_dataset.ps1
   ```
3. **Enter the source path** when prompted (e.g., `E:\Downloads\CMMD_Dataset`)
4. **Wait for completion** - the script will:
   - Find metadata.csv and clinical Excel
   - Copy CMMD folder with all DICOMs
   - Organize into proper structure
   - Verify placement

### Option 2: Manual Organization

If you prefer manual setup:

```powershell
# 1. Create folders
mkdir D:\CMMD_Project\data\metadata
mkdir D:\CMMD_Project\data\CMMD

# 2. Copy metadata files
Copy-Item "YOUR_SOURCE\metadata.csv" "D:\CMMD_Project\data\metadata\"
Copy-Item "YOUR_SOURCE\CMMD_clinicaldata_revision.xlsx" "D:\CMMD_Project\data\metadata\"

# 3. Copy CMMD folder (this will take time!)
Copy-Item "YOUR_SOURCE\CMMD" "D:\CMMD_Project\data\" -Recurse
```

## 📊 Dataset Overview

### File Types

| File | Purpose | Location |
|------|---------|----------|
| **metadata.csv** | Image-level metadata (patient IDs, classifications) | `data/metadata/` |
| **CMMD_clinicaldata_revision.xlsx** | Clinical features (age, diagnosis, etc.) | `data/metadata/` |
| **D1-xxx folders** | Malignant (cancer) patient DICOMs | `data/CMMD/` |
| **D2-xxx folders** | Benign patient DICOMs | `data/CMMD/` |

### DICOM Structure

Each patient folder (e.g., D1-001) contains:
```
D1-001/
└── [Date folder: MM-DD-YYYY-NA-NA-XXXXX]/
    └── [Series folder: 1.000000-NA-XXXXX]/
        ├── 1-1.dcm
        ├── 1-2.dcm
        ├── 1-3.dcm
        └── 1-4.dcm (typically 4 views)
```

## ✅ Verify Organization

After running the organization script, verify with:

```powershell
# Check metadata
Test-Path D:\CMMD_Project\data\metadata\metadata.csv
Test-Path D:\CMMD_Project\data\metadata\*.xlsx

# Count patient folders
(Get-ChildItem D:\CMMD_Project\data\CMMD\D1-* -Directory).Count  # Should be ~1428
(Get-ChildItem D:\CMMD_Project\data\CMMD\D2-* -Directory).Count  # Should be ~749

# Count total DICOMs
(Get-ChildItem D:\CMMD_Project\data\CMMD\*.dcm -Recurse).Count   # Should be ~5000+
```

## 🧪 Test Data Loading

Once organized, test the preprocessing:

```powershell
# Activate environment
.\.venv\Scripts\Activate.ps1

# Run preprocessor
python src\preprocess.py
```

Expected output:
```
🧩 CMMD Dataset Preprocessor

📄 Loading metadata files...
   ✅ Loaded metadata.csv: XXXX rows
   ✅ Loaded clinical data: XXXX rows

🔍 Scanning CMMD dataset...
   📊 Found 1428 D1 patients (malignant)
   📊 Found 749 D2 patients (benign)
   ✅ Total patients with DICOMs: 2177
   📦 Total DICOM files: 5XXX

📊 Dataset Split:
   Train: XXXX patients
   Val:   XXXX patients

✅ Dataset splits saved to outputs/
```

## 🔍 Troubleshooting

### Issue: "metadata.csv not found"
- **Solution**: Ensure metadata.csv is in the source folder you specified
- Check: `Get-ChildItem YOUR_SOURCE -Recurse -Filter "*.csv"`

### Issue: "CMMD folder not found"
- **Solution**: Verify CMMD folder name (must be exactly "CMMD")
- Check: `Get-ChildItem YOUR_SOURCE -Directory -Filter "CMMD"`

### Issue: DICOM files already exist
- **Solution**: The script will ask before overwriting
- Choose 'y' to merge/update, 'n' to skip

### Issue: Copy takes too long
- **Expected**: Copying 5000+ DICOM files takes 5-15 minutes
- **Tip**: Use Copy-Item instead of Move-Item to keep original backup

## 📚 Next Steps

After successful organization:

1. ✅ **Explore data**: Open `notebooks/exploratory_analysis.ipynb`
2. ✅ **Implement model**: Edit `src/model.py` with your architecture
3. ✅ **Configure training**: Update `src/train.py` with hyperparameters
4. ✅ **Run preprocessing**: `python src/preprocess.py`
5. ✅ **Start training**: `python src/train.py`

## 📖 References

- **CMMD Dataset**: [The Cancer Imaging Archive (TCIA)](https://wiki.cancerimagingarchive.net/display/Public/CMMD)
- **Paper**: "CMMD: A Large-Scale Chinese Mammography Database"
- **License**: Check TCIA usage agreement

## 💡 Tips

- Keep original dataset as backup before running organize script
- Script uses Copy-Item (not Move-Item) to preserve original data
- Use `Get-ChildItem` to verify file counts match expected numbers
- Check `outputs/` folder for generated train/val split CSVs

---

**Need help?** Check `SETUP_NOTES.md` for Python environment setup instructions.
