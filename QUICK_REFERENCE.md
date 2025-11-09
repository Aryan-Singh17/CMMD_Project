# 🚀 CMMD Project - Quick Reference Guide

## 📁 Project Overview

This project implements a hybrid ResNet50 + Swin Transformer + Metadata Fusion model for breast cancer subtype classification using the CMMD dataset.

**Hardware**: Optimized for NVIDIA RTX 3050 (CUDA-enabled GPU)  
**Dataset**: CMMD (Chinese Mammography Database)  
**Location**: `D:\CMMD_Project`

---

## 🛠️ Available Scripts

### 1. **setup.ps1** - Environment Setup
Quick setup for Python environment and package installation.

```powershell
.\setup.ps1
```

**What it does:**
- Creates virtual environment
- Upgrades pip
- Installs all dependencies from requirements.txt
- Tests TensorFlow GPU availability

**When to use:** First time setup or after recreating .venv

---

### 2. **organize_dataset.ps1** - Dataset Organization
Auto-organizes CMMD dataset into proper structure.

```powershell
.\organize_dataset.ps1
```

**What it does:**
- Prompts for source dataset location
- Copies metadata CSV and clinical Excel to `data/metadata/`
- Copies CMMD folder with all D1/D2 patient folders to `data/CMMD/`
- Verifies file placement
- Shows summary statistics

**When to use:** After downloading CMMD dataset, before preprocessing

---

### 3. **verify_dataset.ps1** - Dataset Verification
Checks if dataset is properly organized.

```powershell
.\verify_dataset.ps1
```

**What it does:**
- Checks project folder structure
- Verifies metadata files exist
- Counts D1 (malignant) and D2 (benign) patient folders
- Counts total DICOM files
- Checks Python environment and TensorFlow installation
- Provides detailed summary and next steps

**When to use:** After running organize_dataset.ps1 or troubleshooting

---

## 🐍 Python Scripts

### 4. **src/full_pipeline.py** - Complete Training Pipeline
Full end-to-end pipeline from preprocessing to evaluation.

```powershell
python src/full_pipeline.py
# OR use quick launcher:
.\run_pipeline.ps1
```

**What it does:**
- Loads and preprocesses all DICOM images from CMMD dataset
- Extracts clinical metadata and merges with images
- Creates train/val/test splits (70/15/15)
- Builds hybrid ResNet50 + Swin Transformer model
- Trains model with class weighting and callbacks
- Evaluates on test set with comprehensive metrics
- Generates plots (training history, ROC curves, confusion matrix)
- Saves all outputs (.npy files, models, visualizations, report)

**Features:**
- ✅ Automatic GPU detection and configuration
- ✅ Pretrained Swin Transformer from HuggingFace
- ✅ Advanced training (label smoothing, gradient clipping)
- ✅ Comprehensive evaluation metrics
- ✅ Professional visualizations

**Runtime:**
- Preprocessing: 10-30 minutes
- Training: 2-6 hours (GPU) / much longer (CPU)
- Evaluation: 5-10 minutes

**When to use:** When you want to run the complete pipeline from start to finish

---

### 5. **src/preprocess.py** - Data Preprocessing Only
Standalone preprocessing script.

```powershell
python src/preprocess.py
```

**What it does:**
- Loads metadata CSV and clinical Excel
- Scans CMMD folder for patient DICOMs
- Creates dataset inventory
- Generates train/validation split (80/20)
- Saves splits to `outputs/train_dataset.csv` and `outputs/val_dataset.csv`

**When to use:** When you only need to preprocess data without training

---

### 5. **src/train.py** - Model Training
Main training script.

```powershell
python src/train.py
```

**Current status:** Placeholder - needs model implementation  
**TODO:** Implement training loop with hybrid architecture

---

### 6. **src/evaluate.py** - Model Evaluation
Evaluation and visualization script.

```powershell
python src/evaluate.py
```

**Current status:** Placeholder - needs implementation  
**TODO:** Implement evaluation metrics and visualization

---

### 7. **src/model.py** - Model Architecture
Model definition file.

**Current status:** Placeholder function  
**TODO:** Implement hybrid ResNet50 + Swin Transformer + Metadata fusion architecture

---

## 📓 Jupyter Notebooks

### 8. **notebooks/exploratory_analysis.ipynb**
Interactive notebook for data exploration.

```powershell
jupyter notebook notebooks/exploratory_analysis.ipynb
```

**Includes:**
- Environment verification
- GPU testing
- Data loading examples
- Model testing templates

---

## 📚 Documentation Files

| File | Purpose |
|------|---------|
| **README.md** | Main project documentation |
| **SETUP_NOTES.md** | Python version compatibility and setup instructions |
| **DATA_ORGANIZATION_GUIDE.md** | Detailed dataset organization guide |
| **QUICK_REFERENCE.md** | This file - quick reference for all scripts |
| **requirements.txt** | Python package dependencies |
| **.gitignore** | Git ignore rules |

---

## 🔄 Typical Workflow

### First-Time Setup

```powershell
# 1. Fix Python version (if needed)
# See SETUP_NOTES.md - install Python 3.11

# 2. Set up environment
.\setup.ps1

# 3. Organize dataset
.\organize_dataset.ps1
# (Enter source path when prompted)

# 4. Verify everything
.\verify_dataset.ps1

# 5. Preprocess data
python src\preprocess.py

# 6. Explore data (optional)
jupyter notebook notebooks\exploratory_analysis.ipynb
```

### Development Workflow

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Edit model architecture
code src\model.py

# 3. Test changes
python src\train.py

# 4. Evaluate results
python src\evaluate.py
```

---

## ⚠️ Common Issues & Solutions

### Issue: Python 3.13 incompatibility
**Solution:** Install Python 3.11 (see SETUP_NOTES.md)

```powershell
# Remove current venv
Remove-Item -Recurse -Force .venv

# Create new with Python 3.11
py -3.11 -m venv .venv

# Reinstall packages
.\setup.ps1
```

### Issue: CMMD folder not found
**Solution:** Run organize_dataset.ps1

```powershell
.\organize_dataset.ps1
```

### Issue: TensorFlow can't detect GPU
**Solution:** Check CUDA installation

```powershell
# Test GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### Issue: Package import errors
**Solution:** Ensure packages are installed

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 📊 Expected Dataset Statistics

After proper organization:

| Metric | Expected Value |
|--------|---------------|
| **D1 patients** | ~1,428 (malignant) |
| **D2 patients** | ~749 (benign) |
| **Total patients** | ~2,177 |
| **DICOM files** | ~5,000+ |
| **Total size** | ~10-20 GB |

---

## 🎯 Key File Locations

```
D:\CMMD_Project\
├── data\
│   ├── metadata\              # CSV and Excel files
│   └── CMMD\                  # Patient DICOM folders
├── src\                       # Python source code
├── models\                    # Saved model weights
├── outputs\                   # Training results, logs
├── notebooks\                 # Jupyter notebooks
└── .venv\                     # Python virtual environment
```

---

## 💡 Pro Tips

1. **Always activate environment** before running Python scripts:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Use verify_dataset.ps1** to check setup before training

3. **Keep original dataset** - organize_dataset.ps1 copies (not moves) files

4. **Check outputs/** folder for generated CSVs and results

5. **Use Jupyter notebook** for interactive development and debugging

---

## 📖 Additional Resources

- **CMMD Dataset**: [TCIA](https://wiki.cancerimagingarchive.net/display/Public/CMMD)
- **TensorFlow GPU**: [Installation Guide](https://www.tensorflow.org/install/gpu)
- **Python 3.11**: [Download](https://www.python.org/downloads/)

---

**Last Updated**: November 9, 2025  
**Version**: 1.0  
**GPU**: NVIDIA RTX 3050 (CUDA-enabled)
