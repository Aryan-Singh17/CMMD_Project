# CMMD Project (Local Version)

This project implements a **hybrid ResNet50 + Swin Transformer + Metadata Fusion model** 
for breast cancer subtype classification using the CMMD dataset.

## 📂 Project Structure
- `src/` — Python source files (model, train, evaluate, preprocess)
- `data/` — DICOM and metadata files
- `notebooks/` — Jupyter notebooks
- `models/` — Saved models and weights
- `outputs/` — Training logs, plots, and evaluation results

## ⚙️ Environment Setup
1. Activate environment:
```powershell
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:
```powershell
pip install -r requirements.txt
```

3. Run quick GPU test:
```powershell
python src/train.py
```

## 🎯 Hardware Requirements
- **GPU**: NVIDIA RTX 3050 (or compatible CUDA-enabled GPU)
- **CUDA**: Compatible with TensorFlow 2.16+
- **RAM**: 8GB+ recommended

## � Dataset Organization

Before training, organize your CMMD dataset:

```powershell
# Run the auto-organization script
.\organize_dataset.ps1
```

This will automatically:
- Find your metadata.csv and clinical Excel files
- Copy CMMD folder with all D1/D2 patient DICOMs
- Organize into proper structure under `data/`

**For detailed instructions**, see [DATA_ORGANIZATION_GUIDE.md](DATA_ORGANIZATION_GUIDE.md)

## 📝 Next Steps

### 1. Fix Python Version (if needed)
- Check `SETUP_NOTES.md` for Python 3.11 installation
- TensorFlow requires Python 3.11 or lower

### 2. Install Dependencies
```powershell
.\setup.ps1
# OR manually:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Organize Dataset
```powershell
.\organize_dataset.ps1
```

### 4. Preprocess Data
```powershell
python src\preprocess.py
```

### 5. Implement Model
- Edit `src/model.py` with your hybrid ResNet50 + Swin Transformer architecture

### 6. Train Model
```powershell
python src\train.py
```

### 7. Evaluate Results
```powershell
python src\evaluate.py
```
