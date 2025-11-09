# ⚠️ IMPORTANT SETUP NOTE

## Python Version Compatibility Issue

Your system has **Python 3.13.5**, which is very recent. TensorFlow currently does not have pre-built wheels for Python 3.13 yet.

## ✅ Recommended Solutions:

### Option 1: Use Python 3.11 (Recommended)
1. Download and install Python 3.11 from: https://www.python.org/downloads/
2. Recreate virtual environment:
   ```powershell
   cd D:\CMMD_Project
   Remove-Item -Recurse -Force .venv
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Option 2: Use Conda (Also Recommended)
1. Install Miniconda or Anaconda
2. Create environment with Python 3.11:
   ```powershell
   conda create -n cmmd_env python=3.11
   conda activate cmmd_env
   pip install -r requirements.txt
   ```

### Option 3: Try TensorFlow 2.20 (Experimental)
TensorFlow 2.20 may support Python 3.13, but it's very new:
```powershell
.\.venv\Scripts\Activate.ps1
pip install tensorflow==2.20.0 keras transformers
```

## 📦 Package Installation Order
Once you have Python 3.11 set up:
```powershell
pip install tensorflow keras transformers opencv-python-headless pydicom scikit-learn pandas numpy tqdm matplotlib seaborn openpyxl
```

## 🎯 Testing GPU Setup
After successful installation:
```powershell
python src/train.py
```

This will verify TensorFlow can detect your RTX 3050 GPU.
