# src/preprocess.py
# CMMD Dataset Preprocessing Module
# Handles DICOM loading, metadata fusion, and data preparation

import os
import pandas as pd
import numpy as np
import pydicom
from pathlib import Path
from tqdm import tqdm
import cv2

class CMMMDataPreprocessor:
    """Preprocessor for CMMD breast cancer dataset"""
    
    def __init__(self, data_root='data'):
        """
        Initialize preprocessor
        
        Args:
            data_root: Root directory containing CMMD and metadata folders
        """
        self.data_root = Path(data_root)
        self.cmmd_path = self.data_root / 'CMMD'
        self.metadata_path = self.data_root / 'metadata'
        
        # Paths to metadata files
        self.metadata_csv = self.metadata_path / 'metadata.csv'
        self.clinical_xlsx = None
        
        # Find clinical Excel file
        xlsx_files = list(self.metadata_path.glob('*.xlsx'))
        if xlsx_files:
            self.clinical_xlsx = xlsx_files[0]
        
        # Loaded data
        self.metadata_df = None
        self.clinical_df = None
        
    def load_metadata(self):
        """Load CSV and Excel metadata"""
        print('📄 Loading metadata files...')
        
        # Load metadata CSV
        if self.metadata_csv.exists():
            self.metadata_df = pd.read_csv(self.metadata_csv)
            print(f'   ✅ Loaded metadata.csv: {len(self.metadata_df)} rows')
        else:
            print(f'   ⚠️  metadata.csv not found at {self.metadata_csv}')
            
        # Load clinical Excel
        if self.clinical_xlsx and self.clinical_xlsx.exists():
            self.clinical_df = pd.read_excel(self.clinical_xlsx)
            print(f'   ✅ Loaded clinical data: {len(self.clinical_df)} rows')
        else:
            print(f'   ⚠️  Clinical Excel not found at {self.metadata_path}')
            
        return self.metadata_df, self.clinical_df
    
    def load_dicom(self, dicom_path, target_size=(224, 224)):
        """
        Load and preprocess a single DICOM file
        
        Args:
            dicom_path: Path to DICOM file
            target_size: Target image size (height, width)
            
        Returns:
            Preprocessed image array
        """
        try:
            # Read DICOM
            dcm = pydicom.dcmread(dicom_path)
            image = dcm.pixel_array
            
            # Normalize to 0-255
            image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
            
            # Resize
            image = cv2.resize(image, target_size)
            
            # Convert to 3 channels for pretrained models
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                
            return image
            
        except Exception as e:
            print(f'   ❌ Error loading {dicom_path}: {e}')
            return None
    
    def scan_dataset(self):
        """Scan CMMD folder and create dataset inventory"""
        print('\n🔍 Scanning CMMD dataset...')
        
        if not self.cmmd_path.exists():
            print(f'   ❌ CMMD folder not found at {self.cmmd_path}')
            return None
            
        # Find all patient folders
        d1_folders = sorted(self.cmmd_path.glob('D1-*'))
        d2_folders = sorted(self.cmmd_path.glob('D2-*'))
        
        all_folders = list(d1_folders) + list(d2_folders)
        
        print(f'   📊 Found {len(d1_folders)} D1 patients (malignant)')
        print(f'   📊 Found {len(d2_folders)} D2 patients (benign)')
        
        # Count DICOM files
        dataset_info = []
        
        for patient_folder in tqdm(all_folders, desc='Scanning patients'):
            patient_id = patient_folder.name
            dicom_files = list(patient_folder.rglob('*.dcm'))
            
            if dicom_files:
                dataset_info.append({
                    'patient_id': patient_id,
                    'category': 'D1' if patient_id.startswith('D1') else 'D2',
                    'num_dicoms': len(dicom_files),
                    'dicom_paths': [str(f) for f in dicom_files]
                })
        
        dataset_df = pd.DataFrame(dataset_info)
        print(f'\n   ✅ Total patients with DICOMs: {len(dataset_df)}')
        print(f'   📦 Total DICOM files: {dataset_df["num_dicoms"].sum()}')
        
        return dataset_df
    
    def merge_metadata(self, dataset_df):
        """Merge DICOM inventory with clinical metadata"""
        print('\n🔗 Merging DICOM data with clinical metadata...')
        
        if self.metadata_df is None:
            print('    Metadata not loaded. Call load_metadata() first.')
            return dataset_df
            
        # TODO: Implement metadata merging logic based on patient IDs
        # This depends on the structure of your metadata.csv and clinical Excel
        
        print('     Metadata merging logic needs to be implemented')
        print('     Check column names in metadata files to map patient IDs')
        
        return dataset_df
    
    def create_train_val_split(self, dataset_df, val_split=0.2, random_state=42):
        """Create train/validation split"""
        from sklearn.model_selection import train_test_split
        
        train_df, val_df = train_test_split(
            dataset_df, 
            test_size=val_split, 
            random_state=random_state,
            stratify=dataset_df['category']  # Stratify by D1/D2
        )
        
        print(f'\n📊 Dataset Split:')
        print(f'   Train: {len(train_df)} patients')
        print(f'   Val:   {len(val_df)} patients')
        
        return train_df, val_df


def main():
    """Example usage"""
    print('🧩 CMMD Dataset Preprocessor\n')
    
    # Initialize preprocessor
    preprocessor = CMMMDataPreprocessor(data_root='data')
    
    # Load metadata
    metadata_df, clinical_df = preprocessor.load_metadata()
    
    # Scan dataset
    dataset_df = preprocessor.scan_dataset()
    
    if dataset_df is not None:
        # Create train/val split
        train_df, val_df = preprocessor.create_train_val_split(dataset_df)
        
        # Save to CSV for later use
        output_dir = Path('outputs')
        output_dir.mkdir(exist_ok=True)
        
        train_df.to_csv(output_dir / 'train_dataset.csv', index=False)
        val_df.to_csv(output_dir / 'val_dataset.csv', index=False)
        
        print(f'\n✅ Dataset splits saved to outputs/')
        print(f'   - train_dataset.csv')
        print(f'   - val_dataset.csv')
    
    print('\n✅ Preprocessing complete!')


if __name__ == '__main__':
    main()
