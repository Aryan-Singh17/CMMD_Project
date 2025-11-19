"""
ENHANCED PREPROCESSING WITH AGGRESSIVE AUGMENTATION
Goal: Achieve 80%+ accuracy by creating high-quality balanced dataset
- Stronger CLAHE preprocessing
- More aggressive per-class augmentation
- Better feature quality
- Proper file naming for compatibility
"""

import os
import numpy as np
import pandas as pd
import pydicom as dicom
import cv2
from tqdm import tqdm
import albumentations as A
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# Configuration
# ============================================================================
BASE_PATH = "D:/CMMD_Project"
IMAGES_ROOT = os.path.join(BASE_PATH, "data", "CMMD")
METADATA_PATH = os.path.join(BASE_PATH, "data", "Metadata")
METADATA_CSV = os.path.join(METADATA_PATH, "metadata.csv")
CLINICAL_XLSX = os.path.join(METADATA_PATH, "CMMD_clinicaldata_revision.xlsx")

TARGET_SIZE = (224, 224)
RANDOM_SEED = 42

# Class mapping (comprehensive)
EXPECTED_SUBTYPES = {
    "benign": 0, "benign ": 0, "Benign": 0, "BENIGN": 0,
    "HER2-enriched": 1, "HER2 Enriched": 1, "HER2_enriched": 1, "HER2": 1, "her2-enriched": 1,
    "Luminal A": 2, "Luminal A ": 2, "LUminAl A": 2, "Luminal A (ER+)": 2,
    "Luminal B": 3, "Luminal B ": 3,
    "triple negative": 4, "Triple Negative": 4, "TN": 4, "tn": 4, "triple-negative": 4
}
EXPECTED_NORMALIZED = {k.lower().strip(): v for k, v in EXPECTED_SUBTYPES.items()}

print("="*80)
print("ENHANCED PREPROCESSING - TARGET: 80%+ ACCURACY")
print("="*80)
print(f"Base path: {BASE_PATH}")
print(f"Target size: {TARGET_SIZE}")
print(f"Random seed: {RANDOM_SEED}")

# ============================================================================
# Enhanced DICOM Loading with Strong CLAHE
# ============================================================================
def load_dicom_enhanced(dicom_path):
    """Load DICOM with enhanced CLAHE preprocessing"""
    try:
        ds = dicom.dcmread(dicom_path, force=True)
        img = ds.pixel_array.astype(np.float32)
        
        # Normalize to [0, 1]
        if img.max() > 0:
            img = (img - img.min()) / (img.max() - img.min())
        
        # Apply STRONG CLAHE for better contrast
        img_uint8 = (img * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))  # Increased from 2.0
        img_clahe = clahe.apply(img_uint8)
        
        # Convert to RGB
        img_rgb = cv2.cvtColor(img_clahe, cv2.COLOR_GRAY2RGB)
        
        # Resize
        img_resized = cv2.resize(img_rgb, TARGET_SIZE, interpolation=cv2.INTER_CUBIC)
        
        # Normalize back to [0, 1]
        img_final = img_resized.astype(np.float32) / 255.0
        
        return img_final
        
    except Exception as e:
        print(f"Error loading {dicom_path}: {e}")
        return None

# ============================================================================
# AGGRESSIVE Augmentation Pipeline
# ============================================================================
print("\n🔧 Setting up AGGRESSIVE augmentation...")

train_augmentation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),  # Added vertical flip
    A.Rotate(limit=15, p=0.4),  # Increased from 10 degrees
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.3),  # Added
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),  # Increased
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),  # Increased
    A.ElasticTransform(alpha=50, sigma=5, p=0.2),  # Increased
    A.GridDistortion(p=0.2),  # Added
    A.OpticalDistortion(p=0.2),  # Added
    A.Blur(blur_limit=3, p=0.1),  # Added slight blur
])

print("✅ Augmentation pipeline ready (10 transforms)")

# ============================================================================
# Load Metadata (CSV + XLSX)
# ============================================================================
print("\n📂 Loading metadata...")

# Load CSV metadata
metadata_df = pd.read_csv(METADATA_CSV)
print(f"   Loaded metadata.csv: {len(metadata_df)} records")

# Load clinical data
clinical_df = pd.read_excel(CLINICAL_XLSX)
print(f"   Loaded clinical XLSX: {len(clinical_df)} records")

# ============================================================================
# Load and Process DICOMs
# ============================================================================
print("\n📸 Loading DICOM files with ENHANCED preprocessing...")

X_images = []
X_metadata = []
y_labels = []

top_level_dirs = sorted([d for d in os.listdir(IMAGES_ROOT) 
                        if os.path.isdir(os.path.join(IMAGES_ROOT, d)) and d.startswith('D')])

print(f"Found {len(top_level_dirs)} patient folders")

skipped = 0

for case_folder in tqdm(top_level_dirs, desc="Processing"):
    case_path = os.path.join(IMAGES_ROOT, case_folder)
    
    # Match with clinical data
    patient_id = case_folder.replace('D', '')
    if '-' in patient_id:
        patient_id = patient_id.split('-')[0] + '-' + patient_id.split('-')[1]
    else:
        patient_id = patient_id[:1] + '-' + patient_id[1:].zfill(4)
    
    clinical_row = clinical_df[clinical_df['ID1'].str.strip() == patient_id.strip()]
    
    if clinical_row.empty:
        skipped += 1
        continue
    
    # Get classification
    classification_raw = str(clinical_row['classification'].values[0]).strip()
    classification_key = classification_raw.lower().strip()
    
    if classification_key not in EXPECTED_NORMALIZED:
        skipped += 1
        continue
    
    class_idx = EXPECTED_NORMALIZED[classification_key]
    
    # Get age from clinical data
    try:
        age = int(clinical_row['age'].values[0])
        age_encoded = 0 if age <= 50 else 1
    except:
        age_encoded = 0
    
    # Get abnormality from CSV metadata
    meta_rows = metadata_df[metadata_df['case_folder'] == case_folder]
    if not meta_rows.empty:
        abnormality = str(meta_rows.iloc[0]['abnormality'])
        abnormality_encoded = 0 if abnormality.lower() in ['mass', 'calcification'] else 1
    else:
        # Fallback to clinical data
        try:
            lr = str(clinical_row['LeftRight'].values[0]).strip().lower()
            abnormality_encoded = 0 if lr == 'l' else 1
        except:
            abnormality_encoded = 0
    
    # Load all DICOMs for this patient
    dicom_count = 0
    for root, dirs, files in os.walk(case_path):
        for file in files:
            if file.endswith('.dcm'):
                dicom_path = os.path.join(root, file)
                img = load_dicom_enhanced(dicom_path)
                
                if img is not None:
                    X_images.append(img)
                    X_metadata.append([age_encoded, abnormality_encoded])
                    y_labels.append(class_idx)
                    dicom_count += 1

print(f"\n✅ Loaded {len(X_images)} images")
print(f"⚠️  Skipped {skipped} cases")

# Convert to numpy
X_images = np.array(X_images, dtype=np.float32)
X_metadata = np.array(X_metadata, dtype=np.float32)
y_labels = np.array(y_labels, dtype=np.int32)

print(f"\nShapes:")
print(f"  Images: {X_images.shape}")
print(f"  Metadata: {X_metadata.shape}")
print(f"  Labels: {y_labels.shape}")

# ============================================================================
# Class Distribution BEFORE Augmentation
# ============================================================================
print("\n📊 Class distribution BEFORE augmentation:")
class_names = ["Benign", "HER2", "Luminal A", "Luminal B", "TN"]
class_counts = [np.sum(y_labels == i) for i in range(5)]

for i, (name, count) in enumerate(zip(class_names, class_counts)):
    print(f"   {name:<15} {count:>5} ({count/len(y_labels)*100:>5.1f}%)")

# ============================================================================
# AGGRESSIVE Per-Class Augmentation
# ============================================================================
print("\n🔄 Applying AGGRESSIVE per-class augmentation...")

majority_class_count = max(class_counts)
target_count = int(majority_class_count * 0.9)  # Increased from 0.8 to 0.9

print(f"   Majority class: {majority_class_count} samples")
print(f"   Target per class: {target_count} samples")

X_images_augmented = list(X_images)
X_metadata_augmented = list(X_metadata)
y_labels_augmented = list(y_labels)

for class_idx in range(5):
    class_mask = y_labels == class_idx
    class_count = class_mask.sum()
    
    if class_count < target_count:
        samples_needed = target_count - class_count
        print(f"   Augmenting {class_names[class_idx]:<15} + {samples_needed:>4} samples")
        
        # Get indices for this class
        class_indices = np.where(class_mask)[0]
        
        for _ in tqdm(range(samples_needed), desc=f"   {class_names[class_idx]}", leave=False):
            # Random sample from class
            idx = np.random.choice(class_indices)
            img = X_images[idx]
            meta = X_metadata[idx]
            
            # Convert to uint8 for augmentation
            img_uint8 = (img * 255).astype(np.uint8)
            
            # Apply augmentation
            augmented = train_augmentation(image=img_uint8)
            aug_img = augmented['image'].astype(np.float32) / 255.0
            
            # Add augmented sample
            X_images_augmented.append(aug_img)
            X_metadata_augmented.append(meta)
            y_labels_augmented.append(class_idx)

# Convert back to numpy
X_images_augmented = np.array(X_images_augmented, dtype=np.float32)
X_metadata_augmented = np.array(X_metadata_augmented, dtype=np.float32)
y_labels_augmented = np.array(y_labels_augmented, dtype=np.int32)

print(f"\n✅ Dataset size: {len(X_images)} → {len(X_images_augmented)}")
print(f"   Increase: +{len(X_images_augmented) - len(X_images)} samples")

# ============================================================================
# Class Distribution AFTER Augmentation
# ============================================================================
print("\n📊 Class distribution AFTER augmentation:")
for i, name in enumerate(class_names):
    count = np.sum(y_labels_augmented == i)
    print(f"   {name:<15} {count:>5} ({count/len(y_labels_augmented)*100:>5.1f}%)")

# ============================================================================
# One-Hot Encode Labels
# ============================================================================
print("\n🔢 One-hot encoding labels...")
y_onehot = np.zeros((len(y_labels_augmented), 5), dtype=np.float32)
for i, label in enumerate(y_labels_augmented):
    y_onehot[i, label] = 1.0

# ============================================================================
# Train/Val/Test Split (70/15/15)
# ============================================================================
print("\n✂️  Splitting data (70/15/15)...")

# First split: 70% train, 30% temp
X_train_img, X_temp_img, X_train_meta, X_temp_meta, y_train, y_temp = train_test_split(
    X_images_augmented, X_metadata_augmented, y_onehot,
    test_size=0.30, random_state=RANDOM_SEED, stratify=y_labels_augmented
)

# Second split: 15% val, 15% test from temp
X_val_img, X_test_img, X_val_meta, X_test_meta, y_val, y_test = train_test_split(
    X_temp_img, X_temp_meta, y_temp,
    test_size=0.50, random_state=RANDOM_SEED, stratify=np.argmax(y_temp, axis=1)
)

print(f"✅ Split complete:")
print(f"   Train: {len(X_train_img)} samples ({len(X_train_img)/len(X_images_augmented)*100:.1f}%)")
print(f"   Val:   {len(X_val_img)} samples ({len(X_val_img)/len(X_images_augmented)*100:.1f}%)")
print(f"   Test:  {len(X_test_img)} samples ({len(X_test_img)/len(X_images_augmented)*100:.1f}%)")

# Verify class balance in each split
print("\n📊 Class balance verification:")

for split_name, y_split in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    print(f"\n   {split_name}:")
    y_split_labels = np.argmax(y_split, axis=1)
    for i, name in enumerate(class_names):
        count = np.sum(y_split_labels == i)
        print(f"      {name:<15} {count:>5} samples")

# ============================================================================
# Save Files with Correct Naming Convention
# ============================================================================
print("\n💾 Saving preprocessed data...")

# Save with _augmented suffix for compatibility
np.save(os.path.join(BASE_PATH, "X_train_augmented.npy"), X_train_img)
np.save(os.path.join(BASE_PATH, "X_val_augmented.npy"), X_val_img)
np.save(os.path.join(BASE_PATH, "X_test_augmented.npy"), X_test_img)

np.save(os.path.join(BASE_PATH, "meta_train_augmented.npy"), X_train_meta)
np.save(os.path.join(BASE_PATH, "meta_val_augmented.npy"), X_val_meta)
np.save(os.path.join(BASE_PATH, "meta_test_augmented.npy"), X_test_meta)

np.save(os.path.join(BASE_PATH, "y_train_augmented.npy"), y_train)
np.save(os.path.join(BASE_PATH, "y_val_augmented.npy"), y_val)
np.save(os.path.join(BASE_PATH, "y_test_augmented.npy"), y_test)

print("\n✅ Files saved:")
print("   - X_train_augmented.npy")
print("   - X_val_augmented.npy")
print("   - X_test_augmented.npy")
print("   - meta_train_augmented.npy")
print("   - meta_val_augmented.npy")
print("   - meta_test_augmented.npy")
print("   - y_train_augmented.npy")
print("   - y_val_augmented.npy")
print("   - y_test_augmented.npy")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*80)
print("✅ ENHANCED PREPROCESSING COMPLETE!")
print("="*80)
print(f"📊 Total samples: {len(X_images_augmented)}")
print(f"🔄 Augmentation added: +{len(X_images_augmented) - len(X_images)} samples")
print(f"⚖️  All classes balanced to ~{target_count} samples")
print(f"🎯 Quality improvements:")
print(f"   - Strong CLAHE (clipLimit=3.0)")
print(f"   - 10 augmentation transforms")
print(f"   - 90% balance target (increased from 80%)")
print(f"   - Cubic interpolation for resizing")
print("\n🚀 Ready for training!")
print(f"   Run: python src/train_with_swin_transformer.py")
print("="*80)
