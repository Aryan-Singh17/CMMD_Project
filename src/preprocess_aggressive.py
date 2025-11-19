# =====================================================================
# Enhanced Preprocessing with Per-Class Augmentation
# Converts the notebook's Cell 6 preprocessing to local execution
# =====================================================================
"""
This script implements the balanced preprocessing from the notebook:
- CLAHE preprocessing for medical images
- Per-class augmentation to balance minority classes
- Target: ~1000 samples per class (80% of majority)
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import pydicom
import cv2
import albumentations as A
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# Configuration
# ============================================================================
IMG_SIZE = (224, 224)
BASE_PATH = "D:/CMMD_Project"
IMAGES_ROOT = os.path.join(BASE_PATH, "data", "CMMD")
METADATA_CSV = os.path.join(BASE_PATH, "data", "Metadata", "metadata.csv")
CLINICAL_XLSX = os.path.join(BASE_PATH, "data", "Metadata", "CMMD_clinicaldata_revision.xlsx")

EXPECTED_SUBTYPES = {
    "benign": 0, "benign ": 0, "Benign": 0, "BENIGN": 0,
    "HER2-enriched": 1, "HER2 Enriched": 1, "HER2_enriched": 1, "HER2": 1, "her2-enriched": 1,
    "Luminal A": 2, "Luminal A ": 2, "LUminAl A": 2, "Luminal A (ER+)": 2,
    "Luminal B": 3, "Luminal B ": 3,
    "triple negative": 4, "Triple Negative": 4, "TN": 4, "tn": 4, "triple-negative": 4
}
EXPECTED_NORMALIZED = {k.lower().strip(): v for k, v in EXPECTED_SUBTYPES.items()}

# ============================================================================
# Medical-Appropriate Augmentation Pipeline
# ============================================================================
print("Setting up AGGRESSIVE augmentation pipeline...")
train_augmentation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.Rotate(limit=15, p=0.4),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
    A.GaussNoise(var_limit=(10.0, 60.0), p=0.3),
    A.ElasticTransform(alpha=50, sigma=5, p=0.2),
    A.GridDistortion(p=0.2),
    A.OpticalDistortion(p=0.2)
])

# ============================================================================
# Enhanced DICOM Loading with CLAHE
# ============================================================================
def load_dicom_to_rgb_enhanced(path, size=IMG_SIZE, apply_clahe=True):
    """Load DICOM with CLAHE preprocessing (medical imaging standard)"""
    try:
        dic = pydicom.dcmread(path)
        img = dic.pixel_array.astype(np.float32)
        
        if img.max() == img.min():
            return None
        
        # Normalize to 0-1
        img = (img - img.min()) / (img.max() - img.min())
        
        # Apply STRONGER CLAHE for better contrast
        if apply_clahe:
            img_uint8 = (img * 255).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))  # Increased from 2.0
            img_uint8 = clahe.apply(img_uint8)
            img = img_uint8.astype(np.float32) / 255.0
        
        # Resize
        img_resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        
        # Convert to RGB
        if img_resized.ndim == 2:
            arr = np.stack([img_resized]*3, axis=-1)
        else:
            arr = img_resized
        
        return arr.astype(np.float32)
    except Exception as e:
        return None

# ============================================================================
# Main Preprocessing
# ============================================================================
def preprocess_with_augmentation():
    """Main preprocessing function with per-class augmentation"""
    
    print("="*80)
    print("ENHANCED PREPROCESSING WITH PER-CLASS AUGMENTATION")
    print("="*80)
    
    # Load metadata
    print("\n1️⃣  Loading metadata...")
    df_clin = pd.read_excel(CLINICAL_XLSX, engine='openpyxl')
    print(f"   Clinical data loaded: {len(df_clin)} records")
    
    # Build clinical lookup
    df_clin_lookup = {}
    for idx, row in df_clin.iterrows():
        try:
            case_id = str(row.iloc[0]).strip()
            df_clin_lookup[case_id] = row
        except:
            continue
    
    # Collect data
    print("\n2️⃣  Loading DICOM files...")
    X_images = []
    meta_E_vals = []
    meta_F_vals = []
    y_labels = []
    skipped_cases = 0
    total_dcms = 0
    
    class_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    class_names = ["Benign", "HER2", "Luminal A", "Luminal B", "TN"]
    
    top_level_dirs = sorted([d for d in os.listdir(IMAGES_ROOT) 
                            if os.path.isdir(os.path.join(IMAGES_ROOT, d))])
    
    print(f"   Found {len(top_level_dirs)} patient folders")
    
    for case_folder in tqdm(top_level_dirs, desc="   Processing"):
        case_path = os.path.join(IMAGES_ROOT, case_folder)
        
        # Find clinical data
        clin_row = df_clin_lookup.get(case_folder)
        if clin_row is None:
            clin_row = df_clin_lookup.get(case_folder.strip())
        if clin_row is None:
            matches = [k for k in df_clin_lookup.keys() if k and case_folder in k]
            if matches:
                clin_row = df_clin_lookup[matches[0]]
        
        if clin_row is None:
            skipped_cases += 1
            continue
        
        try:
            val_E = str(clin_row.iloc[4]).strip()
            val_F = str(clin_row.iloc[5]).strip()
            val_G = str(clin_row.iloc[6]).strip()
        except:
            skipped_cases += 1
            continue
        
        # Determine class label
        subtype_norm = val_G.lower().strip()
        if subtype_norm not in EXPECTED_NORMALIZED:
            if "luminal a" in subtype_norm:
                idx_label = 2
            elif "luminal b" in subtype_norm:
                idx_label = 3
            elif "her2" in subtype_norm:
                idx_label = 1
            elif "triple" in subtype_norm or "tn" in subtype_norm:
                idx_label = 4
            elif "benign" in subtype_norm or "benign" in val_F.lower():
                idx_label = 0
            else:
                skipped_cases += 1
                continue
        else:
            idx_label = EXPECTED_NORMALIZED[subtype_norm]
        
        # Load all DICOM files for this case
        for root, dirs, files in os.walk(case_path):
            for fname in files:
                if fname.lower().endswith(".dcm"):
                    dpath = os.path.join(root, fname)
                    total_dcms += 1
                    
                    arr = load_dicom_to_rgb_enhanced(dpath, size=IMG_SIZE)
                    if arr is None:
                        continue
                    
                    X_images.append(arr)
                    meta_E_vals.append(val_E)
                    meta_F_vals.append(val_F)
                    y_labels.append(idx_label)
                    class_counts[idx_label] += 1
    
    print(f"\n   Total DICOM files scanned: {total_dcms}")
    print(f"   Total samples collected: {len(X_images)}")
    print(f"   Skipped cases: {skipped_cases}")
    
    print(f"\n   Class distribution BEFORE augmentation:")
    for class_idx, count in class_counts.items():
        print(f"      {class_names[class_idx]:<15} {count:>5} samples ({count/len(X_images)*100:>5.1f}%)")
    
    # Per-class augmentation
    print("\n3️⃣  Applying per-class augmentation to balance dataset...")
    
    max_count = max(class_counts.values())
    target_count = int(max_count * 0.8)  # Target 80% of majority class
    
    print(f"   Majority class has {max_count} samples")
    print(f"   Target per class: {target_count} samples")
    
    X_images_augmented = X_images.copy()
    meta_E_augmented = meta_E_vals.copy()
    meta_F_augmented = meta_F_vals.copy()
    y_labels_augmented = y_labels.copy()
    
    for class_idx in range(5):
        current_count = class_counts[class_idx]
        if current_count < target_count:
            class_indices = [i for i, label in enumerate(y_labels) if label == class_idx]
            samples_needed = target_count - current_count
            
            print(f"   Augmenting {class_names[class_idx]:<15} +{samples_needed:>4} samples")
            
            for _ in tqdm(range(samples_needed), desc=f"      {class_names[class_idx]}", leave=False):
                idx = np.random.choice(class_indices)
                img = X_images[idx]
                
                # Convert to uint8 for augmentation
                img_uint8 = (img * 255).astype(np.uint8)
                
                # Apply augmentation
                augmented = train_augmentation(image=img_uint8)
                aug_img = augmented['image'].astype(np.float32) / 255.0
                
                X_images_augmented.append(aug_img)
                meta_E_augmented.append(meta_E_vals[idx])
                meta_F_augmented.append(meta_F_vals[idx])
                y_labels_augmented.append(y_labels[idx])
    
    print(f"\n   Dataset size after augmentation: {len(X_images_augmented)} (was {len(X_images)})")
    print(f"   Increase: +{len(X_images_augmented) - len(X_images)} samples")
    
    # Update to use augmented data
    X_images = X_images_augmented
    meta_E_vals = meta_E_augmented
    meta_F_vals = meta_F_augmented
    y_labels = y_labels_augmented
    
    # Verify balance
    print(f"\n   Class distribution AFTER augmentation:")
    final_counts = {}
    for class_idx in range(5):
        count = sum(1 for label in y_labels if label == class_idx)
        final_counts[class_idx] = count
        print(f"      {class_names[class_idx]:<15} {count:>5} samples ({count/len(y_labels)*100:>5.1f}%)")
    
    # Encode metadata
    print("\n4️⃣  Encoding metadata...")
    le_E = LabelEncoder()
    le_F = LabelEncoder()
    
    meta_E_enc = le_E.fit_transform(meta_E_vals)
    meta_F_enc = le_F.fit_transform(meta_F_vals)
    
    meta_E_norm = (meta_E_enc.astype(np.float32) / max(1, meta_E_enc.max()))
    meta_F_norm = (meta_F_enc.astype(np.float32) / max(1, meta_F_enc.max()))
    
    metadata_array = np.stack([meta_E_norm, meta_F_norm], axis=1)
    
    X_images_np = np.array(X_images, dtype=np.float32)
    y_np = np.array(y_labels, dtype=np.int32)
    
    print(f"   Final shapes:")
    print(f"      Images:   {X_images_np.shape}")
    print(f"      Metadata: {metadata_array.shape}")
    print(f"      Labels:   {y_np.shape}")
    
    # Convert to one-hot
    print("\n5️⃣  Converting labels to one-hot...")
    num_classes = 5
    y_onehot = to_categorical(y_np, num_classes=num_classes)
    
    # Split data
    print("\n6️⃣  Splitting data (70/15/15)...")
    X_temp, X_test, meta_temp, meta_test, y_temp, y_test = train_test_split(
        X_images_np, metadata_array, y_onehot, 
        test_size=0.15, random_state=42, stratify=y_np
    )
    
    val_relative = 0.15 / 0.85
    X_train, X_val, meta_train, meta_val, y_train, y_val = train_test_split(
        X_temp, meta_temp, y_temp, 
        test_size=val_relative, random_state=42, 
        stratify=np.argmax(y_temp, axis=1)
    )
    
    print(f"   Train: {X_train.shape[0]} samples ({X_train.shape[0]/len(y_labels)*100:.1f}%)")
    print(f"   Val:   {X_val.shape[0]} samples ({X_val.shape[0]/len(y_labels)*100:.1f}%)")
    print(f"   Test:  {X_test.shape[0]} samples ({X_test.shape[0]/len(y_labels)*100:.1f}%)")
    
    # Verify class balance in splits
    print("\n   Class balance verification:")
    for split_name, split_data in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        print(f"\n   {split_name}:")
        for class_idx in range(5):
            count = np.sum(np.argmax(split_data, axis=1) == class_idx)
            print(f"      {class_names[class_idx]:<15} {count:>4} samples")
    
    # Save preprocessed data with _augmented suffix
    print("\n7️⃣  Saving preprocessed data...")
    np.save(os.path.join(BASE_PATH, "X_train_augmented.npy"), X_train)
    np.save(os.path.join(BASE_PATH, "X_val_augmented.npy"), X_val)
    np.save(os.path.join(BASE_PATH, "X_test_augmented.npy"), X_test)
    np.save(os.path.join(BASE_PATH, "meta_train_augmented.npy"), meta_train)
    np.save(os.path.join(BASE_PATH, "meta_val_augmented.npy"), meta_val)
    np.save(os.path.join(BASE_PATH, "meta_test_augmented.npy"), meta_test)
    np.save(os.path.join(BASE_PATH, "y_train_augmented.npy"), y_train)
    np.save(os.path.join(BASE_PATH, "y_val_augmented.npy"), y_val)
    np.save(os.path.join(BASE_PATH, "y_test_augmented.npy"), y_test)
    
    print("\n   ✅ All data saved to: D:/CMMD_Project/*.npy")
    print("   Files created:")
    print("      - X_train_augmented.npy")
    print("      - X_val_augmented.npy")
    print("      - X_test_augmented.npy")
    print("      - meta_train_augmented.npy")
    print("      - meta_val_augmented.npy")
    print("      - meta_test_augmented.npy")
    print("      - y_train_augmented.npy")
    print("      - y_val_augmented.npy")
    print("      - y_test_augmented.npy")
    
    print("\n" + "="*80)
    print("✅ PREPROCESSING COMPLETE!")
    print("="*80)
    print("\n📊 Summary:")
    print(f"   Total samples: {len(y_labels)}")
    print(f"   Augmentation added: +{len(y_labels) - total_dcms} samples")
    print(f"   All classes now balanced (~{target_count} samples each)")
    print("\n🎯 Next step:")
    print("   Run: python src/train_optimized_resnet_final.py")
    print("="*80)

if __name__ == "__main__":
    preprocess_with_augmentation()
