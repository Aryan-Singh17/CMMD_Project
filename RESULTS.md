# 🎯 CMMD Breast Cancer Classification - Training Results

## 📊 Model Performance Summary

### Final Test Set Metrics

```
======================================================================
📊 FINAL TEST SET METRICS
======================================================================
Accuracy:       0.6373 (63.73%)
Precision:      0.4262
Recall:         0.4047
Specificity:    0.8871
F1-Score:       0.3503
ROC-AUC:        0.7754
======================================================================
```

### Confusion Matrix

```
                Predicted
              Ben  HER2  LumA  LumB   TN
Actual  Ben  [168    0     0     0    0]
        HER2 [  0    1     1    78    0]
        LumA [  0    1     3    86    0]
        LumB [  0    2     2   218    1]
        TN   [  0    0     2    49    0]
```

### Per-Class Performance

| Class            | Precision | Recall  | F1-Score | Support |
|------------------|-----------|---------|----------|---------|
| Benign           | 1.0000    | 1.0000  | 1.0000   | 168     |
| HER2-enriched    | 0.2500    | 0.0125  | 0.0238   | 80      |
| Luminal A        | 0.3750    | 0.0333  | 0.0612   | 90      |
| Luminal B        | 0.5058    | 0.9776  | 0.6667   | 223     |
| Triple Negative  | 0.0000    | 0.0000  | 0.0000   | 51      |
| **Macro Avg**    | **0.4262**| **0.4047**| **0.3503**| 612  |
| **Weighted Avg** | **0.5466**| **0.6373**| **0.5295**| 612  |

---

## 🏗️ Model Architecture

**Model Type:** ResNet50 + Metadata Fusion

### Components:
1. **ResNet50 Branch**
   - Pre-trained on ImageNet
   - 40 trainable layers (fine-tuned)
   - Global Average Pooling
   - Dense layers: 512 → 256

2. **Metadata Branch**
   - Input: 2 clinical features (Age, Laterality)
   - Dense layers: 64 → 32

3. **Fusion Network**
   - Concatenation of ResNet50 + Metadata
   - Dense layers: 512 → 256 → 128 → 5 (softmax)
   - Batch Normalization + Dropout for regularization

---

## 📈 Training Configuration

- **Dataset:** CMMD (Chinese Mammography Database)
- **Total Samples:** 4,080 DICOM images
- **Train/Val/Test Split:** 70% / 15% / 15%
- **Image Size:** 224×224×3
- **Batch Size:** 16
- **Epochs:** 30 (with early stopping)
- **Optimizer:** Adam (lr=1e-4, gradient clipping)
- **Loss:** Categorical Crossentropy (label smoothing=0.1)
- **Class Weights:** Balanced for imbalanced dataset

---

## 📁 Output Files Generated

### Model Files
- ✅ `final_resnet_model.keras` - Full trained model
- ✅ `best_resnet_model.weights.h5` - Best model weights

### Visualizations
- ✅ `training_history_resnet.png` - Training/Validation curves
- ✅ `roc_curves_resnet.png` - ROC curves for all 5 classes
- ✅ `confusion_matrix_resnet.png` - Confusion matrix heatmap

### Data Files
- ✅ `test_predictions_resnet.npy` - Model predictions on test set
- ✅ Preprocessed data: `X_train_images.npy`, `X_val_images.npy`, etc.

### Reports
- ✅ `model_evaluation_report_resnet.txt` - Detailed evaluation report

---

## 🔍 Key Observations

### Strengths:
1. **Perfect Benign Classification** - 100% precision and recall on benign cases
2. **High Specificity** - 88.71% overall specificity (low false positive rate)
3. **Strong Luminal B Detection** - 97.76% recall (correctly identifies most Luminal B cases)
4. **Good ROC-AUC** - 0.7754 indicates decent overall discriminative ability

### Challenges:
1. **Class Imbalance Impact** - Smaller classes (HER2-enriched, Triple Negative) show poor performance
2. **Luminal B Bias** - Model tends to over-predict Luminal B class (most common subtype)
3. **Triple Negative Detection** - 0% precision/recall (needs more training samples)
4. **HER2-enriched Confusion** - Often misclassified as Luminal B

### Recommendations:
1. **Data Augmentation** - Generate synthetic samples for minority classes
2. **Advanced Architectures** - Consider Swin Transformer or ViT for better feature extraction
3. **Ensemble Methods** - Combine multiple models for improved robustness
4. **Focal Loss** - Use focal loss to handle extreme class imbalance
5. **External Validation** - Test on additional datasets for generalization

---

## 🖥️ System Information

- **Hardware:** NVIDIA RTX 3050 GPU (CPU fallback used in this run)
- **Software:** TensorFlow 2.20.0, Python 3.11.0
- **OS:** Windows
- **Training Time:** ~2-6 hours (CPU mode)

---

## 📊 Training History

The training process included:
- Real-time monitoring of accuracy, loss, AUC, precision, and recall
- Model checkpoint saving at best validation AUC
- Learning rate reduction on plateau
- Early stopping to prevent overfitting
- TensorBoard logging for detailed analysis

---

## 🚀 Future Improvements

1. **GPU Acceleration** - Enable CUDA for 10-20x faster training
2. **Hybrid Architecture** - Add Swin Transformer branch (pending Keras 3 compatibility)
3. **Multi-Scale Features** - Process images at multiple resolutions
4. **Clinical Feature Engineering** - Incorporate more metadata (tumor size, patient history)
5. **Cross-Validation** - Implement k-fold CV for robust evaluation
6. **Explainability** - Add Grad-CAM for model interpretation

---

*Generated on: November 9, 2025*  
*Model trained on CMMD dataset for breast cancer subtype classification*
