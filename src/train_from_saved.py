# =====================================================================
# 🚀 CMMD Breast Cancer - Train from Saved .npy Files
# =====================================================================
# This script loads preprocessed data and trains the hybrid model
# =====================================================================

import os
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# ✅ Set base paths
# ============================================================================
base_path = "D:/CMMD_Project"

print("\n" + "="*70)
print("📁 LOADING PREPROCESSED DATA")
print("="*70)

# Load preprocessed data
X_train = np.load(os.path.join(base_path, "X_train_images.npy"))
X_val = np.load(os.path.join(base_path, "X_val_images.npy"))
X_test = np.load(os.path.join(base_path, "X_test_images.npy"))

meta_train = np.load(os.path.join(base_path, "X_train_metadata.npy"))
meta_val = np.load(os.path.join(base_path, "X_val_metadata.npy"))
meta_test = np.load(os.path.join(base_path, "X_test_metadata.npy"))

y_train = np.load(os.path.join(base_path, "y_train.npy"))
y_val = np.load(os.path.join(base_path, "y_val.npy"))
y_test = np.load(os.path.join(base_path, "y_test.npy"))

print(f"✅ Train: {X_train.shape[0]} samples")
print(f"✅ Val: {X_val.shape[0]} samples")
print(f"✅ Test: {X_test.shape[0]} samples")
print("="*70 + "\n")

# =====================================================================
# 🎮 GPU Configuration
# =====================================================================
import tensorflow as tf
print("\n" + "="*70)
print("🎮 GPU CONFIGURATION")
print("="*70)
print(f"TensorFlow version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPUs detected: {len(gpus)}")
    for gpu in gpus:
        print(f"   • {gpu.name}")
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"   ✅ Memory growth enabled for {gpu.name}")
        except RuntimeError as e:
            print(f"   ⚠️  {e}")
else:
    print("⚠️  No GPU detected - will use CPU (slower)")
print("="*70 + "\n")

# ============================================================================
# ✅ Import required libraries
# ============================================================================
import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from sklearn.utils.class_weight import compute_class_weight

# 🔥 CRITICAL: Import Transformers library for Swin
from transformers import TFSwinModel, SwinConfig

print("\n✅ All libraries imported successfully!")

# Set seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# ✅ RESNET + PRETRAINED SWIN TRANSFORMER
# ============================================================================
def create_enhanced_hybrid_model(num_classes=5):
    """
    Hybrid Model: ResNet50 + Pretrained Swin Transformer
    Using microsoft/swin-tiny-patch4-window7-224
    """

    # 1️⃣ ResNet50 Branch
    resnet_input = keras.Input(shape=(224, 224, 3), name="resnet_input")

    resnet_base = keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_tensor=resnet_input,
        pooling=None
    )

    # Fine-tune last 40 layers
    for layer in resnet_base.layers[:-40]:
        layer.trainable = False

    resnet_features = resnet_base.output
    x_resnet = layers.GlobalAveragePooling2D()(resnet_features)
    x_resnet = layers.BatchNormalization()(x_resnet)
    x_resnet = layers.Dense(512, activation="relu")(x_resnet)
    x_resnet = layers.Dropout(0.5)(x_resnet)
    x_resnet = layers.Dense(256, activation="relu")(x_resnet)
    x_resnet = layers.Dropout(0.4)(x_resnet)

    # 2️⃣ Swin Transformer - Using Pretrained Model
    swin_input = keras.Input(shape=(224, 224, 3), name="swin_input")

    print("📥 Loading pretrained Swin Transformer...")
    print("   Model: microsoft/swin-tiny-patch4-window7-224")
    print("   This will download ~112MB on first run (cached for future use)")

    # Load pretrained Swin model from HuggingFace
    try:
        swin_model = TFSwinModel.from_pretrained(
            "microsoft/swin-tiny-patch4-window7-224",
            from_pt=False  # Use TensorFlow weights
        )
        print("✅ Swin Transformer loaded successfully!")
    except Exception as e:
        print(f"⚠️  Error loading pretrained model: {e}")
        print("   Falling back to from_pt=True (will convert PyTorch weights)")
        swin_model = TFSwinModel.from_pretrained(
            "microsoft/swin-tiny-patch4-window7-224",
            from_pt=True
        )

    # Make trainable for fine-tuning
    swin_model.trainable = True

    # Wrapper layer to convert Keras tensor to TF tensor
    class SwinWrapper(layers.Layer):
        def __init__(self, swin_model, **kwargs):
            super().__init__(**kwargs)
            self.swin_model = swin_model
        
        def call(self, inputs, training=False):
            # Convert to TF tensor if needed
            inputs_tf = tf.convert_to_tensor(inputs)
            swin_output = self.swin_model(inputs_tf, training=training)
            return swin_output.last_hidden_state
    
    # Process through Swin with wrapper
    swin_wrapper = SwinWrapper(swin_model)
    x_swin = swin_wrapper(swin_input, training=True)

    x_swin = layers.GlobalAveragePooling1D()(x_swin)
    x_swin = layers.BatchNormalization()(x_swin)
    x_swin = layers.Dense(512, activation="relu")(x_swin)
    x_swin = layers.Dropout(0.5)(x_swin)
    x_swin = layers.Dense(256, activation="relu")(x_swin)
    x_swin = layers.Dropout(0.4)(x_swin)

    # 3️⃣ Metadata Branch
    meta_input = keras.Input(shape=(2,), name="meta_input")
    x_meta = layers.Dense(64, activation="relu")(meta_input)
    x_meta = layers.BatchNormalization()(x_meta)
    x_meta = layers.Dropout(0.3)(x_meta)
    x_meta = layers.Dense(32, activation="relu")(x_meta)

    # 4️⃣ Fusion
    combined = layers.Concatenate()([x_resnet, x_swin, x_meta])
    x = layers.Dense(512, activation="relu")(combined)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    output = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(
        inputs=[resnet_input, swin_input, meta_input],
        outputs=output,
        name="ResNet_Swin_Hybrid"
    )

    return model

# Create model
print("\n" + "="*70)
print("🔨 CREATING RESNET + SWIN TRANSFORMER HYBRID")
print("="*70)

model = create_enhanced_hybrid_model(num_classes=5)

print("\n✅ Model created successfully!")
print(f"📊 Total Parameters: {model.count_params():,}")
print("\n" + "="*70)
print("📋 MODEL ARCHITECTURE")
print("="*70)
print("✓ ResNet50: Pretrained CNN (40 trainable layers)")
print("✓ Swin Transformer: Pretrained (microsoft/swin-tiny)")
print("✓ Metadata: Clinical features (2 inputs)")
print("✓ Fusion: Deep neural network")
print("="*70)
model.summary()

# ✅ Calculate Class Weights
# ============================================================================
y_train_labels = np.argmax(y_train, axis=1)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train_labels),
    y=y_train_labels
)
class_weights_dict = dict(enumerate(class_weights))
print("\n📊 Class Weights:", class_weights_dict)

# ✅ Compile Model with Advanced Settings
# ============================================================================
initial_learning_rate = 1e-4

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=initial_learning_rate,
        clipnorm=1.0
    ),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=[
        'accuracy',
        keras.metrics.AUC(name='auc', multi_label=False),
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall')
    ]
)

print("\n✅ Model compiled with optimized settings!")

# ✅ Setup Callbacks for Training
# ============================================================================
checkpoint_path = os.path.join(base_path, "best_hybrid_model.weights.h5")

callbacks = [
    ModelCheckpoint(
        filepath=checkpoint_path,
        save_best_only=True,
        save_weights_only=True,
        monitor='val_auc',
        mode='max',
        verbose=1,
        save_freq='epoch'
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1,
        mode='min'
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1,
        mode='min'
    ),
    keras.callbacks.TensorBoard(
        log_dir=os.path.join(base_path, 'logs'),
        histogram_freq=1
    )
]

print("\n✅ Callbacks configured!")
print(f"📁 Best model will be saved to: {checkpoint_path}")

# ✅ Train the Model
# ============================================================================
print("\n" + "="*70)
print("🚀 STARTING TRAINING - OPTIMIZED HYBRID MODEL")
print("="*70)
print("⚙️  Training Configuration:")
print(f"   • Epochs: 30")
print(f"   • Batch Size: 16")
print(f"   • Initial Learning Rate: {initial_learning_rate}")
print(f"   • Label Smoothing: 0.1")
print(f"   • Optimizer: Adam with gradient clipping")
print("="*70 + "\n")

history = model.fit(
    [X_train, X_train, meta_train],
    y_train,
    validation_data=([X_val, X_val, meta_val], y_val),
    batch_size=16,
    epochs=30,
    class_weight=class_weights_dict,
    callbacks=callbacks,
    verbose=1
)

print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)
print(f"📁 Best weights saved to: {checkpoint_path}")

# ✅ Load Best Model and Evaluate
# ============================================================================
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

print("\n" + "="*70)
print("📊 EVALUATING MODEL ON TEST SET")
print("="*70)

model.load_weights(checkpoint_path)
print("✅ Best model weights loaded!")

print("\n🔮 Generating predictions on test set...")
y_score = model.predict(
    [X_test, X_test, meta_test],
    verbose=1,
    batch_size=16
)
y_pred = np.argmax(y_score, axis=1)
y_true = np.argmax(y_test, axis=1)

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

# Specificity calculation
cm = confusion_matrix(y_true, y_pred)
specificity_list = []
for i in range(5):
    tn = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
    fp = np.sum(cm[:, i]) - cm[i, i]
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    specificity_list.append(spec)
specificity = np.mean(specificity_list)

# ROC-AUC
try:
    roc_auc = roc_auc_score(y_test, y_score, multi_class='ovr')
except Exception as e:
    print(f"⚠️  ROC-AUC calculation warning: {e}")
    roc_auc = 0.0

subtypes = ["Benign", "HER2-enriched", "Luminal A", "Luminal B", "Triple Negative"]

print("\n" + "="*70)
print("📊 FINAL TEST SET METRICS")
print("="*70)
print(f"Accuracy:       {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision:      {precision:.4f}")
print(f"Recall:         {recall:.4f}")
print(f"Specificity:    {specificity:.4f}")
print(f"F1-Score:       {f1:.4f}")
print(f"ROC-AUC:        {roc_auc:.4f}")
print("="*70)

print("\n📋 Confusion Matrix:")
print(cm)

print("\n📈 Per-Class Metrics:")
print(classification_report(y_true, y_pred, target_names=subtypes, digits=4))

np.save(os.path.join(base_path, "test_predictions.npy"), y_score)
print(f"\n💾 Predictions saved to: {base_path}/test_predictions.npy")

# ✅ Plot Training History
# ============================================================================
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

print("\n📊 Plotting training history...")

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2.5, color='#2E86AB')
axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2.5, color='#A23B72')
axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Epoch', fontsize=12)
axes[0, 0].set_ylabel('Accuracy', fontsize=12)
axes[0, 0].legend(fontsize=11)
axes[0, 0].grid(alpha=0.3, linestyle='--')

axes[0, 1].plot(history.history['loss'], label='Train Loss', linewidth=2.5, color='#2E86AB')
axes[0, 1].plot(history.history['val_loss'], label='Val Loss', linewidth=2.5, color='#A23B72')
axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Epoch', fontsize=12)
axes[0, 1].set_ylabel('Loss', fontsize=12)
axes[0, 1].legend(fontsize=11)
axes[0, 1].grid(alpha=0.3, linestyle='--')

axes[1, 0].plot(history.history['auc'], label='Train AUC', linewidth=2.5, color='#2E86AB')
axes[1, 0].plot(history.history['val_auc'], label='Val AUC', linewidth=2.5, color='#A23B72')
axes[1, 0].set_title('Model AUC-ROC', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Epoch', fontsize=12)
axes[1, 0].set_ylabel('AUC', fontsize=12)
axes[1, 0].legend(fontsize=11)
axes[1, 0].grid(alpha=0.3, linestyle='--')

axes[1, 1].plot(history.history['precision'], label='Train Precision', linewidth=2.5, color='#2E86AB')
axes[1, 1].plot(history.history['val_precision'], label='Val Precision', linewidth=2.5, color='#A23B72')
axes[1, 1].plot(history.history['recall'], label='Train Recall', linewidth=2.5, color='#F18F01', linestyle='--')
axes[1, 1].plot(history.history['val_recall'], label='Val Recall', linewidth=2.5, color='#C73E1D', linestyle='--')
axes[1, 1].set_title('Precision & Recall', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Epoch', fontsize=12)
axes[1, 1].set_ylabel('Score', fontsize=12)
axes[1, 1].legend(fontsize=10)
axes[1, 1].grid(alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(os.path.join(base_path, 'training_history.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✅ Training history plot saved!")

# ✅ Plot ROC Curves
# ============================================================================
from sklearn.metrics import roc_curve, auc
from itertools import cycle

print("\n📈 Plotting ROC curves...")

plt.figure(figsize=(10, 8))
colors = cycle(['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])

fpr, tpr, roc_auc_per_class = {}, {}, {}

for i, color in zip(range(5), colors):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
    roc_auc_per_class[i] = auc(fpr[i], tpr[i])
    plt.plot(fpr[i], tpr[i], color=color, lw=2.5,
             label=f'{subtypes[i]} (AUC = {roc_auc_per_class[i]:.3f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier', alpha=0.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=13, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=13, fontweight='bold')
plt.title('ROC Curves - Optimized Hybrid Model\n(ResNet50 + Swin Transformer + Metadata)',
          fontsize=15, fontweight='bold')
plt.legend(loc="lower right", fontsize=11, framealpha=0.9)
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(os.path.join(base_path, 'roc_curves.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✅ ROC curves saved!")

# ✅ Plot Confusion Matrix Heatmap
# ============================================================================
import seaborn as sns

print("\n🔥 Plotting confusion matrix...")

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu',
            xticklabels=subtypes, yticklabels=subtypes,
            cbar_kws={'label': 'Count'},
            linewidths=1, linecolor='gray',
            annot_kws={'size': 12, 'weight': 'bold'})
plt.title('Confusion Matrix - Optimized Hybrid Model\n(ResNet50 + Swin Transformer + Metadata)',
          fontsize=15, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=13, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=13, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(base_path, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
plt.close()

print("✅ Confusion matrix saved!")

# ✅ Save Model
# ============================================================================
print("\n" + "="*70)
print("💾 SAVING MODEL")
print("="*70)

model_save_path = os.path.join(base_path, "final_optimized_model.keras")
model.save(model_save_path)
print(f"✅ Full model saved to: {model_save_path}")

# ✅ Create Summary Report
# ============================================================================
print("\n" + "="*70)
print("📋 GENERATING SUMMARY REPORT")
print("="*70)

report_path = os.path.join(base_path, "model_evaluation_report.txt")

with open(report_path, 'w') as f:
    f.write("="*70 + "\n")
    f.write("OPTIMIZED HYBRID MODEL - EVALUATION REPORT\n")
    f.write("ResNet50 + Swin Transformer + Metadata Fusion\n")
    f.write("="*70 + "\n\n")

    f.write("MODEL CONFIGURATION:\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total Parameters: {model.count_params():,}\n")
    f.write(f"Architecture: Hybrid (CNN + Transformer + Metadata)\n")
    f.write(f"Image Size: 224x224x3\n")
    f.write(f"Number of Classes: 5\n")
    f.write(f"Classes: {', '.join(subtypes)}\n\n")

    f.write("TEST SET PERFORMANCE:\n")
    f.write("=" * 70 + "\n")
    f.write(f"Accuracy:       {accuracy:.4f} ({accuracy*100:.2f}%)\n")
    f.write(f"Precision:      {precision:.4f}\n")
    f.write(f"Recall:         {recall:.4f}\n")
    f.write(f"Specificity:    {specificity:.4f}\n")
    f.write(f"F1-Score:       {f1:.4f}\n")
    f.write(f"ROC-AUC:        {roc_auc:.4f}\n\n")

    f.write("CONFUSION MATRIX:\n")
    f.write("-" * 70 + "\n")
    f.write(np.array2string(cm, separator=', '))
    f.write("\n\n")

    f.write("DETAILED CLASSIFICATION REPORT:\n")
    f.write("-" * 70 + "\n")
    f.write(classification_report(y_true, y_pred, target_names=subtypes, digits=4))

print(f"✅ Summary report saved to: {report_path}")

# ✅ Final Summary
print("\n" + "="*70)
print("🎉 PIPELINE COMPLETE!")
print("="*70)
print("📁 Output Files:")
print(f"   • Model: {model_save_path}")
print(f"   • Weights: {checkpoint_path}")
print(f"   • Training History: {base_path}/training_history.png")
print(f"   • ROC Curves: {base_path}/roc_curves.png")
print(f"   • Confusion Matrix: {base_path}/confusion_matrix.png")
print(f"   • Report: {report_path}")
print("="*70)
