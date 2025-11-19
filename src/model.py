# src/model.py
# =====================================================================
# 🏗️ CMMD Model Architecture Definitions
# =====================================================================
# Production-ready model architectures with complete implementations
# =====================================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model


def build_resnet_metadata_model(num_classes=5, input_shape=(224, 224, 3)):
    """
    ResNet50 + Metadata Fusion Model (Original Implementation)
    
    Architecture:
    1. ResNet50 branch: Pretrained ImageNet → Fine-tune 40 layers → GAP → Dense
    2. Metadata branch: Age + Laterality → Dense layers
    3. Fusion: Concatenate → Dense → Output
    
    Args:
        num_classes (int): Number of output classes (default: 5)
        input_shape (tuple): Input image shape (default: 224x224x3)
    
    Returns:
        keras.Model: Compiled model ready for training
    """
    
    # ========== IMAGE BRANCH ==========
    image_input = keras.Input(shape=input_shape, name="image_input")
    
    # Load pretrained ResNet50
    resnet_base = keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_tensor=image_input,
        pooling=None
    )
    
    # Fine-tune last 40 layers
    for layer in resnet_base.layers[:-40]:
        layer.trainable = False
    
    # Global Average Pooling
    x = layers.GlobalAveragePooling2D()(resnet_base.output)
    
    # Dense layers for image features
    x_image = layers.BatchNormalization()(x)
    x_image = layers.Dense(512, activation='relu')(x_image)
    x_image = layers.Dropout(0.4)(x_image)
    x_image = layers.Dense(256, activation='relu')(x_image)
    x_image = layers.Dropout(0.3)(x_image)
    
    # ========== METADATA BRANCH ==========
    meta_input = keras.Input(shape=(2,), name="meta_input")
    
    # Process metadata (age, laterality)
    x_meta = layers.Dense(64, activation='relu')(meta_input)
    x_meta = layers.Dropout(0.3)(x_meta)
    x_meta = layers.Dense(32, activation='relu')(x_meta)
    
    # ========== FUSION ==========
    combined = layers.Concatenate()([x_image, x_meta])
    
    # Fusion layers
    x = layers.Dense(512, activation='relu')(combined)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    
    # Output layer
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(
        inputs=[image_input, meta_input],
        outputs=output,
        name="ResNet50_Metadata_Model"
    )
    
    return model


def build_improved_attention_model(num_classes=5, input_shape=(224, 224, 3)):
    """
    Enhanced ResNet50 with Attention Mechanisms + Metadata
    
    Improvements over baseline:
    1. Spatial Attention: Learns which image regions are important
    2. Channel Attention (SE): Learns which feature channels matter
    3. Multi-scale pooling: Both average and max pooling
    4. Deeper metadata fusion: 128→64→32 layers
    5. Residual connections: Better gradient flow
    
    Args:
        num_classes (int): Number of output classes (default: 5)
        input_shape (tuple): Input image shape (default: 224x224x3)
    
    Returns:
        keras.Model: Advanced model with attention mechanisms
    """
    
    # ========== IMAGE BRANCH ==========
    image_input = keras.Input(shape=input_shape, name="image_input")
    
    resnet_base = keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_tensor=image_input,
        pooling=None
    )
    
    # Fine-tune more layers (60 vs 40)
    for layer in resnet_base.layers[:-60]:
        layer.trainable = False
    
    x = resnet_base.output
    
    # ===== CHANNEL ATTENTION (Squeeze-and-Excitation) =====
    def squeeze_excitation_block(input_tensor, ratio=16):
        """
        SE Block: Learns to weight each feature channel
        Why: Some channels are more important for classification
        """
        channels = input_tensor.shape[-1]
        
        # Squeeze: Global context
        se = layers.GlobalAveragePooling2D()(input_tensor)
        
        # Excitation: Learn channel weights
        se = layers.Dense(channels // ratio, activation='relu')(se)
        se = layers.Dense(channels, activation='sigmoid')(se)
        
        # Scale: Apply weights to channels
        se = layers.Reshape((1, 1, channels))(se)
        return layers.Multiply()([input_tensor, se])
    
    x = squeeze_excitation_block(x)
    
    # ===== SPATIAL ATTENTION =====
    def spatial_attention_block(input_tensor):
        """
        Spatial Attention: Learns which image regions to focus on
        Why: Not all parts of mammogram are equally important
        """
        # Pool across channels
        avg_pool = layers.Lambda(lambda x: keras.backend.mean(x, axis=-1, keepdims=True))(input_tensor)
        max_pool = layers.Lambda(lambda x: keras.backend.max(x, axis=-1, keepdims=True))(input_tensor)
        
        concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
        
        # Generate attention map
        attention = layers.Conv2D(1, kernel_size=7, padding='same', activation='sigmoid')(concat)
        
        return layers.Multiply()([input_tensor, attention])
    
    x = spatial_attention_block(x)
    
    # Multi-scale pooling (both average and max)
    gap = layers.GlobalAveragePooling2D()(x)
    gmp = layers.GlobalMaxPooling2D()(x)
    x_image = layers.Concatenate()([gap, gmp])
    
    # Dense layers with regularization
    x_image = layers.BatchNormalization()(x_image)
    x_image = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x_image)
    x_image = layers.Dropout(0.5)(x_image)
    x_image = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x_image)
    x_image = layers.Dropout(0.4)(x_image)
    
    # ========== METADATA BRANCH ==========
    meta_input = keras.Input(shape=(2,), name="meta_input")
    
    # Deeper processing for clinical features
    x_meta = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(meta_input)
    x_meta = layers.BatchNormalization()(x_meta)
    x_meta = layers.Dropout(0.3)(x_meta)
    x_meta = layers.Dense(64, activation='relu')(x_meta)
    x_meta = layers.BatchNormalization()(x_meta)
    x_meta = layers.Dropout(0.3)(x_meta)
    x_meta = layers.Dense(32, activation='relu')(x_meta)
    
    # ========== FUSION WITH RESIDUAL ==========
    combined = layers.Concatenate()([x_image, x_meta])
    
    x = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(combined)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    # Residual block for better gradient flow
    residual = layers.Dense(256)(x)
    x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Add()([x, residual])
    x = layers.Activation('relu')(x)
    
    x = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x)
    x = layers.Dropout(0.3)(x)
    
    # Output
    output = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(
        inputs=[image_input, meta_input],
        outputs=output,
        name="ImprovedResNet_Attention_Model"
    )
    
    return model


def build_model(num_classes=5, load_swin=False, model_type='improved'):
    """
    Factory function to build different model architectures
    
    Args:
        num_classes (int): Number of output classes
        load_swin (bool): Whether to load Swin Transformer (not implemented yet)
        model_type (str): 'basic' or 'improved'
    
    Returns:
        keras.Model: Selected model architecture
    """
    if load_swin:
        print("⚠️  Swin Transformer not yet compatible with Keras 3")
        print("    Using improved ResNet model instead")
    
    if model_type == 'basic':
        print("🔨 Building basic ResNet50 + Metadata model...")
        return build_resnet_metadata_model(num_classes=num_classes)
    else:
        print("🔨 Building improved model with attention mechanisms...")
        return build_improved_attention_model(num_classes=num_classes)


# =====================================================================
# CUSTOM LOSSES FOR CLASS IMBALANCE
# =====================================================================

class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for handling extreme class imbalance
    
    Paper: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    
    Why: Standard cross-entropy treats all samples equally.
         Focal Loss down-weights easy samples and focuses on hard ones.
    
    How: Loss = -α(1-p)^γ * log(p)
         - α: Balances positive/negative examples
         - γ: Focuses on hard examples (typically 2.0)
    
    Use case: When you have severe class imbalance (e.g., Triple Negative: 51 vs Luminal B: 223)
    """
    def __init__(self, alpha=0.25, gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
    
    def call(self, y_true, y_pred):
        epsilon = keras.backend.epsilon()
        y_pred = keras.backend.clip(y_pred, epsilon, 1.0 - epsilon)
        
        cross_entropy = -y_true * keras.backend.log(y_pred)
        loss = self.alpha * keras.backend.pow(1 - y_pred, self.gamma) * cross_entropy
        
        return keras.backend.mean(keras.backend.sum(loss, axis=-1))


# =====================================================================
# USAGE EXAMPLES
# =====================================================================
if __name__ == "__main__":
    print("="*70)
    print("MODEL ARCHITECTURE TESTING")
    print("="*70)
    
    # Test basic model
    print("\n1. Building basic ResNet50 + Metadata model...")
    model_basic = build_resnet_metadata_model(num_classes=5)
    print(f"   ✅ Parameters: {model_basic.count_params():,}")
    
    # Test improved model
    print("\n2. Building improved model with attention...")
    model_improved = build_improved_attention_model(num_classes=5)
    print(f"   ✅ Parameters: {model_improved.count_params():,}")
    
    # Test factory
    print("\n3. Testing factory function...")
    model = build_model(num_classes=5, model_type='improved')
    print(f"   ✅ Model type: {model.name}")
    
    print("\n" + "="*70)
    print("✅ All models built successfully!")
    print("="*70)
