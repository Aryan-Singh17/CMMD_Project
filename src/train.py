# src/train.py
from src.model import build_model
import tensorflow as tf
import numpy as np

def main():
    print('✅ TensorFlow version:', tf.__version__)
    print('✅ GPU Devices:', tf.config.list_physical_devices('GPU'))
    model = build_model(num_classes=5, load_swin=False)
    print('\n✅ Model placeholder loaded successfully!')

if __name__ == '__main__':
    main()
