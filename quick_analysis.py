import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np

def analyze_model():
    """Quick model analysis without test data"""
    model = load_model('model/driver_behavior_mobilenet_v2_finetuned.h5')
    
    print("=== MODEL ARCHITECTURE ===")
    model.summary()
    
    print("\n=== MODEL INFORMATION ===")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    print(f"Number of layers: {len(model.layers)}")
    print(f"Number of parameters: {model.count_params():,}")
    
    print("\n=== LAYER INFORMATION ===")
    for i, layer in enumerate(model.layers):
        print(f"Layer {i}: {layer.name} - {type(layer).__name__} - {layer.output_shape}")

if __name__ == "__main__":
    analyze_model()