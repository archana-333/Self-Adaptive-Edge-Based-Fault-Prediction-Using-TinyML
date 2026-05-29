"""
Model Conversion Script
Converts TensorFlow model to TensorFlow Lite for edge deployment.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import os
import json


def convert_to_tflite(
    model_path: str,
    output_path: str,
    quantization: str = 'float16'
) -> str:
    """
    Convert TensorFlow model to TensorFlow Lite format.
    
    Args:
        model_path: Path to saved Keras model
        output_path: Output path for .tflite file
        quantization: Quantization type ('float16', 'int8', 'dynamic')
        
    Returns:
        Path to converted model
    """
    print(f"Converting model to TensorFlow Lite...")
    print(f"  Input: {model_path}")
    print(f"  Output: {output_path}")
    print(f"  Quantization: {quantization}")
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Create converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Set optimization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Apply quantization
    if quantization == 'float16':
        converter.target_spec.supported_types = [tf.float16]
    elif quantization == 'int8':
        # Set representative dataset for int8
        def representative_dataset():
            for _ in range(100):
                data = np.random.randn(1, 3).astype(np.float32)
                yield [data]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_types = [tf.int8]
    elif quantization == 'dynamic':
        converter.target_spec.supported_types = [tf.float16]
    
    # Convert
    tflite_model = converter.convert()
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    print(f"✓ Model converted successfully!")
    print(f"  Size: {len(tflite_model) / 1024:.2f} KB")
    
    return output_path


def convert_to_c_array(tflite_path: str, output_path: str):
    """
    Convert .tflite model to C array for embedded deployment.
    
    Args:
        tflite_path: Path to .tflite file
        output_path: Output .h file path
    """
    print(f"\nConverting to C array...")
    
    # Read binary
    with open(tflite_path, 'rb') as f:
        model_data = f.read()
    
    # Convert to C array
    bytes_per_line = 12
    c_array = []
    c_array.append("// Auto-generated model coefficients")
    c_array.append("// Model: fault_prediction_autoencoder.tflite")
    c_array.append(f"const unsigned char model_data[] = {{")
    
    for i in range(0, len(model_data), bytes_per_line):
        chunk = model_data[i:i + bytes_per_line]
        hex_str = ', '.join(f'0x{b:02x}' for b in chunk)
        c_array.append(f"  {hex_str},")
    
    c_array.append("};")
    c_array.append(f"const int model_data_len = {len(model_data)};")
    
    # Write to file
    with open(output_path, 'w') as f:
        f.write('\n'.join(c_array))
    
    print(f"✓ C array generated!")
    print(f"  Output: {output_path}")
    print(f"  Size: {len(model_data)} bytes")


def create_esp32_model_header(tflite_path: str, output_dir: str):
    """
    Create ESP32-compatible model header.
    
    Args:
        tflite_path: Path to .tflite file
        output_dir: Output directory
    """
    print(f"\nCreating ESP32 model header...")
    
    # Read binary
    with open(tflite_path, 'rb') as f:
        model_data = f.read()
    
    # Create header
    header = """// Auto-generated ESP32 Model Header
// Compatible with TensorFlow Lite for Microcontrollers

#ifndef FAULT_PREDICTION_MODEL_H
#define FAULT_PREDICTION_MODEL_H

#include <stdint.h>

"""
    
    # Model data as const array
    header += "extern const uint8_t fault_prediction_model[];\n"
    header += f"extern const int fault_prediction_model_len;\n\n"
    
    header += "#endif // FAULT_PREDICTION_MODEL_H\n"
    
    # Write header
    header_path = os.path.join(output_dir, 'fault_prediction_model.h')
    with open(header_path, 'w') as f:
        f.write(header)
    
    # Create source
    source = """// Auto-generated ESP32 Model Source
// Compatible with TensorFlow Lite for Microcontrollers

#include "fault_prediction_model.h"

"""
    
    # Model data
    bytes_per_line = 16
    source += "const uint8_t fault_prediction_model[] = {\n"
    for i in range(0, len(model_data), bytes_per_line):
        chunk = model_data[i:i + bytes_per_line]
        hex_str = ', '.join(f'0x{b:02x}' for b in chunk)
        source += f"  {hex_str},\n"
    source += "};\n\n"
    source += f"const int fault_prediction_model_len = {len(model_data)};\n"
    
    # Write source
    source_path = os.path.join(output_dir, 'fault_prediction_model.cpp')
    with open(source_path, 'w') as f:
        f.write(source)
    
    print(f"✓ ESP32 headers generated!")
    print(f"  Header: {header_path}")
    print(f"  Source: {source_path}")


def get_model_info(tflite_path: str) -> dict:
    """
    Get TensorFlow Lite model information.
    
    Args:
        tflite_path: Path to .tflite file
        
    Returns:
        Dictionary with model info
    """
    with open(tflite_path, 'rb') as f:
        model_data = f.read()
    
    # Parse using interpreter
    interpreter = tf.lite.Interpreter(model_content=model_data)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    info = {
        'size_bytes': len(model_data),
        'size_kb': len(model_data) / 1024,
        'inputs': [
            {
                'name': inp['name'],
                'shape': inp['shape'].tolist(),
                'dtype': str(inp['dtype'])
            }
            for inp in input_details
        ],
        'outputs': [
            {
                'name': out['name'],
                'shape': out['shape'].tolist(),
                'dtype': str(out['dtype'])
            }
            for out in output_details
        ]
    }
    
    return info


def main():
    """Main conversion function."""
    print("=" * 60)
    print("Model Conversion Pipeline")
    print("=" * 60)
    
    # Paths
    base_dir = "D:\\NITR Stuffs\\Self-Adaptive Edge-Based Fault Prediction System Using TinyML"
    model_dir = os.path.join(base_dir, "models")
    embedded_dir = os.path.join(base_dir, "embedded", "esp32_inference")
    
    # Check for existing model
    keras_model_path = os.path.join(model_dir, "autoencoder_model.h5")
    tflite_path = os.path.join(model_dir, "fault_prediction.tflite")
    
    if os.path.exists(keras_model_path):
        # Convert to TFLite
        convert_to_tflite(
            keras_model_path,
            tflite_path,
            quantization='float16'
        )
        
        # Get model info
        info = get_model_info(tflite_path)
        print(f"\nModel Information:")
        print(f"  Size: {info['size_kb']:.2f} KB")
        print(f"  Input: {info['inputs']}")
        print(f"  Output: {info['outputs']}")
        
        # Convert to C array
        c_array_path = os.path.join(embedded_dir, "model_data.h")
        convert_to_c_array(tflite_path, c_array_path)
        
        # Create ESP32 headers
        create_esp32_model_header(tflite_path, embedded_dir)
        
    else:
        print(f"Model not found at: {keras_model_path}")
        print("Please train the model first using inference_demo.py")
    
    print("\n" + "=" * 60)
    print("Conversion Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()