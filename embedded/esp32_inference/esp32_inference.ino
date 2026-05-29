/*
 * ESP32 Fault Prediction Inference
 * TensorFlow Lite for Microcontrollers
 * 
 * Hardware: ESP32 (or ESP32-S3 recommended)
 * Sensors: Vibration, Temperature, Current
 * Output: Serial monitor (115200 baud)
 */

#include <Arduino.h>
#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include <tensorflow/lite/core/api/error_reporter.h>

// Model include (generated from convert_model.py)
#include "model_data.h"

// ============== CONFIGURATION ==============
#define WINDOW_SIZE 50
#define SENSITIVITY_K 3.0f
#define SAMPLE_DELAY 100  // ms between samples

// ============== GLOBAL VARIABLES ==============
// TensorFlow Lite variables
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

// Adaptive threshold variables
float error_window[WINDOW_SIZE];
int window_index = 0;
float current_threshold = 0.0f;
float mean_error = 0.0f;
float std_error = 0.0f;
int window_filled = 0;

// Statistics
int total_samples = 0;
int anomaly_count = 0;

// ============== SENSOR SIMULATION ==============
// Simulate sensor data (replace with actual sensor reads)
void read_sensors(float* vibration, float* temperature, float* current) {
    static unsigned long t = 0;
    t++;
    
    // Simulated normal operation patterns
    *vibration = 0.5f * sin(t * 0.01) + 0.2f * sin(t * 0.02) + (random(-10, 10) / 100.0f);
    *temperature = 50.0f + 10.0f * sin(t * 0.001) + (random(-5, 5) / 10.0f);
    *current = 2.0f + 0.5f * sin(t * 0.005) + (random(-10, 10) / 100.0f);
    
    // Inject occasional anomalies for testing
    if (random(100) < 5) {  // 5% anomaly rate
        *vibration += random(3, 6) / 10.0f;  // Spike
    }
}

// ============== PREPROCESSING ==============
// Normalize sensor data to [0, 1]
void normalize_input(float* data, float* normalized) {
    // Min-max normalization (replace with actual min/max from training)
    float min_vals[3] = {-1.0f, 30.0f, 0.0f};
    float max_vals[3] = {1.0f, 70.0f, 4.0f};
    
    for (int i = 0; i < 3; i++) {
        float range = max_vals[i] - min_vals[i];
        if (range > 0) {
            normalized[i] = (data[i] - min_vals[i]) / range;
        } else {
            normalized[i] = 0.0f;
        }
    }
}

// Moving average filter
float moving_average(float new_value) {
    static float buffer[WINDOW_SIZE];
    static int init = 0;
    
    buffer[window_index % WINDOW_SIZE] = new_value;
    
    float sum = 0.0f;
    int count = window_filled < WINDOW_SIZE ? window_filled : WINDOW_SIZE;
    
    for (int i = 0; i < count; i++) {
        sum += buffer[i];
    }
    
    return sum / count;
}

// ============== INFERENCE ==============
float run_inference(float* input_data) {
    // Set input tensor
    for (int i = 0; i < 3; i++) {
        input_tensor->data.f[i] = input_data[i];
    }
    
    // Run inference
    TfLiteStatus invoke_status = interpreter->Invoke();
    if (invoke_status != kTfLiteOk) {
        error_reporter->Report("Invoke failed\n");
        return -1.0f;
    }
    
    // Get output and compute reconstruction error
    float error = 0.0f;
    for (int i = 0; i < 3; i++) {
        float diff = input_tensor->data.f[i] - output_tensor->data.f[i];
        error += diff * diff;
    }
    error /= 3.0f;
    
    return error;
}

// ============== ADAPTIVE THRESHOLD ==============
float update_threshold(float error) {
    // Add error to window
    error_window[window_index % WINDOW_SIZE] = error;
    window_index++;
    if (window_filled < WINDOW_SIZE) window_filled++;
    
    // Compute statistics
    if (window_filled >= 10) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        
        for (int i = 0; i < window_filled; i++) {
            sum += error_window[i];
            sum_sq += error_window[i] * error_window[i];
        }
        
        mean_error = sum / window_filled;
        float variance = (sum_sq / window_filled) - (mean_error * mean_error);
        std_error = (variance > 0) ? sqrt(variance) : 0.001f;
        
        // Update threshold: mean + k * std
        current_threshold = mean_error + SENSITIVITY_K * std_error;
        
        // Clamp threshold
        if (current_threshold < 0.000001f) current_threshold = 0.000001f;
        if (current_threshold > 1.0f) current_threshold = 1.0f;
    } else {
        // Initial threshold during warmup
        current_threshold = error * 1.5f;
        if (current_threshold < 0.000001f) current_threshold = 0.000001f;
    }
    
    return current_threshold;
}

bool detect_anomaly(float error) {
    update_threshold(error);
    return error > current_threshold;
}

// ============== MAIN SETUP ==============
void setup() {
    Serial.begin(115200);
    delay(1000);
    
    Serial.println("========================================");
    Serial.println("  ESP32 Fault Prediction System");
    Serial.println("  TinyML + Adaptive Threshold");
    Serial.println("========================================");
    
    // Map model to static memory
    static const uint8_t model_data_static[] = MODEL_DATA;
    int model_size = sizeof(model_data_static);
    
    Serial.print("\nModel size: ");
    Serial.print(model_size);
    Serial.println(" bytes");
    
    // Load model
    model = tflite::GetModel(model_data_static);
    
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Model schema version mismatch!");
        return;
    }
    
    // Set up TensorFlow Lite
    static tflite::MicroMutableOpResolver micro_mutable_op_resolver;
    micro_mutable_op_resolver.AddFullyConnected();
    micro_mutable_op_resolver.AddReshape();
    
    // Allocate tensors
    static uint8_t tensor_arena[8 * 1024];  // 8KB arena
    
    static tflite::MicroErrorReporter micro_error_reporter;
    error_reporter = &micro_error_reporter;
    
    interpreter = new tflite::MicroInterpreter(
        model,
        micro_mutable_op_resolver,
        tensor_arena,
        sizeof(tensor_arena),
        error_reporter
    );
    
    // Allocate tensors
    TfLiteStatus allocate_status = interpreter->AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        Serial.println("AllocateTensors failed!");
        return;
    }
    
    // Get input/output tensors
    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);
    
    Serial.println("\nInput shape: [1, 3]");
    Serial.println("Output shape: [1, 3]");
    Serial.println("\nTensor arena size: 8KB");
    
    // Initialize error window
    for (int i = 0; i < WINDOW_SIZE; i++) {
        error_window[i] = 0.0f;
    }
    
    Serial.println("\n========================================");
    Serial.println("  Starting inference...");
    Serial.println("========================================");
    Serial.println("\nIdx   Error      Threshold   Status");
    Serial.println("----------------------------------------");
}

// ============== MAIN LOOP ==============
void loop() {
    // Read sensors
    float vibration, temperature, current;
    read_sensors(&vibration, &temperature, &current);
    
    // Create input array
    float sensor_data[3] = {vibration, temperature, current};
    
    // Normalize
    float normalized[3];
    normalize_input(sensor_data, normalized);
    
    // Run inference
    float error = run_inference(normalized);
    
    // Detect anomaly
    bool is_anomaly = detect_anomaly(error);
    
    // Update statistics
    total_samples++;
    if (is_anomaly) anomaly_count++;
    
    // Output to serial
    Serial.print(total_samples);
    Serial.print("   ");
    Serial.print(error, 6);
    Serial.print("   ");
    Serial.print(current_threshold, 6);
    Serial.print("   ");
    
    if (is_anomaly) {
        Serial.println("⚠ ANOMALY DETECTED");
    } else {
        Serial.println("✓ Normal");
    }
    
    // Delay between samples
    delay(SAMPLE_DELAY);
}