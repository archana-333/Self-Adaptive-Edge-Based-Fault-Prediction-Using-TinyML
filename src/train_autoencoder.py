"""
TensorFlow Autoencoder Model for Anomaly Detection
Implements a convolutional/fully-connected autoencoder for reconstructing sensor data.
Higher reconstruction error indicates anomalies.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from typing import Tuple, Optional
import os


class AutoencoderModel:
    """TensorFlow autoencoder for anomaly detection."""
    
    def __init__(
        self, 
        input_dim: int = 3,
        encoding_dim: int = 2,
        hidden_dims: list = [64, 32],
        learning_rate: float = 0.001
    ):
        """
        Initialize autoencoder model.
        
        Args:
            input_dim: Number of input features (sensor channels)
            encoding_dim: Dimension of compressed representation
            hidden_dims: List of hidden layer dimensions
            learning_rate: Learning rate for optimizer
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
        
    def build_model(self) -> Model:
        """Build and return the autoencoder model."""
        
        # Input layer
        inputs = keras.Input(shape=(self.input_dim,))
        
        # Encoder
        x = inputs
        for hidden_dim in self.hidden_dims:
            x = layers.Dense(hidden_dim, activation='relu')(x)
        
        # Bottleneck (encoding)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(x)
        
        # Decoder
        x = encoded
        for hidden_dim in reversed(self.hidden_dims):
            x = layers.Dense(hidden_dim, activation='relu')(x)
        
        # Output layer
        outputs = layers.Dense(self.input_dim, activation='linear')(x)
        
        # Create model
        self.model = Model(inputs, outputs)
        
        # Compile with MSE loss
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return self.model
    
    def summary(self):
        """Print model summary."""
        if self.model is None:
            self.build_model()
        self.model.summary()
    
    def train(
        self, 
        X_train: np.ndarray,
        validation_split: float = 0.2,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the autoencoder on normal data only.
        
        Args:
            X_train: Training data (normal samples only)
            validation_split: Fraction for validation
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        # Train on normal data only (autoencoder learns normal pattern)
        self.history = self.model.fit(
            X_train, X_train,  # Input = Output for autoencoder
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=10,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=1e-6
                )
            ]
        )
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Reconstruct input data.
        
        Args:
            X: Input sensor data
            
        Returns:
            Reconstructed data
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X, verbose=0)
    
    def compute_reconstruction_error(
        self, 
        X: np.ndarray
    ) -> np.ndarray:
        """
        Compute reconstruction error for each sample.
        
        Args:
            X: Input sensor data
            
        Returns:
            Array of reconstruction errors
        """
        X_reconstructed = self.predict(X)
        
        # MSE per sample
        errors = np.mean(np.square(X - X_reconstructed), axis=1)
        
        return errors
    
    def save_model(self, filepath: str):
        """Save trained model to file."""
        if self.model is None:
            raise ValueError("No model to save.")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from file."""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    @staticmethod
    def create_lightweight_model(input_dim: int = 3) -> Model:
        """
        Create a lightweight model for edge deployment.
        
        Args:
            input_dim: Number of input features
            
        Returns:
            Compiled lightweight model
        """
        inputs = keras.Input(shape=(input_dim,))
        
        # Minimal encoder
        x = layers.Dense(16, activation='relu')(inputs)
        encoded = layers.Dense(8, activation='relu')(x)
        
        # Minimal decoder
        x = layers.Dense(16, activation='relu')(encoded)
        outputs = layers.Dense(input_dim, activation='linear')(x)
        
        model = Model(inputs, outputs)
        model.compile(optimizer='adam', loss='mse')
        
        return model


def train_autoencoder(
    X_train: np.ndarray,
    input_dim: int = 3,
    encoding_dim: int = 2,
    epochs: int = 100,
    batch_size: int = 32,
    model_save_path: Optional[str] = None
) -> Tuple[Model, np.ndarray]:
    """
    Train autoencoder and return model with training errors.
    
    Args:
        X_train: Training data
        input_dim: Number of input features
        encoding_dim: Encoding dimension
        epochs: Training epochs
        batch_size: Batch size
        model_save_path: Path to save model
        
    Returns:
        Tuple of (trained model, training errors)
    """
    # Create and train model
    autoencoder = AutoencoderModel(
        input_dim=input_dim,
        encoding_dim=encoding_dim,
        hidden_dims=[64, 32],
        learning_rate=0.001
    )
    
    print("Building autoencoder model...")
    autoencoder.build_model()
    autoencoder.summary()
    
    print("\nTraining autoencoder...")
    autoencoder.train(
        X_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Compute training errors
    train_errors = autoencoder.compute_reconstruction_error(X_train)
    
    # Save model if path provided
    if model_save_path:
        autoencoder.save_model(model_save_path)
    
    return autoencoder.model, train_errors


if __name__ == "__main__":
    # Demo: Train a simple autoencoder
    from simulate_data import SensorDataSimulator
    
    print("Generating sample data...")
    simulator = SensorDataSimulator()
    X_train, _ = simulator.generate_dataset(n_samples=1000, anomaly_ratio=0.0)
    
    print(f"Training data shape: {X_train.shape}")
    
    # Train model
    model, errors = train_autoencoder(
        X_train,
        input_dim=3,
        encoding_dim=2,
        epochs=50,
        batch_size=32
    )
    
    print(f"\nTraining complete!")
    print(f"Reconstruction error - Mean: {errors.mean():.6f}, Std: {errors.std():.6f}")