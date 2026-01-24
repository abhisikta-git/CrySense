# training/model_builder.py
"""Model architecture and training callbacks"""

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from config import LEARNING_RATE

class LrLogger(keras.callbacks.Callback):
    """
    Logs the learning rate at the end of each epoch
    so it appears in history.history["lr"].
    """
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["lr"] = float(
                keras.backend.get_value(self.model.optimizer.learning_rate)
            )


def build_model(num_features, num_classes, learning_rate=LEARNING_RATE):
    """
    Build the neural network model
    
    Args:
        num_features: Number of input features (40, 80, or 96)
        num_classes: Number of output classes (cry types)
        learning_rate: Learning rate for optimizer
    
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential([
        layers.Input(shape=(num_features,)),
        
        # First hidden layer
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.4),
        
        # Second hidden layer
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        
        # Third hidden layer
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        
        # Fourth hidden layer
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        
        # Output layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Configure optimizer
    optimizer = Adam(learning_rate)
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_callbacks(model_path):
    """
    Get training callbacks for model improvement
    
    Args:
        model_path: Path where to save the best model
    
    Returns:
        List of Keras callbacks
    """
    
    # Stop training if validation loss doesn't improve
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=25,              # Wait 25 epochs before stopping
        restore_best_weights=True,
        verbose=1
    )
    
    # Save model when validation accuracy improves
    checkpoint = ModelCheckpoint(
        model_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    # Reduce learning rate when validation loss plateaus
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,               # Reduce by half
        patience=10,              # Wait 10 epochs before reducing
        min_lr=0.00001,
        verbose=1
    )
    
    # return [early_stop, checkpoint, reduce_lr]
    return [early_stop, checkpoint, reduce_lr, LrLogger()]
