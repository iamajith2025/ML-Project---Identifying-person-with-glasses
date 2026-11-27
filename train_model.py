"""
Glasses vs No Glasses - CNN Training Script
===========================================
A beginner-friendly script to train a Convolutional Neural Network
to classify faces as having glasses or not.
Your folder structure should be:
    Images/
    ├── glasses/      <- Images of people WITH glasses
    └── no_glasses/   <- Images of people WITHOUT glasses
"""

import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ============ CONFIGURATION (Change these if needed) ============
IMAGE_SIZE = (128, 128)   # Resize all images to this size (width, height)
BATCH_SIZE = 32           # Number of images per training step
EPOCHS = 25               # How many times to go through the whole dataset
VALIDATION_SPLIT = 0.3   # Use 20% of data for validation

# Paths - adjust if your folders are named differently
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = SCRIPT_DIR  # Images folder is same as script location
MODEL_SAVE_PATH = os.path.join(SCRIPT_DIR, "glasses_model.keras")
# ===============================================================


def create_datasets():
    """
    Load images from 'glasses' and 'no_glasses' folders.
    Keras automatically assigns labels: 0=no_glasses, 1=glasses
    """
    print("📂 Loading images from folders...")
    
    # Create dataset from directory - Keras handles labeling by folder name!
    train_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=42,  # For reproducibility
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    
    val_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    
    # Get class names (folder names)
    class_names = train_ds.class_names
    print(f"   Found classes: {class_names}")
    print(f"   Training samples: {train_ds.cardinality().numpy() * BATCH_SIZE}")
    print(f"   Validation samples: {val_ds.cardinality().numpy() * BATCH_SIZE}")
    
    # Optimize dataset for better performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds, class_names


def build_model(num_classes=2):
    """
    Build a simple CNN (Convolutional Neural Network).
    Structure: Conv layers -> Flatten -> Dense layers -> Output
    """
    model = keras.Sequential([
        # Input: 128x128 RGB images (pixel values 0-255)
        layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
        # CRITICAL: Rescale 0-255 to 0-1 (must match predict_webcam preprocessing!)
        layers.Rescaling(1.0 / 255),
        
        # Data augmentation - helps model generalize better
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),

        
        # First Conv Block
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Conv Block
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Conv Block
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and Dense layers
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),  # Output: probability for each class
    ])
    
    return model


def main():
    print("=" * 50)
    print("  Glasses vs No Glasses - CNN Training")
    print("=" * 50)
    
    # Step 1: Load the data
    train_ds, val_ds, class_names = create_datasets()
    
    # Step 2: Build the model
    print("\n🔧 Building CNN model...")
    model = build_model(num_classes=len(class_names))
    
    # Step 3: Compile the model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    
    # Show model summary
    model.summary()
    
    # Step 4: Train the model
    print("\n🚀 Starting training... (this may take several minutes)")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
    )
    
    # Step 5: Save the trained model
    model.save(MODEL_SAVE_PATH)
    print(f"\n✅ Model saved to: {MODEL_SAVE_PATH}")
    
    # Save class names for prediction script
    class_names_path = os.path.join(SCRIPT_DIR, "class_names.txt")
    with open(class_names_path, "w") as f:
        f.write("\n".join(class_names))
    print(f"   Class names saved to: {class_names_path}")
    
    # Print final accuracy
    final_val_acc = history.history["val_accuracy"][-1]
    print(f"\n📊 Final validation accuracy: {final_val_acc*100:.2f}%")
    print("\n✨ Done! Now run: python predict_webcam.py")


if __name__ == "__main__":
    main()




pip install tensorflow opencv-python numpy
