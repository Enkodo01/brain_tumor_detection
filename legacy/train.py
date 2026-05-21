import tensorflow as tf
from data_loader import load_data
from model import build_model
from visualize import plot_training_history
import os

# Parameters
DATA_DIR = "dataset/Training"
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32
EPOCHS = 15

def main():
    print("Loading data...")
    train_ds, val_ds, class_names = load_data(DATA_DIR, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE)
    
    print("Building model...")
    model = build_model(IMG_HEIGHT, IMG_WIDTH)
    model.summary()

    print("Starting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS
    )

    model.save("brain_tumor_model.keras")
    print("Model saved to brain_tumor_model.keras")

    plot_training_history(history, save_path="training_history.png")
    print("Training history saved.")

if __name__ == "__main__":
    main()
