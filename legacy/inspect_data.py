from data_loader import load_data
from visualize import plot_sample_images
import os

data_dir = "dataset/Training"
try:
    train_ds, val_ds, class_names = load_data(data_dir)
    plot_sample_images(train_ds, class_names, save_path="sample_images.png")
    print("Data inspection successful.")
except Exception as e:
    print(f"Error: {e}")
