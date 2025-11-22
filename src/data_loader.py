import tensorflow as tf
import os

def load_data(data_dir, img_height=128, img_width=128, batch_size=32):
    """
    Loads the training dataset from the specified directory and splits it into training and validation sets.
    
    Args:
        data_dir (str): Path to the dataset directory.
        img_height (int): Target height for image resizing.
        img_width (int): Target width for image resizing.
        batch_size (int): Number of images per batch.
        
    Returns:
        train_ds, val_ds, class_names: Training and Validation datasets, and class names.
    """
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )

    class_names = train_ds.class_names
    print(f"Classes found: {class_names}")

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names

def load_test_data(data_dir, img_height=128, img_width=128, batch_size=32):
    """
    Loads the testing dataset.
    """
    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )
    
    return test_ds
