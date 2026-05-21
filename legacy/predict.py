import tensorflow as tf
import numpy as np
import sys
import os

def predict_image(model_path, image_path):
    """
    Loads a model and predicts the class of a single image.
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    model = tf.keras.models.load_model(model_path)
    
    img = tf.keras.utils.load_img(
        image_path, target_size=(128, 128)
    )
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)
    
    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    predicted_class_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_class_index]
    confidence = np.max(predictions[0])
    
    print(f"Prediction: {predicted_class}")
    print(f"Confidence: {confidence:.2f}")
    
    print("\nClass Probabilities:")
    for i, class_name in enumerate(class_names):
        print(f"  {class_name}: {predictions[0][i]:.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path>")
    else:
        predict_image("brain_tumor_model.keras", sys.argv[1])
