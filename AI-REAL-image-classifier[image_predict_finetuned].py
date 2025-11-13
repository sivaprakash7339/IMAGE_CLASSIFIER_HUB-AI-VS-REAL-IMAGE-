
# NEEDED LIBRARIES
# =======================================================
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# =========================
# LOAD FINETUNED MODEL
# =========================
model_path =  r"C:\Users\sivan\Desktop\AI_VS_REAL_IMAGE_CLASSIFIER (MSV_)\AI-VS-REAL IMAGE -FINETUNNED-MODEL\my_model.h5"
model = load_model(model_path)
print("Finetuned model loaded successfully!")

# IMAGE PREDICTION FUNCTION
# =========================
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)[0][0]

    if prediction >= 0.5:
        label = "AI-generated"
    else:
        label = "Real"

    print(f"Prediction: {label} (probability={prediction:.4f})")
    return label


# TESTING
# =========================
test_image_path = r"C:\Users\sivan\Desktop\AI_VS_REAL_IMAGE_CLASSIFIER (MSV_)\AI-GENRATED-IMAGE\AI-GIRL-TEST-IMAGE.JPG"
predict_image(test_image_path)
