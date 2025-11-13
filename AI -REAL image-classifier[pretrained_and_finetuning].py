
# NEEDED LIBERIES:
# ==================================================
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
from tensorflow.keras.layers import Dense,Flatten,Dropout,GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

#
# LOAD_DATASET:
# ===============================================
from datasets import load_dataset
data = load_dataset("Hemg/AI-vs-Real-images")
print(data.column_names)

# DATA PREPROCESSING (HUGGINGFACE_DATADICT  TO DATASET)
# ===============================================
image_path = []
label_1= []

for i ,(image,label) in enumerate(zip(data["train"]["image"] , data["train"]["label"])) :
    if label is None:
        continue
    import os
    os.makedirs(r"C:\Users\sivan\Desktop\AI_VS_REAL_IMAGE_CLASSIFIER (MSV_)\AI_VS_REAL_IMAGE", exist_ok=True)

    file_path = rf"C:\Users\sivan\Desktop\AI_VS_REAL_IMAGE_CLASSIFIER (MSV_)\AI_VS_REAL_IMAGE/img_{i}.JPG"
    image = image.convert("RGB")
    image.save(file_path)
    image_path.append(file_path)
    label_1.append(label)

data = pd.DataFrame({"image":image_path, "label":label_1})
data.to_csv(r"C:\Users\sivan\Desktop\AI_VS_REAL_IMAGE_CLASSIFIER (MSV_)\AI_VS_REAL IMAGE_DATASET\AI-REAL-IMAGE-DATASET.csv")


# # LOAD DATA & TEST_TRAIN_SPLIT:
# =================================================
image_data = pd.read_csv(r"C:\Users\sivan\Desktop\AI_VS_REAL_IMAGE_CLASSIFIER (MSV_)\AI_VS_REAL IMAGE_DATASET\AI-REAL-IMAGE-DATASET.csv")
print(image_data.columns)
image_data = image_data.drop(columns=['Unnamed: 0'])



train_df, val_df = train_test_split(image_data, test_size=0.2, random_state=42)
train_df['label'] = train_df['label'].astype(str)
val_df['label'] = val_df['label'].astype(str)


# BASE_MODEL:
# =================================================
base_model=MobileNetV2(input_shape=(224,224,3),weights='imagenet',include_top=False)
base_model.trainable=False

# OUTPUT_LAYER:
# ===================================================
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256,activation="relu",)(x)
x = Dense(126,activation="relu")(x)
output = Dense(1,activation="sigmoid")(x)

# CONNECT BASE_MODEL TO OUTPUT_LAYER:
# =====================================================
model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=Adam(learning_rate=0.001), loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

# DATA_PROCESSING
# ======================================================
train_datagen = ImageDataGenerator(rescale=1./255)
validation_datagen = ImageDataGenerator(rescale=1./255)



train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col="image",
    y_col="label",
    target_size=(224,224),
    batch_size=32,
    class_mode="binary")

val_generator = validation_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col="image",
    y_col="label",
    target_size=(224,224),
    batch_size=32,
    class_mode="binary")
#
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=1)

# SAVE_MODEL:
# =============================================
model_path = r"C:\Users\sivan\Desktop\AI_VS_REAL_IMAGE_CLASSIFIER (MSV_)\AI-VS-REAL IMAGE -FINETUNNED-MODEL\my_model.h5"
model.save(model_path)
print("Model saved successfully!")


