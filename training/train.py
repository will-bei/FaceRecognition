import os
import shutil
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- CONFIGURATION ---
# Get the directory where train.py actually lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up one level to TinyML_Project, then into data/lfw_funneled
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'lfw_funneled')

# Keep the filtered data in the training folder for now
FILTERED_PATH = os.path.join(BASE_DIR, 'lfw_filtered')
MIN_IMAGES_PER_PERSON = 40  # FPGA models need clear patterns
IMG_SIZE = 160  # MobileNetV2 loves 160x160 or 224x224
BATCH_SIZE = 32

# --- FILTER THE DATASET ---
if not os.path.exists(FILTERED_PATH):
    os.makedirs(FILTERED_PATH)
    print("Filtering dataset... this may take a moment.")
    for person in os.listdir(DATA_PATH):
        person_path = os.path.join(DATA_PATH, person)
        if os.path.isdir(person_path):
            images = os.listdir(person_path)
            if len(images) >= MIN_IMAGES_PER_PERSON:
                shutil.copytree(person_path, os.path.join(FILTERED_PATH, person))
    print(f"Filtering complete. Folders moved to {FILTERED_PATH}")

# --- DATA AUGMENTATION & LOADING ---
def final_preprocess(img):
    # 1. Manual Center Crop (LFW is 250x250, take middle 150)
    # Using TF native ops inside the function is faster
    img_tensor = tf.convert_to_tensor(img)
    img_cropped = tf.image.resize_with_crop_or_pad(img_tensor, 150, 150)
    img_resized = tf.image.resize(img_cropped, (160, 160))
    
    # 2. MobileNet Scaling (The missing piece!)
    return preprocess_input(img_resized)

datagen = ImageDataGenerator(
    preprocessing_function=final_preprocess, # No more rescale=1./255!
    horizontal_flip=True,
    validation_split=0.2
)
train_gen = datagen.flow_from_directory(
    FILTERED_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    FILTERED_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Save labels for the webcam app
with open('labels.txt', 'w') as f:
    for label in train_gen.class_indices.keys():
        f.write(f"{label}\n")

# --- MODEL ARCHITECTURE ---
# Load MobileNetV2 pre-trained on ImageNet
base_model = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                         include_top=False,
                         weights='imagenet')

# Freeze the base model (don't train the feature extractor yet)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.6),  # Increased dropout to 60%
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(train_gen.num_classes, activation='softmax')
])

# Use a slightly lower learning rate for stability
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- TRAINING ---
callbacks_list = [
    # Stops training if val_loss stops improving for 5 epochs
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True
    ),
    # Lowers learning rate by 80% (factor=0.2) if val_loss plateaus for 3 epochs
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.2, 
        patience=3, 
        min_lr=1e-7,
        verbose=1 # Prints a message when it triggers
    )
]

print("Starting Transfer Learning...")
# Check a single batch
x_batch, y_batch = next(train_gen)
print(f"Image shape: {x_batch[0].shape}") # Should be (160, 160, 3)
print(f"Pixel range: {x_batch[0].min()} to {x_batch[0].max()}") # Should be approx -1 to 1
history = model.fit(
    train_gen,
    epochs=15,  # Phase 1: Train just the 'head'
    validation_data=val_gen,
    callbacks=callbacks_list
)

# Unfreeze the base model
base_model.trainable = True

# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# CRITICAL: Keep BatchNormalization layers frozen
# This prevents the "Accuracy Drop"
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5), 
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Starting Selective Fine-Tuning...")
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=5, 
    restore_best_weights=True
)
model.fit(
    train_gen,
    epochs=10, 
    validation_data=val_gen,
    callbacks=callbacks_list
)

model.save('face_model.h5')