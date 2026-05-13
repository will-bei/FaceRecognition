import os
import shutil
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from utils import plot_history, report_model_stats, plot_training_samples

# --- CONFIGURATION ---
# Get the directory where train.py actually lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Go up one level to TinyML_Project, then into data/lfw_funneled
DATA_PATH = os.path.join(BASE_DIR, '..', 'data', 'lfw_funneled')

# Keep the filtered data in the training folder for now
FILTERED_PATH = os.path.join(BASE_DIR, 'lfw_filtered')
MIN_IMAGES_PER_PERSON = 40  # FPGA models need clear patterns
IMG_SIZE = 96
BATCH_SIZE = 32

# --- STEP 1: FILTER THE DATASET ---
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

# --- STEP 2: DATA AUGMENTATION & LOADING ---
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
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

# --- STEP 3: THE HARDWARE-FRIENDLY MODEL ---
model = models.Sequential([
    layers.Input(shape=(96, 96, 3)),
    
    # Layer 1
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(), # Stabilizes learning
    layers.MaxPooling2D((2, 2)),
    
    # Layer 2
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Layer 3
    layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(train_gen.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
report_model_stats(model)

# --- STEP 4: TRAIN ---
print("Starting training...")

checkpoint = ModelCheckpoint(
    'best_face_model.h5', 
    monitor='val_accuracy', 
    save_best_only=True, 
    mode='max'
)

history = model.fit(
    train_gen,
    steps_per_epoch=train_gen.samples // BATCH_SIZE,
    validation_data=val_gen,
    validation_steps=val_gen.samples // BATCH_SIZE,
    epochs=50,
    callbacks=[checkpoint]
)

model.save('face_model.h5')
print("Model saved as face_model.h5")

plot_history(history)