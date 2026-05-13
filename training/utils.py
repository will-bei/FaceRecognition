import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def plot_training_samples(data_generator):
    """Visualizes a batch of images from the generator."""
    images, labels = next(data_generator)
    plt.figure(figsize=(10, 10))
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i])
        plt.title(f"Class: {np.argmax(labels[i])}")
        plt.axis("off")
    plt.show()

def plot_history(history):
    """Plots accuracy and loss for training and validation."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Loss')
    plt.legend()
    plt.show()

def plot_history(history):
    """Plots accuracy and loss for training and validation."""
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Loss')
    plt.legend()
    plt.show()

def report_model_stats(model):
    """Prints the number of parameters and estimated memory size."""
    trainable_count = np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    # Roughly 4 bytes per parameter for float32
    est_size_mb = (trainable_count * 4) / (1024 * 1024)
    print(f"Total Trainable Parameters: {trainable_count:,}")
    print(f"Estimated Float32 Size: {est_size_mb:.2f} MB")