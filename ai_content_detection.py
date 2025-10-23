import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
import matplotlib.pyplot as plt

# Define constants
IMAGE_WIDTH, IMAGE_HEIGHT = 224, 224
EPOCHS = 5
BATCH_SIZE = 16


def create_model():
    """
    Creates and compiles a new convolutional neural network (CNN) model.
    """
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_WIDTH, IMAGE_HEIGHT, 3)),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def train_model(train_dir, validation_dir, epochs):
    """
    Trains the model using image data from the specified directories.
    """
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    validation_datagen = ImageDataGenerator(rescale=1. / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )
    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )

    # Print the class indices to help with debugging the reversed output issue
    print("Class indices:", train_generator.class_indices)

    model = create_model()
    model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=epochs,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE
    )
    return model


def predict_image(model, img_path):
    """
    Predicts whether an image is AI-generated or real.
    Also displays the image with its prediction.
    """
    try:
        # Load and preprocess the image
        img = load_img(img_path, target_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0  # Normalize the image

        # Make a prediction
        prediction = model.predict(img_array)[0][0]

        # Display the image with its prediction
        plt.imshow(img)

        # Determine the prediction result and display it
        if prediction > 0.5:
            result = "AI-Generated"
            plt.title("Prediction: AI-Generated (Probability: {:.2f})".format(prediction))
        else:
            result = "Real"
            plt.title("Prediction: Real (Probability: {:.2f})".format(1 - prediction))

        plt.show()

        return result
    except FileNotFoundError:
        print(f"Error: The image path \"{img_path}\" was not found.")
        return "Unknown"
    except Exception as e:
        print(f"An error occurred: {e}")
        return "Unknown"


def main():
    """
    Main function to run the content detection project.
    """
    model_path = 'ai_detection_model.h5'
    data_dir = 'data'
    train_dir = os.path.join(data_dir, 'train')
    validation_dir = os.path.join(data_dir, 'validation')

    # Check if a pre-trained model exists
    if os.path.exists(model_path):
        print("Loading trained model...")
        model = tf.keras.models.load_model(model_path)
    else:
        print("Model not found. Training a new model...")
        model = train_model(train_dir, validation_dir, epochs=EPOCHS)
        model.save(model_path)
        print(f"Model saved as {model_path}")

    # Main loop for prediction
    while True:
        mode = input("Choose mode (image/video/exit): ").strip().lower()
        if mode == 'image':
            img_path = input("Enter the path to the image file: ").strip()
            result = predict_image(model, img_path)
            print(f"Prediction for the image: {result}")
        elif mode == 'exit':
            break
        else:
            print("Invalid mode. Please choose 'image' or 'exit'.")


if __name__ == "__main__":
    main()
