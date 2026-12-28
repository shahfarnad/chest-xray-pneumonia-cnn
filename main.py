import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from keras import layers, models
from keras.src.legacy.preprocessing.image import ImageDataGenerator

RAW_DATA_DIR = "chest_xray"
SPLIT_DATA_DIR = "chest_xray_split"
OUTPUT_DIR = "outputs"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
CLASSES = ["BACTERIA", "NORMAL", "VIRUS"]

os.makedirs(OUTPUT_DIR, exist_ok=True)


def prepare_three_classes(raw_dir, target_dir):
    """Splits Kaggle's combined PNEUMONIA folder into BACTERIA and VIRUS."""
    if os.path.exists(target_dir):
        print(f"[INFO] '{target_dir}' already exists. Skipping split.")
        return

    print("[INFO] Separating PNEUMONIA images into BACTERIA and VIRUS...")
    for split in ["train", "test"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(target_dir, split, cls), exist_ok=True)

        normal_src = os.path.join(raw_dir, split, "NORMAL")
        normal_dst = os.path.join(target_dir, split, "NORMAL")
        if os.path.exists(normal_src):
            for fname in os.listdir(normal_src):
                if fname.lower().endswith((".jpeg", ".jpg", ".png")):
                    shutil.copy2(
                        os.path.join(normal_src, fname), os.path.join(normal_dst, fname)
                    )

        pneu_src = os.path.join(raw_dir, split, "PNEUMONIA")
        if os.path.exists(pneu_src):
            for fname in os.listdir(pneu_src):
                if not fname.lower().endswith((".jpeg", ".jpg", ".png")):
                    continue
                if "bacteria" in fname.lower():
                    dst = os.path.join(target_dir, split, "BACTERIA", fname)
                elif "virus" in fname.lower():
                    dst = os.path.join(target_dir, split, "VIRUS", fname)
                else:
                    continue
                shutil.copy2(os.path.join(pneu_src, fname), dst)
    print("[INFO] 3-class folder structure created successfully.")


def explore_dataset(data_dir):
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")

    train_counts = {c: len(os.listdir(os.path.join(train_dir, c))) for c in CLASSES}
    test_counts = {c: len(os.listdir(os.path.join(test_dir, c))) for c in CLASSES}

    print("\n--- Dataset Summary ---")
    print("Training Set:", train_counts, "| Total:", sum(train_counts.values()))
    print("Testing Set: ", test_counts, "| Total:", sum(test_counts.values()))

    sample_cls = os.path.join(train_dir, "NORMAL")
    sample_img_path = os.path.join(sample_cls, os.listdir(sample_cls)[0])
    with Image.open(sample_img_path) as img:
        print(f"Sample image format: {img.format}, mode: {img.mode}, size: {img.size}")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(
        train_counts.keys(),
        train_counts.values(),
        color=["#e67e22", "#2ecc71", "#e74c3c"],
    )
    plt.title("Training Set Class Distribution")
    plt.ylabel("Number of Images")
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 20,
            int(yval),
            ha="center",
            va="bottom",
        )
    plt.savefig(
        os.path.join(OUTPUT_DIR, "1_class_distribution.png"), bbox_inches="tight"
    )
    plt.close()

    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for row, cls in enumerate(CLASSES):
        cls_path = os.path.join(train_dir, cls)
        samples = random.sample(os.listdir(cls_path), 3)
        for col, fname in enumerate(samples):
            img = Image.open(os.path.join(cls_path, fname)).convert("RGB")
            axes[row, col].imshow(img)
            axes[row, col].set_title(f"{cls}")
            axes[row, col].axis("off")
    plt.suptitle("Sample Chest X-Rays per Class", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "2_sample_images.png"), bbox_inches="tight")
    plt.close()


def create_generators(data_dir):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2,
    )
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    val_gen = train_datagen.flow_from_directory(
        os.path.join(data_dir, "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    test_gen = test_datagen.flow_from_directory(
        os.path.join(data_dir, "test"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen, test_gen


def build_cnn_model():
    model = models.Sequential(
        [
            layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
            layers.Conv2D(32, (3, 3), activation="relu", name="conv1"),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(64, (3, 3), activation="relu", name="conv2"),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(128, (3, 3), activation="relu", name="last_conv"),
            layers.MaxPooling2D(2, 2),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(len(CLASSES), activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    )
    return model


def plot_training_curves(history):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(acc, label="Training Accuracy")
    plt.plot(val_acc, label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss, label="Training Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "3_training_curves.png"), bbox_inches="tight")
    plt.close()


def evaluate_model(model, test_gen):
    test_gen.reset()
    preds = model.predict(test_gen)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_gen.classes
    class_names = list(test_gen.class_indices.keys())

    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.savefig(os.path.join(OUTPUT_DIR, "4_confusion_matrix.png"), bbox_inches="tight")
    plt.close()

    correct_idx = np.where(y_pred == y_true)[0]
    wrong_idx = np.where(y_pred != y_true)[0]
    selected_idx = list(correct_idx[:3]) + list(wrong_idx[:3])

    plt.figure(figsize=(12, 8))
    for i, idx in enumerate(selected_idx):
        img_path = test_gen.filepaths[idx]
        img = Image.open(img_path).convert("RGB")
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        color = "green" if true_label == pred_label else "red"

        plt.subplot(2, 3, i + 1)
        plt.imshow(img)
        plt.title(f"True: {true_label}\nPred: {pred_label}", color=color)
        plt.axis("off")

    plt.suptitle(
        "Sample Predictions (Green = Correct, Red = Misclassified)", fontsize=14
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "5_sample_predictions.png"), bbox_inches="tight"
    )
    plt.close()
    return y_true, y_pred, class_names


def make_gradcam_heatmap(img_array, model, last_conv_layer_name="last_conv", pred_index=None):
    """Generates a Grad-CAM heatmap highlighting where the CNN focused (Keras 3 compatible)."""
    img_tensor = tf.cast(img_array, tf.float32)

    with tf.GradientTape() as tape:
        x = img_tensor
        last_conv_output = None

        # Pass the image through each layer manually
        for layer in model.layers:
            x = layer(x)
            if layer.name == last_conv_layer_name:
                last_conv_output = x
                tape.watch(last_conv_output)

        preds = x
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_output = last_conv_output[0]
    heatmap = last_conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def save_gradcam_examples(model, test_gen, y_true, y_pred, class_names, num_samples=3):
    """Overlays Grad-CAM heatmaps onto sample test images and saves them."""
    plt.figure(figsize=(12, 4 * num_samples))

    for i in range(num_samples):
        idx = i * (len(test_gen.filepaths) // num_samples)
        img_path = test_gen.filepaths[idx]

        img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
        img_array = tf.keras.utils.img_to_array(img) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)

        heatmap = make_gradcam_heatmap(
            img_batch, model, last_conv_layer_name="last_conv"
        )

        orig_img = cv2.imread(img_path)
        orig_img = cv2.resize(orig_img, IMG_SIZE)
        orig_img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)

        heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        jet_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        jet_heatmap = cv2.cvtColor(jet_heatmap, cv2.COLOR_BGR2RGB)

        superimposed = cv2.addWeighted(orig_img_rgb, 0.6, jet_heatmap, 0.4, 0)

        plt.subplot(num_samples, 3, i * 3 + 1)
        plt.imshow(orig_img_rgb)
        plt.title(
            f"Original\nTrue: {class_names[y_true[idx]]} | Pred: {class_names[y_pred[idx]]}"
        )
        plt.axis("off")

        plt.subplot(num_samples, 3, i * 3 + 2)
        plt.imshow(heatmap_resized, cmap="jet")
        plt.title("Grad-CAM Heatmap")
        plt.axis("off")

        plt.subplot(num_samples, 3, i * 3 + 3)
        plt.imshow(superimposed)
        plt.title("Overlay (Model Focus)")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "6_gradcam_bonus.png"), bbox_inches="tight")
    plt.close()
    print(f"[INFO] Grad-CAM visualization saved to '{OUTPUT_DIR}/6_gradcam_bonus.png'.")


if __name__ == "__main__":
    prepare_three_classes(RAW_DATA_DIR, SPLIT_DATA_DIR)
    explore_dataset(SPLIT_DATA_DIR)

    train_gen, val_gen, test_gen = create_generators(SPLIT_DATA_DIR)

    model = build_cnn_model()
    model.summary()

    print("\n[INFO] Training model...")
    history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

    plot_training_curves(history)
    y_true, y_pred, class_names = evaluate_model(model, test_gen)
    save_gradcam_examples(model, test_gen, y_true, y_pred, class_names, num_samples=3)

    model.save(os.path.join(OUTPUT_DIR, "chest_xray_cnn.keras"))
    print(f"\n[DONE] All outputs and trained model saved inside '{OUTPUT_DIR}/'.")
