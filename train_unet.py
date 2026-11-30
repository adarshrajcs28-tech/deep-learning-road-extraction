import argparse
import json
from pathlib import Path

import tensorflow as tf

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "road_unet.keras"
MANIFEST_PATH = Path(__file__).resolve().parent / "dataset_manifest.json"


def ensure_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            "Dataset manifest not found. Run prepare_dataset.py first."
        )

    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def load_image_mask(image_path: str, mask_path: str, image_size=(128, 128)):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, image_size, method="nearest")
    mask = tf.cast(mask > 127, tf.float32)
    return image, mask


def build_dataset(samples, batch_size, image_size=(128, 128), repeat=False):
    image_paths = [item["image"] for item in samples]
    mask_paths = [item["mask"] for item in samples]

    ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    ds = ds.map(
        lambda img_path, mask_path: load_image_mask(img_path, mask_path, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    if repeat:
        ds = ds.repeat()
    return ds


def unet_model(input_shape=(128, 128, 3), num_classes=1):
    inputs = tf.keras.Input(shape=input_shape)

    def conv_block(x, filters):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        return x

    c1 = conv_block(inputs, 32)
    p1 = tf.keras.layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 64)
    p2 = tf.keras.layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 128)
    p3 = tf.keras.layers.MaxPooling2D((2, 2))(c3)

    c4 = conv_block(p3, 256)
    p4 = tf.keras.layers.MaxPooling2D((2, 2))(c4)

    c5 = conv_block(p4, 512)

    u6 = tf.keras.layers.UpSampling2D((2, 2))(c5)
    u6 = tf.keras.layers.Concatenate()([u6, c4])
    c6 = conv_block(u6, 256)

    u7 = tf.keras.layers.UpSampling2D((2, 2))(c6)
    u7 = tf.keras.layers.Concatenate()([u7, c3])
    c7 = conv_block(u7, 128)

    u8 = tf.keras.layers.UpSampling2D((2, 2))(c7)
    u8 = tf.keras.layers.Concatenate()([u8, c2])
    c8 = conv_block(u8, 64)

    u9 = tf.keras.layers.UpSampling2D((2, 2))(c8)
    u9 = tf.keras.layers.Concatenate()([u9, c1])
    c9 = conv_block(u9, 32)

    outputs = tf.keras.layers.Conv2D(num_classes, 1, activation="sigmoid", padding="same")(c9)
    return tf.keras.Model(inputs, outputs)


def main():
    parser = argparse.ArgumentParser(description="Train a U-Net model for road segmentation.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit to the total number of training examples.")
    args = parser.parse_args()

    manifest = ensure_manifest()
    train_samples = manifest["train"]
    val_samples = manifest["val"]

    if args.limit is not None:
        train_samples = train_samples[: min(args.limit, len(train_samples))]
        val_samples = val_samples[: min(max(1, args.limit // 3), len(val_samples))]

    train_ds = build_dataset(train_samples, args.batch_size)
    val_ds = build_dataset(val_samples, args.batch_size)

    model = unet_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH), save_best_only=True, monitor="val_loss"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    final_model_path = MODEL_DIR / "road_unet_final.keras"
    model.save(final_model_path)
    print(f"Training complete. Best saved model: {MODEL_PATH}")
    print(f"Final model saved to: {final_model_path}")
    print(f"Last metrics: {history.history['loss'][-1], history.history['val_loss'][-1]}")


if __name__ == "__main__":
    main()
