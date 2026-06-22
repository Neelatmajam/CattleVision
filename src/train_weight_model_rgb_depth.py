"""Train the best recorded RGB + depth cattle weight regression model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from tensorflow.keras import applications, callbacks, layers, models, optimizers


def enable_mixed_precision() -> None:
    if tf.config.list_physical_devices("GPU"):
        try:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
        except ValueError:
            pass


def load_npy_depth(path: bytes) -> np.ndarray:
    depth = np.load(path.decode("utf-8")).astype(np.float32)
    depth = depth / 255.0
    return np.expand_dims(depth, axis=-1)


def preprocess_for_cache(
    image_path: tf.Tensor,
    depth_path: tf.Tensor,
    weight: tf.Tensor,
    image_size: tuple[int, int],
    max_weight: float,
):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.uint8)

    depth = tf.numpy_function(load_npy_depth, [depth_path], tf.float32)
    depth.set_shape([None, None, 1])
    depth = tf.image.resize(depth, image_size)

    target = tf.cast(weight, tf.float32) / tf.cast(max_weight, tf.float32)
    return image, depth, target


def format_for_model(image: tf.Tensor, depth: tf.Tensor, target: tf.Tensor):
    image = tf.cast(image, tf.float32)
    return (image, depth), target


def create_dataset(
    dataframe: pd.DataFrame,
    image_size: tuple[int, int],
    batch_size: int,
    max_weight: float,
    is_train: bool,
    cache_path: Path | None,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices(
        (
            dataframe["image_path"].values,
            dataframe["depth_path"].values,
            dataframe["weight"].values.astype(np.float32),
        )
    )
    ds = ds.map(
        lambda image, depth, weight: preprocess_for_cache(image, depth, weight, image_size, max_weight),
        num_parallel_calls=4,
    )

    if cache_path is not None:
        ds = ds.cache(str(cache_path))
    if is_train:
        ds = ds.shuffle(1000)

    ds = ds.batch(batch_size)
    ds = ds.map(format_for_model, num_parallel_calls=4)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_dual_stream_model(image_size: tuple[int, int]):
    input_rgb = layers.Input(shape=(image_size[0], image_size[1], 3), name="rgb_input")
    x_rgb = applications.efficientnet.preprocess_input(input_rgb)
    rgb_backbone = applications.EfficientNetB4(include_top=False, weights="imagenet", input_shape=image_size + (3,))
    rgb_backbone.trainable = True

    feat_rgb = layers.GlobalAveragePooling2D()(rgb_backbone(x_rgb))
    feat_rgb = layers.Dense(256)(feat_rgb)
    feat_rgb = layers.BatchNormalization()(feat_rgb)
    feat_rgb = layers.Activation("swish")(feat_rgb)

    input_depth = layers.Input(shape=(image_size[0], image_size[1], 1), name="depth_input")
    depth = layers.Conv2D(32, (3, 3), strides=2, padding="same")(input_depth)
    depth = layers.Activation("swish")(depth)
    depth = layers.Conv2D(64, (3, 3), strides=2, padding="same")(depth)
    depth = layers.Activation("swish")(depth)
    depth = layers.Conv2D(128, (3, 3), strides=2, padding="same")(depth)
    depth = layers.Activation("swish")(depth)
    depth = layers.GlobalAveragePooling2D()(depth)

    feat_depth = layers.Dense(128)(depth)
    feat_depth = layers.BatchNormalization()(feat_depth)
    feat_depth = layers.Activation("swish")(feat_depth)

    combined = layers.Concatenate()([feat_rgb, feat_depth])
    x = layers.Dense(512)(combined)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256)(x)
    x = layers.Activation("swish")(x)
    output = layers.Dense(1, activation="sigmoid", dtype="float32")(x)

    return models.Model(inputs=[input_rgb, input_depth], outputs=output)


def extract_targets(dataset: tf.data.Dataset) -> np.ndarray:
    batches = []
    for _, y_batch in dataset:
        batches.append(y_batch.numpy())
    return np.concatenate(batches, axis=0)


def save_prediction_plots(y_true: np.ndarray, y_pred: np.ndarray, results_dir: Path) -> None:
    mae = mean_absolute_error(y_true, y_pred)

    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, color="purple")
    min_value = min(float(y_true.min()), float(y_pred.min()))
    max_value = max(float(y_true.max()), float(y_pred.max()))
    plt.plot([min_value, max_value], [min_value, max_value], "r--", label="Perfect fit")
    plt.xlabel("Actual Weight (kg)")
    plt.ylabel("Predicted Weight (kg)")
    plt.title(f"RGB + Depth Weight Prediction (MAE: {mae:.2f} kg)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "weight_prediction_scatter.png", dpi=160)
    plt.close()

    errors = np.abs(y_true - y_pred)
    results_df = pd.DataFrame({"Actual": y_true, "Predicted": y_pred, "Error": errors})

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.scatterplot(data=results_df, x="Actual", y="Error", color="crimson", alpha=0.6)
    plt.title("Absolute Error vs Weight")
    plt.xlabel("Actual Weight (kg)")
    plt.ylabel("Absolute Error (kg)")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    sns.kdeplot(results_df["Actual"], fill=True, label="Actual", color="blue")
    sns.kdeplot(results_df["Predicted"], fill=True, label="Predicted", color="orange")
    plt.title("Actual vs Predicted Distribution")
    plt.legend()

    plt.tight_layout()
    plt.savefig(results_dir / "error_analysis.png", dpi=160)
    plt.close()

    max_weight = int(np.ceil(max(float(y_true.max()), float(y_pred.max())) / 50.0) * 50)
    results_df["Weight_Bin"] = pd.cut(results_df["Actual"], bins=range(0, max_weight + 50, 50))
    bin_analysis = results_df.groupby("Weight_Bin", observed=False)["Error"].agg(["mean", "count", "max"])
    bin_analysis.to_csv(results_dir / "error_by_weight_bin.csv")


def train(args: argparse.Namespace) -> None:
    tf.keras.backend.clear_session()
    enable_mixed_precision()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    df = pd.read_csv(args.metadata)
    required = {"image_path", "depth_path", "weight"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")

    df = df.dropna(subset=["image_path", "depth_path", "weight"]).copy()
    train_val_df, test_df = train_test_split(df, test_size=args.test_size, random_state=args.seed)
    train_df, val_df = train_test_split(train_val_df, test_size=args.val_size, random_state=args.seed)

    max_weight = float(df["weight"].max())
    image_size = (args.image_size, args.image_size)

    if args.clear_cache and args.cache_dir.exists():
        shutil.rmtree(args.cache_dir)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir if args.use_disk_cache else None

    train_ds = create_dataset(
        train_df,
        image_size,
        args.batch_size,
        max_weight,
        is_train=True,
        cache_path=cache_dir / "train.tfcache" if cache_dir else None,
    )
    val_ds = create_dataset(
        val_df,
        image_size,
        args.batch_size,
        max_weight,
        is_train=False,
        cache_path=cache_dir / "val.tfcache" if cache_dir else None,
    )
    test_ds = create_dataset(
        test_df,
        image_size,
        args.batch_size,
        max_weight,
        is_train=False,
        cache_path=cache_dir / "test.tfcache" if cache_dir else None,
    )

    model = build_dual_stream_model(image_size)
    optimizer = optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4)
    model.compile(optimizer=optimizer, loss=tf.keras.losses.Huber(delta=0.05), metrics=["mae"])

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    lr_scheduler = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7)
    early_stopping = callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True)
    checkpoint = callbacks.ModelCheckpoint(args.model_output, monitor="val_loss", save_best_only=True)

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=[lr_scheduler, early_stopping, checkpoint],
    )

    predictions_norm = model.predict(test_ds, verbose=1).flatten()
    y_true_norm = extract_targets(test_ds)
    y_true = y_true_norm * max_weight
    y_pred = predictions_norm * max_weight

    metrics = {
        "mae_kg": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "max_weight": max_weight,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
    }
    (args.results_dir / "weight_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_prediction_plots(y_true, y_pred, args.results_dir)

    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {args.model_output}")
    print(f"Saved results: {args.results_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RGB + depth cattle weight regression.")
    parser.add_argument("--metadata", required=True, type=Path, help="Metadata CSV with image_path, depth_path, weight.")
    parser.add_argument("--model-output", default=Path("models/best_weight_rgb_depth.keras"), type=Path)
    parser.add_argument("--results-dir", default=Path("results"), type=Path)
    parser.add_argument("--image-size", default=320, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--epochs", default=40, type=int)
    parser.add_argument("--learning-rate", default=1e-4, type=float)
    parser.add_argument("--patience", default=10, type=int)
    parser.add_argument("--test-size", default=0.15, type=float)
    parser.add_argument("--val-size", default=0.1765, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--cache-dir", default=Path("data/cache"), type=Path)
    parser.add_argument("--use-disk-cache", action="store_true")
    parser.add_argument("--clear-cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
