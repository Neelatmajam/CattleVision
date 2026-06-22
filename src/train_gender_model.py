"""Train side-view cattle gender classifiers from the prepared metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras import applications, callbacks, layers, models, optimizers


def enable_mixed_precision() -> None:
    if tf.config.list_physical_devices("GPU"):
        try:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
        except ValueError:
            pass


def load_image(image_path: tf.Tensor, label: tf.Tensor, image_size: tuple[int, int]):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32)
    return image, label


def augment(image: tf.Tensor, label: tf.Tensor):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_contrast(image, 0.85, 1.15)
    image = tf.image.random_brightness(image, 0.1)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    return image, label


def create_dataset(
    dataframe: pd.DataFrame,
    image_size: tuple[int, int],
    batch_size: int,
    is_train: bool,
    cache: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices(
        (dataframe["image_path"].values, dataframe["label"].values.astype(np.int32))
    )
    ds = ds.map(lambda path, label: load_image(path, label, image_size), num_parallel_calls=tf.data.AUTOTUNE)

    if cache:
        ds = ds.cache()
    if is_train:
        ds = ds.shuffle(1000)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_efficientnet_model(image_size: tuple[int, int]):
    inputs = layers.Input(shape=(image_size[0], image_size[1], 3))
    backbone = applications.EfficientNetB4(include_top=False, weights="imagenet", input_tensor=inputs)
    backbone.trainable = False

    x = layers.GlobalAveragePooling2D()(backbone.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    return models.Model(inputs, outputs), [backbone]


def build_hybrid_model(image_size: tuple[int, int]):
    inputs = layers.Input(shape=(image_size[0], image_size[1], 3))

    eff_input = applications.efficientnet.preprocess_input(inputs)
    eff_net = applications.EfficientNetB4(include_top=False, weights="imagenet", input_tensor=eff_input)
    eff_net.trainable = False
    feat_1 = layers.GlobalAveragePooling2D()(eff_net.output)
    feat_1 = layers.BatchNormalization()(feat_1)

    conv_input = applications.convnext.preprocess_input(inputs)
    conv_next = applications.ConvNeXtTiny(include_top=False, weights="imagenet", input_tensor=conv_input)
    conv_next.trainable = False
    feat_2 = layers.GlobalAveragePooling2D()(conv_next.output)
    feat_2 = layers.BatchNormalization()(feat_2)

    x = layers.Concatenate()([feat_1, feat_2])
    x = layers.GaussianNoise(0.1)(x)
    x = layers.Dense(512)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("swish")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32")(x)

    return models.Model(inputs, outputs), [eff_net, conv_next]


def plot_confusion_matrix(cm: np.ndarray, output: Path) -> None:
    labels = ["Female (0)", "Male (1)"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Gender Classification Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def train(args: argparse.Namespace) -> None:
    tf.keras.backend.clear_session()
    enable_mixed_precision()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    df = pd.read_csv(args.metadata)
    df = df[df["view"].str.lower() == "s"].copy()
    df["label"] = df["gender"].astype(str).str.upper().map({"F": 0, "M": 1})
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    train_df, val_df = train_test_split(
        df,
        test_size=args.val_size,
        stratify=df["label"],
        random_state=args.seed,
    )

    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_df["label"]),
        y=train_df["label"],
    )
    class_weights = dict(enumerate(weights))

    image_size = (args.image_size, args.image_size)
    train_ds = create_dataset(train_df, image_size, args.batch_size, is_train=True, cache=not args.no_cache)
    val_ds = create_dataset(val_df, image_size, args.batch_size, is_train=False, cache=not args.no_cache)

    if args.model_type == "efficientnet":
        model, backbones = build_efficientnet_model(image_size)
    else:
        model, backbones = build_hybrid_model(image_size)

    metrics = [
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ]

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = callbacks.ModelCheckpoint(args.model_output, monitor="val_auc", mode="max", save_best_only=True)
    early = callbacks.EarlyStopping(monitor="val_auc", patience=args.patience, mode="max", restore_best_weights=True)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=args.lr_head),
        loss="binary_crossentropy",
        metrics=metrics,
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        class_weight=class_weights,
        callbacks=[checkpoint],
    )

    for backbone in backbones:
        backbone.trainable = True
        for layer in backbone.layers[:-args.unfreeze_last]:
            layer.trainable = False

    fine_optimizer = optimizers.AdamW(learning_rate=args.lr_fine, weight_decay=1e-5)
    loss = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1 if args.model_type == "hybrid" else 0.0)
    model.compile(optimizer=fine_optimizer, loss=loss, metrics=metrics)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_fine,
        class_weight=class_weights,
        callbacks=[checkpoint, early],
    )

    probabilities = model.predict(val_ds, verbose=1).flatten()
    predictions = (probabilities > args.threshold).astype(int)
    y_true = np.concatenate([labels.numpy() for _, labels in val_ds], axis=0)

    cm = confusion_matrix(y_true, predictions)
    report = classification_report(y_true, predictions, target_names=["Female (0)", "Male (1)"], output_dict=True)
    text_report = classification_report(y_true, predictions, target_names=["Female (0)", "Male (1)"])

    plot_confusion_matrix(cm, args.results_dir / "gender_confusion_matrix.png")
    (args.results_dir / "gender_classification_report.txt").write_text(text_report, encoding="utf-8")
    (args.results_dir / "gender_metrics.json").write_text(
        json.dumps({"confusion_matrix": cm.tolist(), "classification_report": report}, indent=2),
        encoding="utf-8",
    )

    print(text_report)
    print(f"Saved model: {args.model_output}")
    print(f"Saved results: {args.results_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a cattle gender classifier.")
    parser.add_argument("--metadata", required=True, type=Path, help="Metadata CSV from data_preparation.py.")
    parser.add_argument("--model-type", choices=["efficientnet", "hybrid"], default="hybrid")
    parser.add_argument("--model-output", default=Path("models/best_hybrid_gender.keras"), type=Path)
    parser.add_argument("--results-dir", default=Path("results"), type=Path)
    parser.add_argument("--image-size", default=320, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--epochs-head", default=6, type=int)
    parser.add_argument("--epochs-fine", default=25, type=int)
    parser.add_argument("--patience", default=8, type=int)
    parser.add_argument("--val-size", default=0.15, type=float)
    parser.add_argument("--lr-head", default=1e-3, type=float)
    parser.add_argument("--lr-fine", default=1e-5, type=float)
    parser.add_argument("--unfreeze-last", default=50, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
