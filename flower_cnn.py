"""
基于 CNN 的 Flowers-5 花卉识别系统

数据集目录要求：
    Flowers-5/
        daisy/
        dandelion/
        rose/
        sunflower/
        tulip/

运行示例：
    python flower_cnn.py --data_dir ./Flowers-5 --epochs 20
    python flower_cnn.py --data_dir ./Flowers-5 --predict ./test.jpg
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix


# ----------------------------- 基础配置 -----------------------------

IMG_SIZE = (180, 180)          # 输入图片统一缩放到 180 x 180
BATCH_SIZE = 32                # 每批训练图片数量
SEED = 42                      # 随机种子，保证实验可复现
AUTOTUNE = tf.data.AUTOTUNE
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_seed(seed: int = SEED) -> None:
    """固定 Python、NumPy、TensorFlow 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ----------------------------- 数据加载与预处理 -----------------------------

def collect_image_paths(data_dir: Path) -> tuple[list[Path], list[int], list[str]]:
    """
    扫描 Flowers-5 数据集，返回图片路径、标签编号、类别名称。

    image_paths: 所有图片文件路径
    labels:      与 image_paths 对应的整数标签
    class_names: 类别名称列表，顺序由文件夹名称排序得到
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"数据集目录不存在：{data_dir}")

    class_names = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])
    if len(class_names) != 5:
        raise ValueError(
            f"Flowers-5 应包含 5 个类别文件夹，当前检测到 {len(class_names)} 个：{class_names}"
        )

    image_paths: list[Path] = []
    labels: list[int] = []
    for label, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        files = [
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
        if not files:
            raise ValueError(f"类别 {class_name} 下没有找到图片文件")

        image_paths.extend(files)
        labels.extend([label] * len(files))

    return image_paths, labels, class_names


def download_sample_flowers(output_dir: Path) -> Path:
    """
    下载 TensorFlow 官方 flower_photos 数据集。

    该数据集正好包含 daisy、dandelion、roses、sunflowers、tulips 五类，
    可作为 Flowers-5 课程设计的演示数据集。
    """
    dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
    archive_path = tf.keras.utils.get_file(
        fname="flower_photos.tgz",
        origin=dataset_url,
        extract=True,
        cache_dir=str(output_dir.resolve()),
    )
    return Path(archive_path).parent / "flower_photos"


def stratified_split(
    image_paths: list[Path],
    labels: list[int],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = SEED,
) -> tuple[list[Path], list[int], list[Path], list[int], list[Path], list[int]]:
    """
    按类别分层划分训练集、验证集、测试集。

    分层划分能尽量保证 5 类花在三个集合中的比例一致。
    """
    rng = random.Random(seed)
    class_to_items: dict[int, list[Path]] = {}

    for path, label in zip(image_paths, labels):
        class_to_items.setdefault(label, []).append(path)

    train_paths, train_labels = [], []
    val_paths, val_labels = [], []
    test_paths, test_labels = [], []

    for label, paths in class_to_items.items():
        paths = paths[:]
        rng.shuffle(paths)

        n_total = len(paths)
        n_test = max(1, int(n_total * test_ratio))
        n_val = max(1, int(n_total * val_ratio))

        test_part = paths[:n_test]
        val_part = paths[n_test:n_test + n_val]
        train_part = paths[n_test + n_val:]

        train_paths.extend(train_part)
        train_labels.extend([label] * len(train_part))
        val_paths.extend(val_part)
        val_labels.extend([label] * len(val_part))
        test_paths.extend(test_part)
        test_labels.extend([label] * len(test_part))

    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels


def decode_and_resize(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """读取图片文件、解码为 RGB、缩放尺寸，并把像素值归一化到 [0, 1]。"""
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def make_dataset(
    image_paths: list[Path],
    labels: list[int],
    training: bool = False,
) -> tf.data.Dataset:
    """根据图片路径和标签构建高效 tf.data 数据流水线。"""
    path_strings = [str(p) for p in image_paths]
    ds = tf.data.Dataset.from_tensor_slices((path_strings, labels))

    if training:
        ds = ds.shuffle(buffer_size=len(path_strings), seed=SEED, reshuffle_each_iteration=True)

    ds = ds.map(decode_and_resize, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


# ----------------------------- CNN 模型搭建 -----------------------------

def build_cnn_model(num_classes: int) -> tf.keras.Model:
    """
    构建一个简洁的 CNN 分类模型。

    结构：数据增强 -> 多层卷积池化 -> 全局平均池化 -> 全连接分类。
    """
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMG_SIZE, 3)),
            data_augmentation,

            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D(),

            tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling2D(),

            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="flowers5_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ----------------------------- 训练、验证、测试与可视化 -----------------------------

def plot_training_curves(history: tf.keras.callbacks.History, save_path: Path) -> None:
    """绘制训练集和验证集的准确率、损失曲线。"""
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, "o-", label="Train Accuracy")
    plt.plot(epochs, val_acc, "o-", label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, "o-", label="Train Loss")
    plt.plot(epochs, val_loss, "o-", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    save_path: Path,
) -> None:
    """绘制测试集混淆矩阵，观察每个类别的识别效果。"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(np.arange(len(class_names)), class_names, rotation=35, ha="right")
    plt.yticks(np.arange(len(class_names)), class_names)
    plt.colorbar()

    # 在每个方格中写入数量，方便课程设计报告截图展示。
    threshold = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate_and_visualize(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: list[str],
    output_dir: Path,
) -> None:
    """在测试集上评估模型，并保存混淆矩阵。"""
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"测试集 Loss: {test_loss:.4f}")
    print(f"测试集 Accuracy: {test_acc:.4f}")

    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    plot_confusion_matrix(
        np.array(y_true),
        np.array(y_pred),
        class_names,
        output_dir / "confusion_matrix.png",
    )


# ----------------------------- 单张图片预测 -----------------------------

def predict_single_image(
    model: tf.keras.Model,
    image_path: Path,
    class_names: list[str],
) -> tuple[str, float]:
    """对单张图片进行预测，返回预测类别和置信度。"""
    image = tf.io.read_file(str(image_path))
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, axis=0)  # 增加 batch 维度：[1, H, W, C]

    probs = model.predict(image, verbose=0)[0]
    pred_index = int(np.argmax(probs))
    return class_names[pred_index], float(probs[pred_index])


# ----------------------------- 主流程 -----------------------------

def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="基于 CNN 的 Flowers-5 花卉识别系统")
    parser.add_argument("--data_dir", type=str, default="./Flowers-5", help="Flowers-5 数据集路径")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="模型与图像输出目录")
    parser.add_argument("--predict", type=str, default=None, help="可选：训练结束后预测单张图片")
    parser.add_argument("--model_path", type=str, default=None, help="可选：加载已有 .keras 模型进行预测")
    parser.add_argument("--download_sample", action="store_true", help="自动下载官方 5 类花卉示例数据集")
    return parser.parse_args()


def main() -> None:
    set_seed()
    args = parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.download_sample and not data_dir.exists():
        print("未找到本地数据集，开始下载官方 5 类花卉示例数据集...")
        data_dir = download_sample_flowers(output_dir)
        print(f"示例数据集路径：{data_dir}")

    image_paths, labels, class_names = collect_image_paths(data_dir)
    print(f"类别名称：{class_names}")
    print(f"图片总数：{len(image_paths)}")

    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = stratified_split(
        image_paths, labels
    )
    print(f"训练集：{len(train_paths)}，验证集：{len(val_paths)}，测试集：{len(test_paths)}")

    train_ds = make_dataset(train_paths, train_labels, training=True)
    val_ds = make_dataset(val_paths, val_labels)
    test_ds = make_dataset(test_paths, test_labels)

    class_file = output_dir / "class_names.json"
    class_file.write_text(json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.model_path:
        print(f"加载已有模型：{args.model_path}")
        model = tf.keras.models.load_model(args.model_path)
    else:
        model = build_cnn_model(num_classes=len(class_names))
        model.summary()

        callbacks = [
            # 如果验证集准确率连续 6 轮没有提升，则提前停止，避免过拟合。
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=6,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(output_dir / "best_flower_cnn.keras"),
                monitor="val_accuracy",
                save_best_only=True,
            ),
        ]

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
        )
        plot_training_curves(history, output_dir / "training_curves.png")
        model.save(output_dir / "final_flower_cnn.keras")

    evaluate_and_visualize(model, test_ds, class_names, output_dir)

    if args.predict:
        pred_class, confidence = predict_single_image(model, Path(args.predict), class_names)
        print(f"单张图片预测结果：{pred_class}，置信度：{confidence:.4f}")

    print(f"结果已保存到：{output_dir.resolve()}")


if __name__ == "__main__":
    main()
