import argparse
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "lab5_results"
DATA_DIR = BASE_DIR / "data"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
SEED = 42
DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "puneet6060/intel-image-classification"
)
DATASET_ARCHIVE_NAME = "intel-image-classification.zip"

parser = argparse.ArgumentParser(
    description="Лабораторная работа №5: свёрточная нейронная сеть на Keras"
)
parser.add_argument("--epochs", type=int, default=15, help="число эпох обучения")
parser.add_argument("--batch-size", type=int, default=32, help="размер батча")
parser.add_argument("--img-size", type=int, default=64, help="сторона изображения")
parser.add_argument(
    "--limit-train",
    type=int,
    default=12000,
    help="сколько изображений использовать для обучения (0 — все)",
)
parser.add_argument(
    "--limit-test",
    type=int,
    default=2000,
    help="сколько изображений использовать для теста (0 — все)",
)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=DATA_DIR,
    help="папка с датасетом Kaggle",
)
parser.add_argument(
    "--no-show", action="store_true", help="не открывать окна с графиками"
)
parser.add_argument(
    "--no-download",
    action="store_true",
    help="не скачивать датасет автоматически",
)
args = parser.parse_args()

if args.no_show:
    plt.switch_backend("Agg")

ARCHIVE_PATH = args.data_dir / DATASET_ARCHIVE_NAME

if RESULT_DIR.exists():
    shutil.rmtree(RESULT_DIR)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

keras.utils.set_random_seed(SEED)
AUTOTUNE = tf.data.AUTOTUNE


def is_image_dir(path):
    try:
        return any(
            item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
            for item in path.iterdir()
        )
    except OSError:
        return False


def has_class_subdirs(path):
    if not path.is_dir():
        return False
    class_dirs = [item for item in path.iterdir() if item.is_dir()]
    if len(class_dirs) < 2:
        return False
    return sum(1 for item in class_dirs if is_image_dir(item)) >= 2


def resolve_split_dir(path):
    """Возвращает папку с классами, разворачивая лишний уровень вложенности."""
    if has_class_subdirs(path):
        return path
    try:
        subdirs = [item for item in path.iterdir() if item.is_dir()]
    except OSError:
        return None
    if len(subdirs) == 1 and has_class_subdirs(subdirs[0]):
        return subdirs[0]
    return None


def find_split_dirs(root):
    if not root.is_dir():
        return None, None

    candidates = [
        ("train", "test"),
        ("seg_train", "seg_test"),
        ("Training", "Testing"),
        ("training", "testing"),
    ]

    bases = [root]
    try:
        bases += [item for item in sorted(root.iterdir()) if item.is_dir()]
    except OSError:
        pass

    for base in bases:
        for train_name, test_name in candidates:
            train_dir = resolve_split_dir(base / train_name)
            if train_dir is not None:
                test_dir = resolve_split_dir(base / test_name)
                return train_dir, test_dir

    if has_class_subdirs(root):
        return root, None

    class_bases = [item for item in bases[1:] if has_class_subdirs(item)]
    if len(class_bases) == 1:
        return class_bases[0], None

    return None, None


def take_limit(dataset, limit):
    if not limit:
        return dataset
    steps = max(1, limit // args.batch_size)
    return dataset.take(steps)


def download_dataset(url, destination):
    """Скачивает архив датасета, печатая прогресс."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        with open(destination, "wb") as file:
            while True:
                chunk = response.read(1024 * 512)
                if not chunk:
                    break
                file.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded * 100.0 / total
                    print(
                        f"\r  {downloaded / 1048576:6.1f} / "
                        f"{total / 1048576:6.1f} МБ ({percent:5.1f}%)",
                        end="",
                        flush=True,
                    )
    print()


def extract_dataset(archive, destination):
    """Распаковывает архив датасета в указанную папку."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as archive_file:
        members = archive_file.infolist()
        print(f"  Распаковка {len(members)} файлов в «{destination}» ...")
        archive_file.extractall(destination)


def count_images(directory, class_names):
    rows = []
    for name in class_names:
        count = 0
        with os.scandir(directory / name) as entries:
            for entry in entries:
                if entry.is_file() and Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS:
                    count += 1
        rows.append({"класс": name, "изображений": count})
    return pd.DataFrame(rows)


def load_directory_dataset(train_dir, test_dir):
    image_size = (args.img_size, args.img_size)
    train_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=image_size,
        batch_size=args.batch_size,
        label_mode="int",
    )
    val_ds = keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=image_size,
        batch_size=args.batch_size,
        label_mode="int",
    )
    class_names = train_ds.class_names

    if test_dir is not None:
        test_ds = keras.utils.image_dataset_from_directory(
            test_dir,
            shuffle=False,
            image_size=image_size,
            batch_size=args.batch_size,
            label_mode="int",
        )
        if set(test_ds.class_names) != set(class_names):
            raise ValueError(
                f"Набор классов в «{test_dir}» не совпадает с обучающей папкой: "
                f"{test_ds.class_names} != {class_names}"
            )
        test_note = f"тестовая папка «{test_dir.name}»"
    else:
        val_batches = tf.data.experimental.cardinality(val_ds).numpy()
        test_ds = val_ds.take(max(1, val_batches // 2))
        val_ds = val_ds.skip(val_batches // 2)
        test_note = "половина валидационной выборки"

    # Перемешиваем отдельные изображения (а не батчи), чтобы ограничение
    # теста не оставляло в выборке только один класс. Фиксированный seed и
    # reshuffle_each_iteration=False сохраняют порядок между проходами.
    test_ds = (
        test_ds.unbatch()
        .shuffle(
            buffer_size=10000, seed=SEED, reshuffle_each_iteration=False
        )
        .batch(args.batch_size)
    )

    train_ds = take_limit(train_ds, args.limit_train)
    test_ds = take_limit(test_ds, args.limit_test)

    return train_ds, val_ds, test_ds, class_names, test_note


def load_cifar10():
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train = y_train.ravel()
    y_test = y_test.ravel()

    rng = np.random.default_rng(SEED)
    if args.limit_train and args.limit_train < len(x_train):
        indices = rng.permutation(len(x_train))[: args.limit_train]
        x_train, y_train = x_train[indices], y_train[indices]
    if args.limit_test and args.limit_test < len(x_test):
        indices = rng.permutation(len(x_test))[: args.limit_test]
        x_test, y_test = x_test[indices], y_test[indices]

    image_size = (args.img_size, args.img_size)

    def resize(images, labels):
        images = tf.image.resize(images, image_size)
        return images, labels

    val_size = max(1, int(0.1 * len(x_train)))
    x_val, y_val = x_train[:val_size], y_train[:val_size]
    x_train, y_train = x_train[val_size:], y_train[val_size:]

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(min(len(x_train), 10000), seed=SEED)
        .map(resize, num_parallel_calls=AUTOTUNE)
        .batch(args.batch_size)
        .prefetch(AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
        .map(resize, num_parallel_calls=AUTOTUNE)
        .batch(args.batch_size)
        .prefetch(AUTOTUNE)
    )
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .map(resize, num_parallel_calls=AUTOTUNE)
        .batch(args.batch_size)
        .prefetch(AUTOTUNE)
    )

    counts = pd.Series(y_train).value_counts().sort_index()
    counts_df = pd.DataFrame(
        {
            "класс": [CIFAR10_CLASSES[index] for index in counts.index],
            "изображений": counts.to_numpy(),
        }
    )
    return train_ds, val_ds, test_ds, CIFAR10_CLASSES, counts_df, "CIFAR-10 (встроенный набор Keras)"


def build_cnn(num_classes):
    model = keras.Sequential(
        [
            keras.Input(shape=(args.img_size, args.img_size, 3)),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ------------------------------------------------------------------------------
# 1. Загрузка данных
# ------------------------------------------------------------------------------
print("=" * 72)
print("1. Подготовка данных")
print("=" * 72)

train_dir, test_dir = find_split_dirs(args.data_dir)

if train_dir is None:
    if args.no_download:
        print(
            "Датасет не найден, автозагрузка отключена (--no-download). "
            "Используется встроенный набор CIFAR-10."
        )
    else:
        print(
            "Датасет не найден. Скачиваю Intel Image Classification "
            f"(~352 МБ) в «{args.data_dir}» ..."
        )
        try:
            if not ARCHIVE_PATH.exists():
                download_dataset(DATASET_URL, ARCHIVE_PATH)
            extract_dataset(ARCHIVE_PATH, args.data_dir)
            ARCHIVE_PATH.unlink(missing_ok=True)
            train_dir, test_dir = find_split_dirs(args.data_dir)
            if train_dir is None:
                print(
                    "Архив распакован, но структура классов не распознана. "
                    "Используется встроенный набор CIFAR-10."
                )
        except (OSError, zipfile.BadZipFile) as error:
            print(f"\nНе удалось получить датасет: {error}")
            print("Используется встроенный набор CIFAR-10.")
            ARCHIVE_PATH.unlink(missing_ok=True)
            train_dir, test_dir = None, None

if train_dir is not None:
    (
        train_ds,
        val_ds,
        test_ds,
        class_names,
        test_note,
    ) = load_directory_dataset(train_dir, test_dir)
    counts_df = count_images(train_dir, class_names)
    source_name = f"датасет Kaggle: {train_dir}"
else:
    (
        train_ds,
        val_ds,
        test_ds,
        class_names,
        counts_df,
        source_name,
    ) = load_cifar10()
    test_note = "тестовая выборка CIFAR-10"

num_classes = len(class_names)

train_batches = int(tf.data.experimental.cardinality(train_ds).numpy())
val_batches = int(tf.data.experimental.cardinality(val_ds).numpy())
test_batches = int(tf.data.experimental.cardinality(test_ds).numpy())

print(f"Источник данных: {source_name}")
print(f"Классов: {num_classes}, размер изображения: {args.img_size}x{args.img_size}")
print(
    f"Батчей (размер {args.batch_size}): обучение {train_batches}, "
    f"валидация {val_batches}, тест {test_batches}"
)
print(f"Тестовая выборка: {test_note}")
print("\nРаспределение классов:")
print(counts_df.to_string(index=False))

counts_df.to_csv(RESULT_DIR / "dataset_info.csv", index=False, encoding="utf-8-sig")

with open(RESULT_DIR / "dataset_info.txt", "w", encoding="utf-8") as file:
    file.write(f"Источник: {source_name}\n")
    file.write(f"Классов: {num_classes}\n")
    file.write(f"Размер изображения: {args.img_size}x{args.img_size}\n")
    file.write(f"Батч: {args.batch_size}, эпох: {args.epochs}\n")
    file.write(f"Тест: {test_note}\n")

# ------------------------------------------------------------------------------
# 2. Архитектура сети
# ------------------------------------------------------------------------------
print("\n" + "=" * 72)
print("2. Архитектура свёрточной сети")
print("=" * 72)

model = build_cnn(num_classes)

summary_lines = []
model.summary(print_fn=lambda line, **kwargs: summary_lines.append(line))
print("\n".join(summary_lines))
with open(RESULT_DIR / "model_summary.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(summary_lines) + "\n")

# ------------------------------------------------------------------------------
# 3. Обучение
# ------------------------------------------------------------------------------
print("\n" + "=" * 72)
print("3. Обучение модели")
print("=" * 72)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        filepath=str(RESULT_DIR / "best_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
]

started = time.perf_counter()
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=args.epochs,
    callbacks=callbacks,
    shuffle=False,
    verbose=2,
)
training_time = time.perf_counter() - started
print(f"\nВремя обучения: {training_time:.1f} с")

history_df = pd.DataFrame(history.history)
history_df.index = np.arange(1, len(history_df) + 1)
history_df.index.name = "epoch"
history_df.to_csv(RESULT_DIR / "history.csv", encoding="utf-8-sig")
print(history_df.round(4).to_string())

best_epoch = int(np.argmin(history.history["val_loss"]) + 1)

epochs_range = history_df.index.to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
if len(epochs_range) <= 20:
    for axis in axes:
        axis.set_xticks(epochs_range)
axes[0].plot(epochs_range, history_df["loss"], "o-", label="Обучение")
axes[0].plot(
    epochs_range, history_df["val_loss"], "s-", label="Валидация"
)
axes[0].axvline(
    best_epoch, color="grey", linestyle="--", alpha=0.7,
    label=f"Лучшая эпоха ({best_epoch})",
)
axes[0].set_xlabel("Эпоха")
axes[0].set_ylabel("Категориальная кросс-энтропия")
axes[0].set_title("Функция потерь")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend()

axes[1].plot(epochs_range, history_df["accuracy"], "o-", label="Обучение")
axes[1].plot(
    epochs_range, history_df["val_accuracy"], "s-", label="Валидация"
)
axes[1].axvline(
    best_epoch, color="grey", linestyle="--", alpha=0.7,
    label=f"Лучшая эпоха ({best_epoch})",
)
axes[1].set_xlabel("Эпоха")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Точность")
axes[1].set_ylim(0.0, 1.05)
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend()

fig.suptitle(
    "Лабораторная работа №5: обучение свёрточной сети",
    fontsize=15,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(RESULT_DIR / "training_curves.png", dpi=150)

# ------------------------------------------------------------------------------
# 4. Оценка качества
# ------------------------------------------------------------------------------
print("\n" + "=" * 72)
print("4. Оценка качества на тестовой выборке")
print("=" * 72)

test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")

probabilities = model.predict(test_ds, verbose=0)
y_pred = np.argmax(probabilities, axis=1)
y_true = np.concatenate([labels.numpy() for _, labels in test_ds]).astype(int)

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    digits=4,
    zero_division=0,
)
report_dict = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    digits=4,
    zero_division=0,
    output_dict=True,
)
print("\nОтчёт по классификации:")
print(report)
with open(RESULT_DIR / "classification_report.txt", "w", encoding="utf-8") as file:
    file.write(report)

macro_f1 = float(report_dict["macro avg"]["f1-score"])

matrix = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
matrix_df = pd.DataFrame(matrix, index=class_names, columns=class_names)
matrix_df.to_csv(RESULT_DIR / "confusion_matrix.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(max(7, num_classes), max(6, num_classes * 0.8)))
image = ax.imshow(matrix, cmap="Blues")
ax.set_xticks(np.arange(num_classes))
ax.set_yticks(np.arange(num_classes))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Предсказанный класс")
ax.set_ylabel("Истинный класс")
ax.set_title(
    f"Матрица ошибок (accuracy={test_accuracy:.3f})", fontsize=13
)
threshold = matrix.max() / 2.0
if num_classes <= 12:
    for row in range(num_classes):
        for column in range(num_classes):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=9,
            )
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)

# 4.1. Примеры изображений из обучающей выборки
fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for images, labels in train_ds.take(1):
    for index, ax in enumerate(axes.flat):
        if index >= len(images):
            ax.axis("off")
            continue
        ax.imshow(images[index].numpy().astype("uint8"))
        ax.set_title(class_names[int(labels[index])], fontsize=9)
        ax.axis("off")
fig.suptitle("Примеры изображений обучающей выборки", fontsize=14)
plt.tight_layout()
plt.savefig(RESULT_DIR / "sample_images.png", dpi=150)

# 4.2. Примеры предсказаний
fig, axes = plt.subplots(4, 4, figsize=(11, 11))
for images, labels in test_ds.take(1):
    batch_probabilities = model.predict(images, verbose=0)
    batch_pred = np.argmax(batch_probabilities, axis=1)
    for index, ax in enumerate(axes.flat):
        if index >= len(images):
            ax.axis("off")
            continue
        true_name = class_names[int(labels[index])]
        pred_name = class_names[int(batch_pred[index])]
        ax.imshow(images[index].numpy().astype("uint8"))
        ax.set_title(
            f"Истина: {true_name}\nПрогноз: {pred_name}",
            fontsize=9,
            color="green" if true_name == pred_name else "red",
        )
        ax.axis("off")
fig.suptitle("Примеры предсказаний модели", fontsize=14)
plt.tight_layout()
plt.savefig(RESULT_DIR / "predictions.png", dpi=150)

model.save(str(RESULT_DIR / "cnn_model.keras"))

# ------------------------------------------------------------------------------
# 5. Итоги
# ------------------------------------------------------------------------------
print("\n" + "=" * 72)
print("5. Итоги")
print("=" * 72)
print(f"Источник данных:          {source_name}")
print(f"Классов:                  {num_classes}")
print(f"Эпох обучено:             {len(history_df)} (лучшая — {best_epoch})")
print(f"Время обучения:           {training_time:.1f} с")
print(f"Test loss:                {test_loss:.4f}")
print(f"Test accuracy:            {test_accuracy:.4f}")
print(f"Макро F1:                 {macro_f1:.4f}")
print(f"\nВсе результаты сохранены в: {RESULT_DIR}")

if not args.no_show:
    plt.show()
