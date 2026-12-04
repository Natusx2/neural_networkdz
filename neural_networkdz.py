"""Класифікація двовимірних точок за допомогою TensorFlow/Keras."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras


SEED = 42
POINT_COUNT = 1000
TRAIN_SHARE = 0.8
EPOCHS = 100
BATCH_SIZE = 32


def class_labels(points):
    return (points.sum(axis=1) >= 1.0).astype(np.int32)


def save_predictions(points, groups, labels, predictions, probabilities):
    with open("point_predictions.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("group", "x1", "x2", "true_class", "predicted_class", "probability_class_1"))
        for group, (x1, x2), label, prediction, probability in zip(
            groups, points, labels, predictions, probabilities
        ):
            writer.writerow((group, x1, x2, label, prediction, f"{probability:.9g}"))


def save_training_graphs(history):
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

    loss_ax.plot(epochs, history["loss"], color="#255D9C", linewidth=2)
    loss_ax.set(title="Функція втрат (Loss)", xlabel="Епоха", ylabel="Бінарна крос-ентропія")

    accuracy_ax.plot(epochs, np.array(history["accuracy"]) * 100, color="#1D7F65", linewidth=2)
    accuracy_ax.set(title="Точність (Accuracy)", xlabel="Епоха", ylabel="Точність, %")
    accuracy_ax.set_ylim(top=101)

    for axis in (loss_ax, accuracy_ax):
        axis.set_xlim(left=1)
        axis.grid(alpha=0.25)

    fig.savefig("training_history.png", dpi=160)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)

    points = rng.random((POINT_COUNT, 2), dtype=np.float32)
    labels = class_labels(points)
    train_count = int(POINT_COUNT * TRAIN_SHARE)
    x_train, x_test = points[:train_count], points[train_count:]
    y_train, y_test = labels[:train_count], labels[train_count:]
    print(f"Точок для навчання — {len(x_train)}. Точок для тестування — {len(x_test)}.", flush=True)

    model = keras.Sequential([
        keras.Input(shape=(2,)),
        keras.layers.Dense(4, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.02),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    ).history

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nТочність на тестовій вибірці — {test_accuracy:.2%}")
    print(f"Функція втрат на тестовій вибірці — {test_loss:.4f}")

    new_points = np.array([
        [0.10, 0.25],
        [0.75, 0.50],
        [0.45, 0.45],
        [0.30, 0.75],
        [0.50, 0.50],
    ], dtype=np.float32)
    new_labels = class_labels(new_points)
    all_points = np.vstack((points, new_points))
    all_labels = np.concatenate((labels, new_labels))
    probabilities = model.predict(all_points, batch_size=BATCH_SIZE, verbose=0).ravel()
    predictions = (probabilities > 0.5).astype(np.int32)

    print("\nПередбачення для п'яти нових точок")
    for (x1, x2), label, prediction, probability in zip(
        new_points, new_labels, predictions[POINT_COUNT:], probabilities[POINT_COUNT:]
    ):
        print(f"({x1:.2f}, {x2:.2f}) → клас {prediction}, правильний клас {label}, P(1) = {probability:.4f}")

    groups = ["train"] * len(x_train) + ["test"] * len(x_test) + ["new"] * len(new_points)
    save_predictions(all_points, groups, all_labels, predictions, probabilities)
    save_training_graphs(history)
    print("\nПередбачення збережено в point_predictions.csv, графіки — у training_history.png.")


if __name__ == "__main__":
    main()
