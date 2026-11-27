from datasets import load_from_disk
import keras
from keras import layers
import numpy as np
import json
from sklearn.model_selection import train_test_split

ds = load_from_disk("cifar-10")

train = ds["train"] # вытянули тренировочную 
test = ds["test"] # и тестовую выборки

train_images = np.array(train["img"], dtype="float32") / 255 # Достали изображения из тренировочной выборки + выполнили нормализацию
train_labels = np.array(train["label"]) # Достали имена полей картинок

test_images = np.array(test["img"], dtype="float32") / 255 # Достали изображения из тестовой выборки + выполнили нормализацию
test_labels = np.array(test["label"]) # Достали имена полей картинок

train_images, val_images, train_labels, val_labels = train_test_split( # разбиваем train на train/val как 80% и 20%
    train_images, train_labels,
    test_size=0.2,
    random_state=42
)

# Создаем и наполняем модель
# За основу была взята VGG подобная архитектура
inputs = keras.Input(shape=(32, 32, 3)) # входные параметры
x = layers.RandomFlip("horizontal")(inputs) # Горизонтальное отражение
x = layers.RandomFlip("vertical")(x) # Вертикальное отражение
x = layers.RandomRotation(0.03)(x) # Поворот на 0.3 радиан
x = layers.RandomZoom(0.1)(x) # Приближение изображения
x= layers.RandomTranslation(0.1, 0.1)(x)

x = layers.Conv2D(filters=64, kernel_size=3, padding="same")(x) # сверточный слой с 64 фильтрами, ядром 3на3 c дополнением краев изображения
x = layers.BatchNormalization()(x)     # нормализуем карту признаков между слоями
x = layers.Activation("relu")(x) # Функция активации RELU
x = layers.Conv2D(filters=64, kernel_size=3, padding="same")(x) # повторяем сверточный слой
x = layers.BatchNormalization()(x)     # нормализуем карту признаков между слоями
x = layers.Activation("relu")(x) # Функция активации RELU
x = layers.MaxPooling2D(pool_size=2)(x) # уменьшаем размерность изображения с 32на32 до 16на 16

x = layers.Conv2D(filters=128, kernel_size=3, padding="same")(x) # сверточный слой с 128 фильтрами, ядром 3на3 c дополнением краев изображения
x = layers.BatchNormalization()(x)     # нормализуем карту признаков между слоями
x = layers.Activation("relu")(x) # Функция активации RELU
x = layers.Conv2D(filters=128, kernel_size=3, padding="same")(x) # повторяем сверточный слой
x = layers.BatchNormalization()(x)     # нормализуем карту признаков между слоями
x = layers.Activation("relu")(x) # Функция активации RELU
x = layers.MaxPooling2D(pool_size=2)(x) # уменьшаем размерность изображения с 16на16 до 8на8

x = layers.SpatialDropout2D(0.2)(x)

x = layers.Conv2D(filters=256, kernel_size=3, padding="same")(x) # сверточный слой с 256 фильтрами, ядром 3на3 c дополнением краев изображения
x = layers.BatchNormalization()(x)     # нормализуем карту признаков между слоями
x = layers.Activation("relu")(x) # Функция активации RELU
x = layers.Conv2D(filters=256, kernel_size=3, padding="same")(x) # повторяем сверточный слой
x = layers.BatchNormalization()(x)     # нормализуем карту признаков между слоями
x = layers.Activation("relu")(x) # Функция активации RELU

x = layers.GlobalAveragePooling2D()(x) # усредняем по пространуству
x = layers.Dropout(0.5)(x) # отключаем случайные 50%
outputs = layers.Dense(10, activation="softmax")(x) # полносвязный слой

lr_schedule = keras.optimizers.schedules.CosineDecay( # уменьшаем lr по закону косинуса на каждой эпохе 
    initial_learning_rate=1e-3,
    decay_steps= 60 * (len(train_images) // 128),
    alpha=1e-5,
)

model = keras.Model(inputs=inputs, outputs=outputs)  # создаем модель
model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(train_images, train_labels, epochs=60, validation_data=(val_images, val_labels), batch_size=128) # обучаем

with open("results_aug.json", "w", encoding="utf-8") as file:
    json.dump(history.history, file, indent=2)

test_loss, test_acc = model.evaluate(test_images, test_labels) # проверяем на тестовой выборке
print(f"Accuracy: {test_acc:.3f}")
model.save("model_aug.keras")