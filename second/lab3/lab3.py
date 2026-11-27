import keras
import tensorflow_datasets as tfds
import tensorflow
import numpy as np

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# Функция генерации результата
def generate(seed, n):
        ids = text_vectorization([seed]).numpy().ravel().tolist() # токенезация входного параметра seed
        ids = ([0] * seq_len + ids)[-seq_len:]  # дополняем до длины 96         
        out = seed # результат включает в себя начальную строку
        for _ in range(n):
            logits = model(np.array([ids[-seq_len:]]), training=False)[0, -1].numpy()  # батч, размером 1 состоящий из последних 96 символов
                                                                            # на выходе получаем логиты [batch, seq_len, size_dict]
            probs = np.exp(logits - logits.max()); probs /= probs.sum()    # подсчет вероятности 
            nxt = int(np.random.choice(len(probs), p=probs)) # стохастическая генерация
            out += idx_to_char[nxt] # складываем в ответ символы
            ids.append(nxt)
        return out

# Используем роман Гордость и предубеждение
url = "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"
path = tensorflow.keras.utils.get_file("pride_and_prejudice.txt", url) # скачиваем с сайта в текстовик 
with open(path, "r", encoding="utf-8") as f:
    text = f.read() # складываем строки

n = len(text)
i1, i2 = int(0.8 * n), int(0.9 * n) 
train_text = text[:i1] # 80% от исходного текста
validation_text   = text[i1:i2] # 10% на валидацию
test_text  = text[i2:] # 10% на тест

# делаем слой векторизации, создаем словарь где каждому символу сопоставляем целочисленный индекс
text_vectorization = keras.layers.TextVectorization(
        max_tokens=100, #кол-во символов, ограничение словаря 
        output_mode="int", 
        split="character", # разбиваем по символам
        standardize=None # без приведения регистра
    )
text_vectorization.adapt([train_text])
vocab_size = len(text_vectorization.get_vocabulary())

train_ids = text_vectorization([train_text]).numpy().ravel() # получаем тренировочный словарь
test_ids = text_vectorization([test_text]).numpy().ravel() # делаем то же самое с тестовой и валидационной выборке
val_ids   = text_vectorization([validation_text]).numpy().ravel()

i = int(input("Если обучить модель, то 1. Если тестировать - 2: "))
if i == 1:
    seq_len = 96 # длина окна
    batch_size = 128 # размер батча
    def make_dataset(ids, seq_len, batch_size, shuffle=False): # формируем обучающие пары
        ds = tensorflow.data.Dataset.from_tensor_slices(ids)
        ds = ds.window(seq_len + 1, shift=8, drop_remainder=True) # сдвиг на 8, создает перекрытие окон данные используются эффективнее 
        ds = ds.flat_map(lambda w: w.batch(seq_len + 1, drop_remainder=True))
        ds = ds.map(lambda w: (w[:-1], w[1:]))
        if shuffle:
            ds = ds.cache().shuffle(10_000) # перемешиваем 10к символов
        return ds.batch(batch_size).prefetch(tensorflow.data.AUTOTUNE) 

    train_ds = make_dataset(train_ids, seq_len, batch_size, shuffle=True) # получаем пары из тренировочной выборке и перемешиваем только ее
    test_ds = make_dataset(test_ids, seq_len, batch_size) # получаем пары из тестовой выборки
    val_ds = make_dataset(val_ids, seq_len, batch_size) # и тоже самое из валидационной выборки

    # Создаем рекурентную сеть, предсказываем распределение над словарем на каждом шаге последовательности
    inputs = keras.Input(shape=(seq_len,), dtype="int64") # создаем входной слой 
    x = keras.layers.Embedding(vocab_size, 128)(inputs) # Переводит дискретный индекс символа в вектор размерности 128. Слой запоминает схожесть символов
    x = keras.layers.LSTM(384, return_sequences=True)(x) # Рекурентный слой с длительной краткосрочной памятью. Реализуется механизм гейтов. 
                                                         # Решает проблему затухающего градиента обычной RNN и позволяет помнить модели помнит контекст
    x = keras.layers.Dropout(0.2)(x) # избавляемся от перебучения 
    outputs = keras.layers.Dense(vocab_size)(x) # создаем полносвязный слой. выходы - размерность словаря
    model = keras.Model(inputs, outputs) 
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-4, clipnorm=1.0),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), 
        metrics=['sparse_categorical_accuracy']) # доля шагов, где argmax прогноза совпал с истинным символом
     
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint( 
            "best_model.keras",
            monitor="val_sparse_categorical_accuracy",
            save_best_only=True, mode='max', verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_sparse_categorical_accuracy",
            patience=6, mode="max",
            restore_best_weights=True, verbose=1
        )
    ]

    model.fit(
        train_ds, 
        validation_data=val_ds, 
        epochs=60, 
        callbacks=callbacks)


    best = keras.models.load_model('best_model.keras')
    val_loss, val_acc = best.evaluate(test_ds)
    print(f"Acc: {val_acc}")

if i == 2:
    model = keras.models.load_model('best_model.keras')

    idx_to_char = dict(enumerate(text_vectorization.get_vocabulary()))
    seq_len = 96

    print("\n\n")
    print(generate("Vanity and pride are different things, though the words are often used synonymously.", 40))

