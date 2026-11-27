from keras.models import load_model
from PIL import Image
import numpy as np
import json
import matplotlib.pyplot as plt

# Модель без агментации
data =[]
with open("results_aug.json", "r") as f:
    data = json.load(f)

data_accuracy = data["accuracy"]
data_loss = data["loss"]
data_val = data["val_accuracy"]
data_val_loss = data["val_loss"]
epochs = [e for e in range(1, 61)]

plt.figure(figsize=(8, 6))
plt.plot(epochs, data_accuracy, marker="o", color="red", markersize="3")
plt.plot(epochs, data_val, marker="o", color="blue", markersize=3)
plt.xlabel("Эмохи")
plt.ylabel("Оценка")
plt.title("Оценка модели без аугментации")
plt.show()


class_name = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
model = load_model("model_aug.keras")

file_name = ["img/airplane.jpg", "img/car.jpg", "img/cat.jpg", "img/dog.jpg", "img/frog.jpg"]
for i in range(len(file_name)):
    img = Image.open(file_name[i]).convert("RGB").resize((32, 32))
    test_image = np.array(img, dtype="float32") / 255
    test_image = np.expand_dims(test_image, axis=0)

    prob = model.predict(test_image)[0]
    pred = np.argmax(prob)

    plt.figure(figsize=(10, 6))
    plt.bar(class_name, prob, color="#0f6ea6")
    plt.xticks(rotation=45)
    plt.ylabel("Вероятность")
    plt.title(f"Предсказание: {class_name[pred]} ({prob[pred]:.2%})")
    plt.show()

