import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

model = tf.keras.models.load_model("best_model.keras", compile=False)

image_path = "img/cat.jpg"

image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))
image = np.array(image, dtype=np.float32) / 255.0
input_image = np.expand_dims(image, axis=0)
prediction = model.predict(input_image)
mask = np.argmax(prediction[0], axis=-1)


plt.figure(figsize=(18, 8))
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Original image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="viridis", vmin=0, vmax=2)
plt.title("Predicted segmentation")
plt.axis("off")

plt.tight_layout()
plt.show()


