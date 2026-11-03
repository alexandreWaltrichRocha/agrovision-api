"""Treina uma CNN do zero (Keras) para classificar a saúde de folhas."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

BASE = Path("datasets/plantvillage")
IMG = (128, 128)
BATCH = 32
EPOCHS = 25
OUT = Path("reports")
OUT.mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
keras.utils.set_random_seed(42)

kw = dict(image_size=IMG, batch_size=BATCH, label_mode="int")
train = keras.utils.image_dataset_from_directory(BASE / "train", shuffle=True, seed=42, **kw)
val = keras.utils.image_dataset_from_directory(BASE / "val", shuffle=False, **kw)
test = keras.utils.image_dataset_from_directory(BASE / "test", shuffle=False, **kw)
class_names = train.class_names
json.dump(class_names, open("models/class_names.json", "w"), ensure_ascii=False, indent=2)
AUTO = tf.data.AUTOTUNE
train, val, test = (d.prefetch(AUTO) for d in (train, val, test))

# Data augmentation (só é aplicado durante o treino)
aug = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),  # simula variação de iluminação
], name="augmentation")

inputs = keras.Input(shape=IMG + (3,))
x = aug(inputs)
x = layers.Rescaling(1.0 / 255)(x)
for filtros in (32, 64, 128, 128):          # convolução + pooling
    x = layers.Conv2D(filtros, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
x = layers.Flatten()(x)                      # achata o mapa de features
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.5)(x)                   # reduz overfitting
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = keras.Model(inputs, outputs, name="cnn_folhas")
model.summary()

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
cbs = [
    keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
    keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5),
]
hist = model.fit(train, validation_data=val, epochs=EPOCHS, callbacks=cbs)
model.save("models/cnn_folhas.keras")

# Curvas de treino (diagnóstico de over/underfitting)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, m in zip(ax, ("accuracy", "loss")):
    a.plot(hist.history[m], label="treino")
    a.plot(hist.history["val_" + m], label="validação")
    a.set_title(m)
    a.legend()
plt.savefig(OUT / "cnn_curvas.png", dpi=120)
plt.close()

# Avaliação no teste
y_true = np.concatenate([y.numpy() for _, y in test])
y_pred = np.argmax(model.predict(test), axis=1)
rel = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
json.dump(rel, open(OUT / "cnn_metricas.json", "w"), indent=2)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(14, 12))
sns.heatmap(cm, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.tight_layout()
plt.savefig(OUT / "cnn_confusao.png", dpi=110)

# Análise de erros: pares de classes mais confundidos
np.fill_diagonal(cm, 0)
print("\nTop 5 confusões (real -> previsto):")
for idx in np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1][:5], cm.shape))[0]:
    print(f"{class_names[idx[0]]} -> {class_names[idx[1]]}: {cm[idx[0], idx[1]]}")
