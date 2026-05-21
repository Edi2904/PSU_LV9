import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Rescaling
from tensorflow.keras.callbacks import ModelCheckpoint, TensorBoard
from sklearn.metrics import confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

train_ds = image_dataset_from_directory(
    directory='gtsrb/Train',
    labels='inferred',
    label_mode='categorical',
    batch_size=32,
    subset='training',
    seed=123,
    validation_split=0.2,
    image_size=(48, 48)
)

validation_ds = image_dataset_from_directory(
    directory='gtsrb/Train',
    labels='inferred',
    label_mode='categorical',
    batch_size=32,
    subset='validation',
    seed=123,
    validation_split=0.2,
    image_size=(48, 48)
)

test_ds = image_dataset_from_directory(
    directory='gtsrb/Test',
    labels='inferred',
    label_mode='categorical',
    batch_size=32,
    image_size=(48, 48),
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
validation_ds = validation_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

model = Sequential([
    Rescaling(1./255, input_shape=(48, 48, 3)),

    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(512, activation='relu'),
    Dropout(0.5),

    Dense(43, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

checkpoint = ModelCheckpoint(
    'najbolji_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max'
)

tensorboard = TensorBoard(
    log_dir='logs'
)

model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=15,
    callbacks=[checkpoint, tensorboard]
)

model = tf.keras.models.load_model('najbolji_model.keras')

gubitak, tocnost = model.evaluate(test_ds)

print("Točnost na testnom skupu:", tocnost)

y_true = np.concatenate([y for x, y in test_ds], axis=0)
y_true = np.argmax(y_true, axis=1)

y_pred = model.predict(test_ds)
y_pred = np.argmax(y_pred, axis=1)

matrica_zabune = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(15, 15))
sns.heatmap(matrica_zabune, cmap='Blues')
plt.xlabel("Predviđena klasa")
plt.ylabel("Stvarna klasa")
plt.title("Matrica zabune")
plt.show()



