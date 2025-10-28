# Фреймворк для глибинного навчання
import tensorflow as tf
from scipy.ndimage import label
#Підмодулі keras для створення моделі
from tensorflow.keras import layers, models, datasets
#
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# Для візуалізації
import matplotlib.pyplot as plt

# Завантаження датасету (данних) для навчання CIFAR-10
# 50 000 train + 10 000 test
(X_train, y_train), (X_test, y_test) = datasets.cifar10.load_data()

# Нормалізацыя зоображень (перетворення значення пікселів з 0-255 в 0.0-1.0)
X_train, X_test = X_train /255.0, X_test / 255.0

#Список назв класів зоображень (назв об`єктів)
class_names = [
    'літак', 'автомобіль', 'птах', 'кіт', 'олень',
    'собака', 'жаба', 'кінь', 'корабель', 'вантажівка'
]
# from  main import  class_names
# Перевірка прикладів з набору данних для навчання
# Розмір сітки зображення
plt.figure(figsize=(8, 8))
for i in range(9):
    plt.subplot(3, 3, i+1) # сітка зоображень 3х3
    plt.imshow(X_train[i]) #Показ зображення
    plt.title(class_names[int(y_train[i])])
    plt.axis('off') # Прибирання осей
plt.show() #Виведення зоображення

#Створення генератора для аугментації зображень
datagen = ImageDataGenerator(
    rotation_range=15, #Випадкове повертання до 15 градусів
    width_shift_range=0.1, # Зсув горизонтальний
    height_shift_range=0.1, # Зсув вертикальний
    horizontal_flip=True, #Горизонтальні відображення
)
#Підготовка генератора на навчальних данних
datagen.fit(X_train)

# Побудова покраженої моделі СNN
model = models.Sequential([
    # Block 1
    #Перший згортковий шар
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    #Нормалізація для стабільного навчання
    layers.BatchNormalization(),
    #
    #Другий згортковий шар
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    # Зменьшити розміру зображеня вдвічі
    layers.MaxPooling2D((2, 2)),
    #Випадкове вимкнення 25% нейронів (проти перенавчання)
    layers.Dropout(0.25),
    # === Block 2 ===
    # 3-й згортковий шар
    layers.Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    #Нормалізація для стабільного навчання
    layers.BatchNormalization(),
    #
    #4-й згортковий шар
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    # ---
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # === Block 3 ===
    # 5-й згортковий шар
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.4),

    # === Пов'язані шари ===
    # Перетворення 3D данних в 1 d вектор
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    #Вихідний шар 10 класів (назв об'єктів)
    layers.Dense(10, activation='softmax'),
])
#Компіляція моделі
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
#Навчання моделі з використанням аугментації
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    epochs=25,
    validation_data=(X_test, y_test),
)

#Оцінка точності
test_loss, test_acc = model.evaluate(X_test,y_test, verbose=2)
print(f'\nТочність моделі на тестових даних: {test_acc: 2%}')

#Графік точності
plt.figure(figsize=(6, 4))
#Точність при навчанні
plt.plot(history.history['accuracy'], label='Тренування')
# Точність на тестових даних
plt.plot(history.history['val_accuracy'], label='Валідація')
plt.xlabel('Єпоха')
plt.xlabel('Точність')
plt.legend()
plt.title('дінаміка навчання моделі')
plt.show()

#збереження моделі
MODEL_PATH = 'model.h5'
# from main import MODEL_PATH
model.save(MODEL_PATH)

#Збереження данних для навчання
import numpy as np
np.save('X_train.npy', X_train)
np.save('X_test.npy', X_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

#Збереження історії навчання
import json
with open('history.json', 'w') as f:
    json.dump(history.history, f)