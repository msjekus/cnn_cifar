import os

from  tensorflow.keras.models import  load_model
from  tensorflow.keras import  models

# class_names = [
#     'літак', 'автомобіль', 'птах', 'кіт', 'олень',
#     'собака', 'жаба', 'кінь', 'корабель', 'вантажівка'
# ]
from learning import MODEL_PATH
from learning import class_names
# MODEL_PATH = 'model.h5'

if not os.path.exists(MODEL_PATH):
    # LEARNING
    import  learning
else:
    #Для візуалізації
    import  matplotlib.pyplot as plt
    model = load_model(MODEL_PATH)
    #Перевірка роботи на 1 прикладі
    import  numpy as np
    X_test = np.load('X_test.npy')
    index = 42
    img = X_test[index]
    plt.imshow(img)
    plt.axis('off')
    #Передбачення
    pred = model.predict(img.reshape(1, 32, 32, 3))
    name = class_names[np.argmax(pred)]
    print(f"Name: {name}")


def MODEL_PATH():
    return None