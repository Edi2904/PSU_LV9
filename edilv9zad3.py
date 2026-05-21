# zadatak3.py

import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import matplotlib.pyplot as plt

model = tf.keras.models.load_model('najbolji_model.keras')

nazivi_klasa = [
    'Ograničenje brzine 20 km/h',
    'Ograničenje brzine 30 km/h',
    'Ograničenje brzine 50 km/h',
    'Ograničenje brzine 60 km/h',
    'Ograničenje brzine 70 km/h',
    'Ograničenje brzine 80 km/h',
    'Kraj ograničenja 80 km/h',
    'Ograničenje brzine 100 km/h',
    'Ograničenje brzine 120 km/h',
    'Zabrana pretjecanja',
    'Zabrana pretjecanja za teretna vozila',
    'Prednost na sljedećem raskrižju',
    'Cesta s prednošću prolaza',
    'Ustupi prednost',
    'STOP',
    'Zabrana prometa',
    'Zabrana za vozila preko 3.5 t',
    'Zabranjen ulaz',
    'Opasnost',
    'Opasan zavoj lijevo',
    'Opasan zavoj desno',
    'Dvostruki zavoj',
    'Neravna cesta',
    'Skliska cesta',
    'Suženje ceste desno',
    'Radovi na cesti',
    'Semafor',
    'Pješaci',
    'Djeca na cesti',
    'Prijelaz biciklista',
    'Poledica ili snijeg',
    'Divlje životinje',
    'Kraj svih ograničenja',
    'Obavezno skretanje desno',
    'Obavezno skretanje lijevo',
    'Samo ravno',
    'Ravno ili desno',
    'Ravno ili lijevo',
    'Držite se desno',
    'Držite se lijevo',
    'Kružni tok',
    'Kraj zabrane pretjecanja',
    'Kraj zabrane pretjecanja za teretna vozila'
]

putanja_slike = 'znakovi.jpg'

slika = load_img(putanja_slike, target_size=(48, 48))

plt.imshow(slika)
plt.title("Ulazna slika")
plt.axis('off')
plt.show()

slika_array = img_to_array(slika)
slika_array = np.expand_dims(slika_array, axis=0)

predikcija = model.predict(slika_array, verbose=0)

predvidena_klasa = np.argmax(predikcija)

sigurnost = np.max(predikcija) * 100

print("Predviđena klasa:", predvidena_klasa)
print("Naziv prometnog znaka:", nazivi_klasa[predvidena_klasa])
print("Sigurnost modela:", round(sigurnost, 2), "%")