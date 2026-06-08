import os
import cv2
import mediapipe as mp
import csv
import numpy as np

# 1. Configuración de MediaPipe
mp_hands = mp.solutions.hands
# Bajamos la confianza mínima para que detecte más manos
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.1, # Antes estaba en 0.5
    model_complexity=1 # Usa un modelo más preciso
)

def normalizar_landmarks(hand_landmarks):
    puntos = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    base = puntos[0]
    puntos_centrados = puntos - base
    valor_maximo = np.max(np.abs(puntos_centrados))
    if valor_maximo > 0:
        puntos_normalizados = puntos_centrados / valor_maximo
    else:
        puntos_normalizados = puntos_centrados
    return puntos_normalizados.flatten().tolist()


# 2. Configuración de Rutas y Mapeo
# El orden aquí definirá tu label_id en el entrenamiento
dataset_path = "resources/train"  # La carpeta que contiene papel, piedra, tijera
clases = {'papel': 0, 'piedra': 1, 'tijera': 2}
csv_path = "dataset_manos.csv"

# 3. Procesamiento
with open(csv_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    header = ['label'] + [f'{c}{i}' for i in range(21) for c in ['x', 'y', 'z']]
    writer.writerow(header)

    for nombre_carpeta, label_id in clases.items():
        ruta_carpeta = os.path.join(dataset_path, nombre_carpeta)
        if not os.path.isdir(ruta_carpeta): continue

        print(f"Procesando clase: {nombre_carpeta} (ID: {label_id})...")
        archivos = os.listdir(ruta_carpeta)

        exitos_carpeta = 0
        for nombre_archivo in archivos:
            ruta_imagen = os.path.join(ruta_carpeta, nombre_archivo)
            img = cv2.imread(ruta_imagen)
            if img is None: continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks_list = normalizar_landmarks(hand_landmarks)
                    writer.writerow([label_id] + landmarks_list)
                    exitos_carpeta += 1

        print(f"-> Guardados {exitos_carpeta} ejemplos de {nombre_carpeta}.")

print(f"\n¡Extracción completa! Archivo generado: {csv_path}")