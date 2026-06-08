import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np


# 1. Clase Dataset
class DatasetManos(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)
        self.x = self.data.iloc[:, 1:].values.astype(np.float32)
        self.y = self.data.iloc[:, 0].values.astype(np.int64)

    def __len__(self): return len(self.data)

    def __getitem__(self, idx): return self.x[idx], self.y[idx]


# 2. Modelo (Ajustado a 3 clases)
class ClasificadorGestos(nn.Module):
    def __init__(self, num_classes):
        super(ClasificadorGestos, self).__init__()
        self.red = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.Dropout(0.2),  # Ayuda a que no memorice y aprenda de verdad
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x): return self.red(x)


# 3. Entrenamiento
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = DatasetManos('dataset_manos.csv')

# Validación de seguridad
if len(dataset) == 0:
    print("¡ERROR CRÍTICO! El dataset tiene 0 imágenes.")
    print("Revisa que el script de extracción haya detectado manos correctamente.")
    exit() # Detiene el programa antes del error del DataLoader


dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# num_classes = 3 (Papel, Piedra, Tijera)
modelo = ClasificadorGestos(num_classes=3).to(device)
criterio = nn.CrossEntropyLoss()
optimizador = optim.Adam(modelo.parameters(), lr=0.001)

print(f"Iniciando entrenamiento para 3 clases en {device}...")
for epoca in range(50):  # Más épocas porque es un dataset nuevo y limpio
    perdida_total = 0.0
    for batch_x, batch_y in dataloader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizador.zero_grad()
        predicciones = modelo(batch_x)
        perdida = criterio(predicciones, batch_y)
        perdida.backward()
        optimizador.step()
        perdida_total += perdida.item()

    if (epoca + 1) % 10 == 0:
        print(f"Época [{epoca + 1}/50], Perdida: {perdida_total / len(dataloader):.4f}")

torch.save(modelo.state_dict(), "modelo_yankenpo_final.pth")
print("¡Modelo guardado con éxito!")