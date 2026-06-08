import cv2
import torch
import torch.nn as nn
import mediapipe as mp
import numpy as np
import time


# --- 1. Modelo y Funciones Base ---
class ClasificadorGestos(nn.Module):
    def __init__(self, num_classes):
        super(ClasificadorGestos, self).__init__()
        self.red = nn.Sequential(
            nn.Linear(63, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )

    def forward(self, x): return self.red(x)


def normalizar_landmarks(hand_landmarks):
    puntos = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    puntos_centrados = puntos - puntos[0]
    max_val = np.max(np.abs(puntos_centrados))
    return (puntos_centrados / max_val if max_val > 0 else puntos_centrados).flatten().tolist()


# --- 2. Configuración ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_classes = 3
modelo = ClasificadorGestos(num_classes).to(device)
modelo.load_state_dict(torch.load("modelo_yankenpo_final.pth", map_location=device, weights_only=True))
modelo.eval()

class_map = {0: 'papel', 1: 'piedra', 2: 'tijera'}
winning_rules = {'piedra': 'papel', 'papel': 'tijera', 'tijera': 'piedra'}

# --- 3. Variables de Control del Juego ---
# Estados: 'ESPERANDO', 'CONTANDO', 'RESULTADO'
estado = 'ESPERANDO'
inicio_contador = 0
duracion_ronda = 5  # Segundos
gesto_detectado_jugador = "???"
eleccion_final_cpu = "???"
mensaje_resultado = ""

# MediaPipe
mp_hands = mp.solutions.hands
# --- Configuración de MediaPipe Mejorada ---
hands = mp_hands.Hands(
    static_image_mode=False,     # Sigue en modo video
    max_num_hands=1,             # Solo una mano
    model_complexity=1,          # 0 es ligero, 1 es completo (mejor para gestos difíciles)
    min_detection_confidence=0.5, # Bajamos de 0.8 a 0.5 para que detecte el puño al entrar
    min_tracking_confidence=0.5  # Mantiene el rastreo una vez detectado
)
cap = cv2.VideoCapture(0)

print("Controles: 's' para iniciar duelo, 'q' para salir.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    tiempo_actual = time.time()

    # --- LÓGICA DE ESTADOS ---

    if estado == 'ESPERANDO':
        cv2.putText(frame, "Presiona 'S' para jugar", (w // 2 - 150, h // 2),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 2)
        if cv2.waitKey(1) & 0xFF == ord('s'):
            estado = 'CONTANDO'
            inicio_contador = tiempo_actual
            gesto_detectado_jugador = "???"

    elif estado == 'CONTANDO':
        transcurrido = tiempo_actual - inicio_contador
        restante = int(duracion_ronda - transcurrido)

        # Dibujar contador gigante
        color_timer = (0, 255, 255) if restante > 1 else (0, 0, 255)
        cv2.putText(frame, str(restante), (w // 2 - 40, h // 2 + 50),
                    cv2.FONT_HERSHEY_TRIPLEX, 4, color_timer, 10)
        cv2.putText(frame, "MUESTRA TU MANO...", (w // 2 - 120, h // 2 + 120),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        # Durante el conteo, detectamos silenciosamente
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            # Solo actualizamos el gesto del jugador si la confianza es alta
            coords = normalizar_landmarks(hand_landmarks)
            tensor = torch.tensor([coords], dtype=torch.float32).to(device)
            with torch.no_grad():
                pred = modelo(tensor)
                prob, clase = torch.max(torch.softmax(pred, dim=1), dim=1)
                if prob.item() > 0.8:
                    gesto_detectado_jugador = class_map[clase.item()]

        if transcurrido >= duracion_ronda:
            # LLEGÓ EL MOMENTO DE LA TRAMPA
            if gesto_detectado_jugador in winning_rules:
                eleccion_final_cpu = winning_rules[gesto_detectado_jugador]
                mensaje_resultado = "¡CPU GANA!"
            else:
                eleccion_final_cpu = "PIEDRA"  # Default si no vio nada
                mensaje_resultado = "NO TE VI BIEN... IGUAL GANO."

            estado = 'RESULTADO'
            inicio_contador = tiempo_actual  # Reusar para mostrar el resultado unos segundos

    elif estado == 'RESULTADO':
        # Simular un pequeñísimo delay visual para la CPU (0.3s) antes de mostrar su mano
        # para que parezca que "reaccionó" a lo que vio al final.
        cv2.rectangle(frame, (w // 2 - 200, h // 2 - 100), (w // 2 + 200, h // 2 + 100), (0, 0, 0), -1)

        cv2.putText(frame, f"TU: {gesto_detectado_jugador.upper()}", (w // 2 - 180, h // 2 - 30),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"CPU: {eleccion_final_cpu.upper()}", (w // 2 - 180, h // 2 + 20),
                    cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, mensaje_resultado, (w // 2 - 130, h // 2 + 70),
                    cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 255, 255), 2)

        if tiempo_actual - inicio_contador > 3:  # Mostrar resultado por 3 segundos
            estado = 'ESPERANDO'

    # Dibujar landmarks siempre para feedback visual
    if results.multi_hand_landmarks:
        for hl in results.multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(frame, hl, mp.solutions.hands.HAND_CONNECTIONS)

    cv2.imshow("Yankenpo - El Invencible", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()