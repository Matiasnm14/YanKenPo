# YanKenPo invencible

Juego de piedra, papel o tijera con reconocimiento de gestos por cámara. MediaPipe detecta los 21 puntos de la mano y un modelo ONNX clasifica el gesto. La CPU elige siempre la jugada que gana. Para iniciar otra ronda, retira la mano de la cámara y vuelve a mostrarla.

## Requisitos

- Node.js 22.12 o posterior. Vite también admite Node.js 20 desde la versión 20.19.
- npm, incluido con Node.js.
- Un navegador actualizado y una cámara web.
- Conexión a Internet: la página descarga Tailwind CSS, MediaPipe y ONNX Runtime desde sus CDN.

Para jugar no necesitas Python, GPU, entrenar el modelo ni iniciar un servidor de Python. El modelo ya está en `yankenpo-web/public/modelo_gestos.onnx` y se ejecuta en el navegador.

## Ejecutar la web

Desde la carpeta raíz de este repositorio:

```bash
cd yankenpo-web
npm ci
npm run dev cera
```

Abre **http://localhost:5173/** y permite el acceso a la cámara. Mantén la terminal abierta mientras juegas; detén el servidor con `Ctrl+C`. Si el puerto está ocupado, Vite muestra en la terminal la dirección alternativa.

Muestra una mano haciendo piedra, papel o tijera. La web indica el gesto detectado, muestra la respuesta ganadora de la CPU y suma un punto por cada vez que introduces la mano. La CPU tiene una ventaja inicial de 1000 puntos en el código del juego.

## Compilar y comprobar la versión de producción

Desde `yankenpo-web`:

```bash
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

Abre **http://localhost:4173/**. La compilación se genera en `yankenpo-web/dist/`. Para publicarla, sirve esa carpeta mediante HTTPS; los recursos externos siguen necesitando Internet.

## Problemas frecuentes

- **Falta una dependencia nativa de Rolldown o Lightning CSS, o aparece `Permission denied` al ejecutar Vite:** ejecuta `npm ci` en `yankenpo-web`. El repositorio contiene dependencias instaladas en Windows; `npm ci` reemplaza `node_modules` con una instalación para tu sistema, conservando `package-lock.json`.
- **`npm run dev` no existe:** comprueba que estás dentro de `yankenpo-web` y tienes la versión actual del proyecto.
- **No aparece la cámara:** revisa el permiso del navegador, cierra otras aplicaciones que usen la cámara y comprueba que el equipo tenga una disponible. Usa `localhost` o HTTPS: una dirección HTTP de la red local puede bloquear el acceso a la cámara.
- **No carga el modelo o las librerías:** revisa la conexión a Internet, los bloqueadores y la consola del navegador (`F12`). Comprueba que `http://localhost:5173/modelo_gestos.onnx` se descargue correctamente. Los archivos de `public/` se sirven desde la raíz de la web.
- **No se ven las imágenes de la CPU:** verifica que `papel_cpu.png`, `piedra_cpu.png` y `tijera_cpu.png` estén en `yankenpo-web/public/`.
- **La mano no se reconoce:** mejora la iluminación y muestra la mano completa frente a la cámara.

No abras `index.html` haciendo doble clic: ejecuta el servidor de Vite.

## Archivos principales

| Archivo | Función |
| --- | --- |
| `yankenpo-web/index.html` | Interfaz y carga de librerías externas. |
| `yankenpo-web/main.js` | Cámara, normalización de puntos, predicción y marcador. |
| `yankenpo-web/public/` | Modelo ONNX e imágenes de las jugadas. |
| `extraer_datos.py` | Extrae puntos de manos desde imágenes en `resources/train/` y genera `dataset_manos.csv`. |
| `train2.py` | Entrena el clasificador de gestos y guarda `modelo_yankenpo_final.pth`. |
| `generador_onnx.py` | Exporta esos pesos al modelo ONNX usado por la web. |
| `probar_modelo.py` | Prueba el clasificador desde Python usando la cámara. |

Los scripts de entrenamiento son opcionales y necesitan sus propias dependencias de Python y datos. `resources/`, `DataSets/`, los archivos `.pth` y `dataset_manos.csv` están excluidos del repositorio. `train.py` corresponde a otro entrenamiento de detección de objetos; no es necesario para ejecutar la web ni para exportar el clasificador de `train2.py`.
