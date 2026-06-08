// ==========================================
// 1. CONFIGURACIÓN DE ELEMENTOS DEL DOM
// ==========================================
const videoElement = document.getElementById('webcam');
const canvasElement = document.getElementById('output_canvas');
const canvasCtx = canvasElement.getContext('2d');

const cpuImg = document.getElementById('cpu-image');
const cpuPlaceholder = document.getElementById('cpu-placeholder');
const gameStatus = document.getElementById('game-status');
const playerGestureTxt = document.getElementById('player-gesture');
const scoreCPUEl = document.getElementById('score-cpu');
// El score del jugador siempre será 0 (¡porque la máquina no pierde!),
// pero puedes referenciarlo si quieres modificarlo después:
// const scorePlayerEl = document.getElementById('score-player');

// ==========================================
// 2. VARIABLES Y MAPEOS DEL JUEGO
// ==========================================
const classMap = { 0: 'papel', 1: 'piedra', 2: 'tijera' };

// Qué imagen mostrar para ganar
const responseImages = {
    'piedra': 'papel_cpu.png',
    'papel': 'tijera_cpu.png',
    'tijera': 'piedra_cpu.png'
};

let ortSession;
let scoreCPU = 1000;
let rondaActiva = false; // Controla que solo sume 1 punto por cada vez que muestras la mano

// ==========================================
// 3. CARGA DEL MODELO ONNX
// ==========================================
async function loadModel() {
    try {
        ortSession = await ort.InferenceSession.create('./modelo_gestos.onnx');
        console.log("✅ Modelo ONNX cargado correctamente");
    } catch (e) {
        console.error("❌ Error al cargar el modelo:", e);
    }
}

// ==========================================
// 4. NORMALIZACIÓN DE LANDMARKS
// ==========================================
function normalizeLandmarks(landmarks) {
    const base = landmarks[0];
    // Centrar
    let centered = landmarks.map(lm => [lm.x - base.x, lm.y - base.y, lm.z - base.z]);

    // Escalar al valor máximo absoluto
    let maxVal = 0;
    centered.flat().forEach(v => { if (Math.abs(v) > maxVal) maxVal = Math.abs(v); });

    if (maxVal > 0) {
        centered = centered.map(pt => pt.map(v => v / maxVal));
    }
    return new Float32Array(centered.flat());
}

// ==========================================
// 5. LÓGICA PRINCIPAL POR CADA FRAME
// ==========================================
async function onResults(results) {
    canvasCtx.save();
    canvasCtx.clearRect(0, 0, canvasElement.width, canvasElement.height);

    // Si hay una mano en pantalla...
    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        const landmarks = results.multiHandLandmarks[0];

        // Dibujar los puntos finos y pequeños para no estorbar la visión
        drawConnectors(canvasCtx, landmarks, HAND_CONNECTIONS, {color: '#00FF00', lineWidth: 1});
        drawLandmarks(canvasCtx, landmarks, {
            color: '#FF0000',
            lineWidth: 1,
            radius: 1  // <--- Puntos casi invisibles y estéticos
        });

        // Hacer la predicción con el modelo
        const inputData = normalizeLandmarks(landmarks);
        const inputTensor = new ort.Tensor('float32', inputData, [1, 63]);
        const outputMap = await ortSession.run({ input: inputTensor });
        const output = outputMap.output.data;
        const gesture = classMap[output.indexOf(Math.max(...output))];

        // --- LÓGICA DE MARCADOR ---
        // Si no estábamos en una ronda activa, significa que acabas de meter la mano
        if (!rondaActiva) {
            scoreCPU++;
            scoreCPUEl.innerText = scoreCPU;

            // Efecto visual rápido al número para que se note que sumó
            scoreCPUEl.classList.add('scale-150', 'text-red-500');
            setTimeout(() => {
                scoreCPUEl.classList.remove('scale-150', 'text-red-500');
            }, 200);

            rondaActiva = true; // Bloquea hasta que saques la mano
        }

        // --- ACTUALIZAR LA INTERFAZ CON LA TRAMPA ---
        playerGestureTxt.innerText = `Detectado: ${gesture.toUpperCase()}`;

        cpuImg.src = `./${responseImages[gesture]}`;
        cpuImg.classList.remove('hidden');
        cpuPlaceholder.classList.add('hidden');

        gameStatus.innerText = "¡PUNTO PARA CPU!";
        gameStatus.style.color = "#ef4444"; // Rojo texto

    } else {
        // --- SI NO HAY MANO: RESETEAR PARA LA SIGUIENTE RONDA ---
        rondaActiva = false; // Permite que se vuelva a sumar cuando metas la mano

        playerGestureTxt.innerText = "Buscando mano...";

        cpuImg.classList.add('hidden');
        cpuPlaceholder.classList.remove('hidden');

        gameStatus.innerText = "¡A JUGAR!";
        gameStatus.style.color = "white";
    }

    canvasCtx.restore();
}

// ==========================================
// 6. CONFIGURACIÓN DE MEDIAPIPE Y CÁMARA
// ==========================================
const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
});

hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 1, // Mejor precisión (importante para detectar puños al entrar a cámara)
    minDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5
});

hands.onResults(onResults);

const camera = new Camera(videoElement, {
    onFrame: async () => {
        await hands.send({image: videoElement});
    },
    width: 640,
    height: 480
});

// Arrancar el juego
loadModel().then(() => {
    camera.start();
    console.log("📷 Cámara y modelo iniciados con éxito");
});