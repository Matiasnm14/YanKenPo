import torch
import torch.nn as nn
import onnx # Ahora sí lo detectará

class ClasificadorGestos(nn.Module):
    def __init__(self, num_classes=3):
        super(ClasificadorGestos, self).__init__()
        self.red = nn.Sequential(
            nn.Linear(63, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )
    def forward(self, x): return self.red(x)

model = ClasificadorGestos(num_classes=3)
# Añadimos weights_only=True para quitar el warning
model.load_state_dict(torch.load("modelo_yankenpo_final.pth", map_location='cpu', weights_only=True))
model.eval()

dummy_input = torch.randn(1, 63)
torch.onnx.export(model, dummy_input, "yankenpo-web/public/modelo_gestos.onnx", input_names=['input'], output_names=['output'])
print("¡Archivo modelo_gestos.onnx generado con éxito!")