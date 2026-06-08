import os
import torch
import torch.utils.data
from PIL import Image
from pycocotools.coco import COCO
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torch.cuda.amp import GradScaler, autocast


# --- FUNCIÓN COLLATE (Reemplaza al utils.collate_fn que te faltaba) ---
def collate_fn(batch):
    return tuple(zip(*batch))


# 1. Clase del Dataset
class RockPaperScissorsDataset(torch.utils.data.Dataset):
    def __init__(self, root, annotation, transforms=None):
        self.root = root
        self.coco = COCO(annotation)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.transforms = transforms

    def __getitem__(self, index):
        coco = self.coco
        img_id = self.ids[index]
        path = coco.loadImgs(img_id)[0]['file_name']
        img = Image.open(os.path.join(self.root, path)).convert("RGB")

        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann['bbox']
            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'] + 1)  # Solución ID 0

        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([img_id])
        target["area"] = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.tensor(
            [0.0])
        target["iscrowd"] = torch.zeros((len(anns),), dtype=torch.int64)

        if self.transforms is not None:
            img = self.transforms(img)

        return img, target

    def __len__(self):
        return len(self.ids)


# 2. Configuración del Modelo
def get_model(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

    # --- OPTIMIZACIÓN: CONGELAR CAPAS AQUÍ (Antes de entrenar) ---
    for param in model.parameters():
        param.requires_grad = False

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Solo entrenamos la "cabeza" del modelo
    for param in model.roi_heads.box_predictor.parameters():
        param.requires_grad = True

    return model


# 3. Preparación
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
train_path = "DataSets/Dataset1/train"
train_ann = os.path.join(train_path, "_annotations.coco.json")

dataset = RockPaperScissorsDataset(train_path, train_ann, transforms=torchvision.transforms.ToTensor())
data_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=16,  # Sacándole provecho a la 3070 Ti
    shuffle=True,
    num_workers=0,
    pin_memory=True,
    collate_fn=collate_fn  # Usamos nuestra función local
)

model = get_model(num_classes=5)
model.to(device)

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

# --- EL SCALER SE DEFINE UNA SOLA VEZ FUERA DEL BUCLE ---
scaler = GradScaler()

# 4. Bucle de Entrenamiento
num_epochs = 10
print(f"Entrenando en: {device} con Batch Size 16...")

model.train()
for epoch in range(num_epochs):
    for i, (images, targets) in enumerate(data_loader):
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        # Mixed Precision (AMP)
        with autocast():
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        # Escalar la pérdida y hacer el paso del optimizador
        scaler.scale(losses).backward()
        scaler.step(optimizer)
        scaler.update()

        if i % 10 == 0:
            print(f"Época [{epoch}] Iteración [{i}] - Pérdida: {losses.item():.4f}")

# Guardar el modelo final
torch.save(model.state_dict(), "modelo_piedra_papel_tijera.pth")
print("¡Entrenamiento completado en tiempo récord!")