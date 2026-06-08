import json

ruta_json = "resources/train/_annotations.coco.json"
with open(ruta_json, "r") as f:
    data = json.load(f)
    print("Las clases reales de tu dataset son:")
    for cat in data['categories']:
        print(f"ID: {cat['id']} -> Nombre: {cat['name']}")