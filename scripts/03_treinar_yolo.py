"""Fine-tuning de YOLOv8, YOLOv9 e YOLO11 no dataset de frutos e comparação de mAP.
Antes: baixe o dataset do Roboflow em formato 'YOLOv8' para datasets/frutos/
(deve conter data.yaml, train/, valid/ e test/). Classes: Tomato e apple.
"""
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

# O data.yaml do Roboflow usa "../train/images", que quebra fora do Roboflow.
# Geramos uma cópia com caminhos absolutos corretos.
RAIZ = Path("datasets/frutos").resolve()
cfg = yaml.safe_load(open(RAIZ / "data.yaml", encoding="utf-8"))
cfg["path"] = str(RAIZ)
cfg["train"] = "train/images"
cfg["val"] = "valid/images" if (RAIZ / "valid").exists() else "val/images"
cfg["test"] = "test/images"
DATA = str(RAIZ / "data_corrigido.yaml")
yaml.safe_dump(cfg, open(DATA, "w", encoding="utf-8"))
print("Classes:", cfg["names"])
EPOCHS, IMGSZ, BATCH = 50, 640, 16
MODELOS = {            # chave da API -> pesos pré-treinados
    "v8": "yolov8n.pt",
    "v9": "yolov9t.pt",
    "v11": "yolo11n.pt",   # atenção: o nome oficial é yolo11n.pt
}
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
resumo = {}

for chave, pesos in MODELOS.items():
    print(f"\n===== Treinando {chave} ({pesos}) =====")
    yolo = YOLO(pesos)
    yolo.train(data=DATA, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=15,
               seed=42, name=f"frutos_{chave}", exist_ok=True)
    best = Path(yolo.trainer.save_dir) / "weights" / "best.pt"
    destino = Path("models") / f"yolo_{chave}.pt"
    shutil.copy2(best, destino)

    m = YOLO(destino).val(data=DATA, split="test")  # métricas no conjunto de TESTE
    resumo[chave] = {
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
    }
    print(resumo[chave])

json.dump(resumo, open("reports/yolo_metricas.json", "w"), indent=2)
print("\nComparação final:")
for k, v in resumo.items():
    print(k, v)
