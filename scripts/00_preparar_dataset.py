"""Divide o PlantVillage em treino/validação/teste (70/15/15).
Uso: python scripts/00_preparar_dataset.py <pasta_origem_com_subpastas_por_classe>
Ex.: python scripts/00_preparar_dataset.py datasets/raw/plantvillage/color
"""
import random
import shutil
import sys
from pathlib import Path

SEED = 42
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
EXT = {".jpg", ".jpeg", ".png"}

origem = Path(sys.argv[1])
destino = Path("datasets/plantvillage")
random.seed(SEED)

for classe in sorted(p for p in origem.iterdir() if p.is_dir()):
    imgs = sorted(f for f in classe.iterdir() if f.suffix.lower() in EXT)
    random.shuffle(imgs)
    n = len(imgs)
    n_train, n_val = int(n * SPLITS["train"]), int(n * SPLITS["val"])
    partes = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:],
    }
    for split, arquivos in partes.items():
        pasta = destino / split / classe.name
        pasta.mkdir(parents=True, exist_ok=True)
        for f in arquivos:
            shutil.copy2(f, pasta / f.name)
    print(f"{classe.name}: {n} imagens -> " + ", ".join(f"{k}={len(v)}" for k, v in partes.items()))
print("Dataset organizado em", destino)
