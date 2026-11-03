"""Análise exploratória do PlantVillage: balanceamento, dimensões e amostras."""
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path("datasets/plantvillage")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

linhas = []
for split in ("train", "val", "test"):
    for classe in sorted((BASE / split).iterdir()):
        linhas.append({"split": split, "classe": classe.name, "n": len(list(classe.glob("*.*")))})
df = pd.DataFrame(linhas)
df["condicao"] = df["classe"].apply(lambda c: "saudável" if "healthy" in c.lower() else "doente")

# 1) Distribuição por classe (treino)
treino = df[df.split == "train"].sort_values("n")
plt.figure(figsize=(10, 10))
plt.barh(treino["classe"], treino["n"])
plt.title("Imagens por classe (treino)")
plt.tight_layout()
plt.savefig(OUT / "eda_classes.png", dpi=120)
plt.close()

# 2) Saudáveis x doentes
bal = df[df.split == "train"].groupby("condicao")["n"].sum()
print("Saudáveis x doentes (treino):\n", bal)
print(f"Razão maior/menor classe: {treino.n.max() / treino.n.min():.1f}x")
bal.plot(kind="bar", title="Saudáveis x doentes (treino)")
plt.tight_layout()
plt.savefig(OUT / "eda_saudavel_doente.png", dpi=120)
plt.close()

# 3) Dimensões + amostras aleatórias (OpenCV)
arquivos = list((BASE / "train").rglob("*.jpg"))
random.seed(0)
amostra = random.sample(arquivos, 12)
fig, axs = plt.subplots(3, 4, figsize=(12, 9))
dims = set()
for ax, f in zip(axs.ravel(), amostra):
    img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
    dims.add(img.shape)
    ax.imshow(img)
    ax.set_title(f.parent.name[:25], fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT / "eda_amostras.png", dpi=120)
print("Dimensões nas amostras:", dims)
df.to_csv(OUT / "eda_contagem.csv", index=False)
