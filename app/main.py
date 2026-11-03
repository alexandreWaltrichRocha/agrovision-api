"""API de monitoramento agrícola: classificação de folhas (CNN) e detecção de frutos (YOLO)."""
import json
from contextlib import asynccontextmanager
from enum import Enum
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
IMG_SIZE = (128, 128)
TIPOS_OK = {"image/jpeg", "image/png", "image/jpg"}
estado: dict = {"cnn": None, "classes": [], "yolo": {}}


class VersaoYolo(str, Enum):
    v8 = "v8"
    v9 = "v9"
    v11 = "v11"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Carrega os pesos UMA vez na inicialização (não a cada requisição)
    cnn_path = MODELS_DIR / "cnn_folhas.keras"
    if cnn_path.exists():
        from tensorflow import keras
        estado["cnn"] = keras.models.load_model(cnn_path, compile=False)
        estado["classes"] = json.load(open(MODELS_DIR / "class_names.json", encoding="utf-8"))
    from ultralytics import YOLO
    for v in VersaoYolo:
        p = MODELS_DIR / f"yolo_{v.value}.pt"
        if p.exists():
            estado["yolo"][v.value] = YOLO(str(p))
    print("Modelos carregados -> CNN:", estado["cnn"] is not None, "| YOLO:", list(estado["yolo"]))
    yield
    estado["yolo"].clear()


app = FastAPI(title="AgroVision API", version="1.0.0", lifespan=lifespan,
              description="Classificação de folhas e detecção de frutos.")


async def ler_imagem(arquivo: UploadFile) -> Image.Image:
    if arquivo.content_type not in TIPOS_OK:
        raise HTTPException(415, "Envie uma imagem JPEG ou PNG.")
    try:
        return Image.open(BytesIO(await arquivo.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Arquivo de imagem inválido ou corrompido.")


@app.get("/", tags=["status"])
def status():
    return {"cnn": estado["cnn"] is not None, "yolo_disponiveis": list(estado["yolo"])}


@app.post("/classificar-folha", tags=["classificação"])
async def classificar_folha(imagem: UploadFile = File(...)):
    if estado["cnn"] is None:
        raise HTTPException(503, "Modelo CNN não carregado (models/cnn_folhas.keras).")
    img = (await ler_imagem(imagem)).resize(IMG_SIZE)
    x = np.expand_dims(np.asarray(img, dtype="float32"), 0)  # Rescaling está dentro do modelo
    probs = estado["cnn"].predict(x, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    classe = estado["classes"][int(top[0])]
    return {
        "classe": classe,
        "condicao": "saudável" if "healthy" in classe.lower() else "doente",
        "confianca": round(float(probs[top[0]]), 4),
        "top3": [{"classe": estado["classes"][int(i)], "confianca": round(float(probs[i]), 4)} for i in top],
    }


@app.post("/detectar-fruto", tags=["detecção"])
async def detectar_fruto(
    imagem: UploadFile = File(...),
    modelo: VersaoYolo = Query(VersaoYolo.v8, description="Versão do YOLO: v8, v9 ou v11"),
    confianca: float = Query(0.25, ge=0.0, le=1.0),
):
    yolo = estado["yolo"].get(modelo.value)
    if yolo is None:
        raise HTTPException(503, f"Pesos do YOLO {modelo.value} não encontrados em models/.")
    img = await ler_imagem(imagem)
    res = yolo.predict(img, conf=confianca, verbose=False)[0]
    deteccoes = []
    for box in res.boxes:
        x1, y1, x2, y2 = (round(v, 1) for v in box.xyxy[0].tolist())
        deteccoes.append({
            "classe": res.names[int(box.cls[0])],
            "confianca": round(float(box.conf[0]), 4),
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        })
    return {"modelo": modelo.value, "largura": img.width, "altura": img.height,
            "total": len(deteccoes), "deteccoes": deteccoes}
