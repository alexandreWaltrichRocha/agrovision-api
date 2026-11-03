# 🌱 AgroVision API

API de visão computacional para agricultura de precisão: **classifica a saúde de folhas** com uma CNN treinada do zero e **detecta frutos** (maçã e tomate) com YOLOv8, YOLOv9 ou YOLO11, à escolha do usuário.

> 🎥 **Vídeo:** _(cole o link do Google Drive)_
> 📋 **Trello:** _(cole o link do quadro público)_

## Problema que resolve
Inspecionar lavouras manualmente é lento, caro e sujeito a erro humano. Com câmeras em drones ou tratores e visão computacional, é possível identificar doenças nas folhas cedo e contar os frutos prontos para a colheita, estimando a produtividade.

## Tecnologias
Python · TensorFlow/Keras (CNN) · Ultralytics (YOLOv8, YOLOv9, YOLO11) · FastAPI + Uvicorn · OpenCV · Pandas · Matplotlib · scikit-learn · Google Colab (GPU T4) · Git/GitHub · Trello · Postman

## Estrutura do projeto
```
app/main.py            API FastAPI (2 endpoints)
scripts/00_preparar_dataset.py   divide treino/validação/teste (70/15/15)
scripts/01_eda.py                análise exploratória
scripts/02_treinar_cnn.py        treino e avaliação da CNN
scripts/03_treinar_yolo.py       fine-tuning e comparação dos YOLO
notebooks/treino_colab.ipynb     notebook usado nos treinos
models/                          cnn_folhas.keras, class_names.json, yolo_v8/v9/v11.pt
reports/                         gráficos e métricas
postman/                         coleção de testes
```

## Datasets
- **PlantVillage** (Kaggle, `emmarex/plantdisease`): 20.638 imagens de folhas, 15 classes (pimentão, batata e tomate). https://www.kaggle.com/datasets/emmarex/plantdisease
- **Apple-and-Tomato-Detection1 v1** (Roboflow, CC BY 4.0): 1.545 imagens 640×640, formato YOLOv8, classes `Tomato` e `apple`. https://universe.roboflow.com/workshop-qdwaw/apple-and-tomato-detection1/dataset/1

## Como executar
Requer Python 3.10 ou superior.
```bash
git clone <url-do-repositorio>
cd agro-vision
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Abra http://127.0.0.1:8000/docs (Swagger). Os pesos já estão em `models/`.

Para refazer os treinos: use `notebooks/treino_colab.ipynb` no Google Colab com GPU T4.

## Endpoints
**POST `/classificar-folha`** (multipart, campo `imagem`)
```bash
curl -X POST http://127.0.0.1:8000/classificar-folha -F "imagem=@folha.jpg"
```
```json
{"classe":"Tomato_Late_blight","condicao":"doente","confianca":0.97,"top3":[...]}
```
**POST `/detectar-fruto?modelo=v8|v9|v11`** (multipart, campo `imagem`; opcional `confianca`)
```bash
curl -X POST "http://127.0.0.1:8000/detectar-fruto?modelo=v11" -F "imagem=@pomar.jpg"
```
```json
{"modelo":"v11","total":2,"deteccoes":[{"classe":"apple","confianca":0.91,"bbox":{"x1":10.0,"y1":20.0,"x2":80.0,"y2":95.0}}]}
```
Erros tratados: 415 (arquivo que não é imagem), 400 (imagem corrompida), 422 (modelo inválido) e 503 (pesos ausentes).

## Análise exploratória (EDA)
- 14.440 imagens de treino, 3.089 de validação e 3.109 de teste (divisão 70/15/15, semente 42).
- **Desbalanceamento forte:** 12.187 imagens de folhas doentes contra 2.253 saudáveis no treino. A maior classe (`Tomato__Tomato_YellowLeaf__Curl_Virus`, 3.208) tem cerca de 21× mais imagens que a menor (`Potato___healthy`, 152).
- Imagens originais de 256×256, redimensionadas para 128×128.

## CNN (classificação de folhas)
Arquitetura: 4 blocos Conv2D + MaxPooling2D (32, 64, 128 e 128 filtros), Flatten, Dense(256), Dropout(0,5) e Dense softmax. Data augmentation: flip, rotação, zoom, contraste e brilho. Treino com EarlyStopping e redução de learning rate. Modelo com cerca de 2,3 milhões de parâmetros.

**Resultado no conjunto de teste (3.109 imagens): acurácia de 97%** (precisão e recall médios de 0,97).

- As curvas de treino e validação ficam próximas (`reports/cnn_curvas.png`): sem sobreajuste grave.
- **Classes mais difíceis:** `Tomato_Early_blight` (recall 0,91), `Potato___healthy` (0,92, a menor classe), `Tomato_Late_blight` (0,93).
- **Principais confusões:** Late blight → Early blight (6), Target Spot → Spider mites (5), Target Spot → Tomato healthy (5), Late blight → Bacterial spot (5). São doenças com manchas visualmente parecidas.

## YOLO (detecção de frutos)
Fine-tuning de pesos pré-treinados (50 épocas, imagens 640×640, `patience=15`). Métricas no **conjunto de teste** (127 imagens):

| Modelo | Precisão | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8n | 0,838 | 0,884 | 0,934 | **0,640** |
| YOLOv9t | **0,883** | 0,881 | **0,939** | 0,631 |
| YOLO11n | 0,857 | **0,916** | 0,935 | 0,613 |

Por classe (teste):

| Modelo | Tomato (P / R) | apple (P / R) |
|---|---|---|
| YOLOv8n | 0,911 / 0,808 | 0,765 / 0,960 |
| YOLOv9t | 0,969 / 0,830 | 0,798 / 0,931 |
| YOLO11n | 0,917 / 0,895 | 0,797 / 0,938 |

**Análise:**
- As três versões são muito próximas (menos de 1 ponto de diferença no mAP50), com uma só rodada de treino, então não há vencedor claro.
- O **YOLOv9t** gera menos falsos positivos (maior precisão). O **YOLO11n** deixa passar menos frutos (maior recall, menos falsos negativos). O **YOLOv8n** tem as caixas mais bem encaixadas (maior mAP50-95).
- **Maçãs** têm recall alto e precisão menor: o modelo detecta quase todas, mas gera alguns falsos positivos. **Tomates** têm precisão alta e recall menor: quando detecta acerta, mas perde alguns.
- Para estimar colheita, o recall do YOLO11 é vantajoso. Para evitar contagem falsa, a precisão do YOLOv9.
- Boas práticas aplicadas: pesos pré-treinados, validação a cada época, parada antecipada e avaliação final em dados de teste nunca vistos no treino.

## Limitações
- O PlantVillage tem folhas fotografadas com fundo uniforme e luz controlada. Em campo (sol forte, sombra, folhas sobrepostas, fundo complexo) a acurácia tende a cair. O augmentation de brilho e contraste ameniza, mas não resolve.
- Dataset de frutos pequeno (1.545 imagens) e com apenas duas classes.
- Desbalanceamento entre as classes de folhas.

## Melhorias futuras
- Transfer learning (MobileNet, EfficientNet) e class weights para as classes pequenas.
- Fotos reais de campo para treino e teste.
- Modelos YOLO maiores (s ou m) e mais de uma rodada de treino por versão.
- Docker, testes automatizados, autenticação e deploy em nuvem.
