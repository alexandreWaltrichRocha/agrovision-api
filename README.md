🌱 AgroVision API
Sistema de Visão Computacional para Agricultura de Precisão utilizando Inteligência Artificial.

O AgroVision combina uma CNN treinada do zero para classificação de doenças em folhas com modelos YOLO (v8, v9 e v11) para detecção de frutos, fornecendo uma API REST pronta para integração com aplicações web, mobile, drones e sistemas agrícolas.

🎥 Vídeo de Demonstração: https://drive.google.com/file/d/1lNCRtOousBXQVUfb3bdaDgWFUoFQOnnW/view?usp=sharing

📋 Trello do Projeto: https://trello.com/b/eTkGwKTI/agrovision

🚀 Destaques do Projeto
✅ CNN para classificação de doenças em folhas

✅ YOLOv8, YOLOv9 e YOLO11 para detecção de frutos

✅ API REST com FastAPI

✅ Documentação automática Swagger

✅ Testes automatizados com Pytest

✅ Versionamento Git/GitHub

✅ Ambiente de desenvolvimento GitHub Codespaces

✅ Estrutura preparada para Docker e Cloud

🌾 Problema que Resolve
A inspeção manual de lavouras é lenta, custosa e sujeita a erros humanos.

O AgroVision utiliza visão computacional para:

Identificar doenças em folhas
Detectar frutos automaticamente
Auxiliar na estimativa de produtividade
Reduzir tempo de inspeção
Apoiar a agricultura de precisão
A solução pode ser utilizada em:

Smartphones
Drones
Tratores inteligentes
Sistemas agrícolas
Plataformas web
🛠 Tecnologias Utilizadas
Python
TensorFlow / Keras
FastAPI
Uvicorn
Ultralytics YOLO
OpenCV
NumPy
Pandas
Matplotlib
Seaborn
Scikit-Learn
Pytest
Postman
GitHub
GitHub Codespaces
Google Colab (GPU T4)
📂 Estrutura do Projeto
agrovision-api/
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── datasets/
├── docs/
├── models/
├── notebooks/
├── postman/
├── reports/
├── scripts/
│
├── tests/
│   └── test_api.py
│
├── .gitignore
├── README.md
└── requirements.txt
🧠 Arquitetura da Solução
Imagem
   │
   ▼
FastAPI
   │
   ├── CNN
   │     └── Classificação de doenças
   │
   └── YOLO
         └── Detecção de frutos
📊 Datasets Utilizados
PlantVillage
20.638 imagens
15 classes
Folhas de tomate, batata e pimentão
Objetivo:

Classificação de doenças
Treinamento da CNN
Apple-and-Tomato-Detection1
1.545 imagens
Formato YOLOv8
Classes:
Tomato
Apple
Objetivo:

Treinamento da detecção de objetos
⚙️ Como Executar
Clonar Repositório
git clone <url-do-repositorio>
cd agrovision-api
Criar Ambiente Virtual
python -m venv .venv
Windows:

.venv\Scripts\activate
Linux/Mac:

source .venv/bin/activate
Instalar Dependências
pip install -r requirements.txt
Iniciar API
Porta 8000:

python -m uvicorn app.main:app --reload
Porta 8080:

python -m uvicorn app.main:app --port 8080 --reload
📖 Documentação Interativa
Após iniciar:

http://127.0.0.1:8000/docs
ou no Codespaces:

https://SEU-CODESPACE-8000.app.github.dev/docs
🔍 Endpoints
Status da API
GET /
Retorna:

{
  "cnn": true,
  "yolo_disponiveis": [
    "v8",
    "v9",
    "v11"
  ]
}
Classificação de Folhas
POST /classificar-folha
Exemplo:

curl -X POST http://127.0.0.1:8000/classificar-folha \
-F "imagem=@folha.jpg"
Resposta:

{
  "classe": "Tomato_Late_blight",
  "condicao": "doente",
  "confianca": 0.97
}
Detecção de Frutos
POST /detectar-fruto
Exemplo:

curl -X POST \
"http://127.0.0.1:8000/detectar-fruto?modelo=v11" \
-F "imagem=@pomar.jpg"
Resposta:

{
  "modelo": "v11",
  "total": 2
}
✅ Testes Automatizados
Executar:

pytest tests/ -v
Resultado atual:

3 passed
Testes implementados:

Status da API
Classificação sem imagem
Detecção sem imagem
📈 Resultados da CNN
Arquitetura:

4 blocos Conv2D + MaxPooling
Dense(256)
Dropout(0.5)
Softmax
Total aproximado:

2,3 milhões de parâmetros
Resultado:

Acurácia: 97%
Conjunto de teste:

3.109 imagens
🎯 Resultados YOLO
Treinamento:

50 épocas
Imagens 640x640
Early Stopping
Comparação dos Modelos
Modelo	Precisão	Recall	mAP50	mAP50-95
YOLOv8n	0.838	0.884	0.934	0.640
YOLOv9t	0.883	0.881	0.939	0.631
YOLO11n	0.857	0.916	0.935	0.613
📌 Principais Conclusões
YOLOv9 possui maior precisão.
YOLO11 possui maior recall.
YOLOv8 possui melhor encaixe de bounding boxes.
Não existe vencedor absoluto.
A escolha depende do cenário de uso.
⚠️ Limitações
Imagens do PlantVillage possuem ambiente controlado.
Dataset de frutos possui apenas duas classes.
Existe desbalanceamento entre doenças.
Desempenho pode variar em condições reais de campo.
🚀 Melhorias Futuras
Docker
GitHub Actions (CI/CD)
Deploy em nuvem
Aplicativo móvel
Dashboard Web
Integração com drones
Transfer Learning com EfficientNet
Fotos reais de campo
Novas classes de frutos
Autenticação JWT
👨‍💻 Autor
Alexandre Waaltrich Rocha

Projeto desenvolvido para aplicação de Inteligência Artificial no Agronegócio, utilizando Visão Computacional, Deep Learning e APIs modernas.
