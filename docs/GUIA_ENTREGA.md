# Guia de entrega (o que VOCÊ precisa fazer)

## Prazo
O enunciado diz 03/11/2016 (erro de digitação, certamente 2026). Confirme no AVA. Entregar após o prazo ou mexer no repo depois = não aceito.

## 1. Trello (quadro público, listas: Backlog, To Do, Doing, Blocked, Review, Done)
Um card por tarefa, com seu nome e a especificação. Mova só 1 card seu por vez em "Doing".
- feature/organizar-dataset-plantvillage
- feature/eda-imagens
- feature/treino-cnn
- feature/avaliacao-cnn
- feature/treino-yolo-v8-v9-v11
- feature/api-classificar-folha
- feature/api-detectar-fruto
- feature/requirements-e-testes-postman
- docs/readme
- docs/video

## 2. GitHub (repositório PRIVADO)
Adicione como colaboradores: `fiesc-junior-prado` e `lab365-operacao`.
```bash
git init && git checkout -b main
git add .gitignore requirements.txt && git commit -m "adiciona estrutura inicial"
git checkout -b develop
git checkout -b feature/eda-imagens develop
# ... trabalhe, commits curtos: "implementa EDA do PlantVillage"
git checkout develop && git merge --no-ff feature/eda-imagens   # (ou Pull Request)
# NÃO apague as branches. No final: merge develop -> main.
```
Commits no imperativo: "implementa X", "corrige Y". Poucos arquivos por commit.

## 3. Treinos no Google Colab (GPU: Ambiente de execução > T4)
- Kaggle: baixe PlantVillage , `emmarex/plantdisease`.
- Roboflow: baixe um dataset de maçã/tomate no formato YOLOv8 para `datasets/frutos/`.
- Rode scripts 00 → 03, baixe `models/*` e `reports/*` e coloque no repo.
- Se os `.pt/.keras` passarem de 100 MB no GitHub, use Git LFS.

## 4. Postman
POST `http://127.0.0.1:8000/detectar-fruto?modelo=v8`, Body > form-data, chave `imagem` tipo File. Teste v8, v9 e v11 e a rota `/classificar-folha`.

## 5. Vídeo (máx. 7 min, rosto visível, boa luz)
1. Objetivo + demonstração (Postman/Swagger) ~2 min
2. Como executar ~1 min
3. Como organizou no Trello ~1 min
4. Branches criadas e objetivos ~1 min
5. O que melhoraria ~1 min
Suba no Google Drive ("qualquer pessoa com o link – leitor").

## 6. Submissão no AVA
3 links: GitHub, vídeo, Trello. Cole os links de vídeo e Trello no README.
