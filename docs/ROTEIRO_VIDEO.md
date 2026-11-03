# Roteiro do vídeo (máx. 7 min; rosto visível, boa luz)
**0:00 Apresentação (20s):** "Oi, sou [nome]. Este é o AgroVision, minha API de monitoramento agrícola."
**0:20 Objetivo + demonstração (2 min):** Inspeção manual é lenta e cara; a API classifica folhas (CNN do zero, PlantVillage) e detecta maçãs/tomates (YOLO). Mostre no Postman: /classificar-folha com uma folha; /detectar-fruto com modelo=v8, v9 e v11; cite o JSON (classe, confiança, bbox). Mostre os mAP comparados.
**2:20 Como executar (1 min):** criar venv, pip install -r requirements.txt, colocar os pesos em models/, uvicorn app.main:app --reload, abrir /docs. Treinos feitos no Colab com GPU.
**3:20 Organização (1 min):** mostre o Trello, listas kanban, um card por tarefa com nome das features, 1 card em Doing por vez.
**4:20 Branches (1 min):** main (final), develop (integração), feature/* (uma por tarefa: dataset, eda, cnn, yolo, api...). Branches mantidas após o PR.
**5:20 Melhorias (1 min):** transfer learning, fotos reais de campo, YOLO maior, Docker, testes automatizados, deploy.
**6:20 Encerramento (20s).**
Fale com suas palavras; explique o código que você realmente entendeu.
