# Cards do Trello (copie título e descrição; coloque SEU NOME no card como membro)
Listas: Backlog | To Do | Doing | Blocked | Review | Done. Quadro PÚBLICO, novo (não use o de exercícios). Só 1 card seu em "Doing" por vez.

**feature/organizar-dataset-plantvillage**: Baixar PlantVillage (Kaggle) e dividir em train/val/test 70/15/15 com seed fixa (scripts/00_preparar_dataset.py).
**feature/eda-imagens**: Gráficos de balanceamento por classe e saudável x doente, dimensões e amostras com OpenCV (scripts/01_eda.py). Refletir sobre limitações de iluminação.
**feature/treino-cnn**: CNN Keras com Conv2D+MaxPooling2D, Flatten, Dense, Dropout e data augmentation; salvar .keras (scripts/02_treinar_cnn.py).
**feature/avaliacao-cnn**: Acurácia, precisão, recall, curvas, matriz de confusão e análise de erros.
**feature/treino-yolo**: Fine-tuning YOLOv8n, YOLOv9t e YOLO11n no dataset Apple/Tomato; salvar best.pt como yolo_v8/v9/v11.pt.
**feature/avaliacao-yolo**: mAP50, mAP50-95, precisão e recall no teste; discutir falsos positivos/negativos.
**feature/api-classificar-folha**: Endpoint POST /classificar-folha com UploadFile retornando classe, condição e confiança.
**feature/api-detectar-fruto**: Endpoint POST /detectar-fruto?modelo=v8|v9|v11 com Query/Enum e dicionário de modelos carregados 1 vez.
**feature/testes-postman**: Testar rotas no Postman (coleção em postman/) e Swagger.
**docs/readme**: README completo (nome, problema, tecnologias, execução, melhorias, links).
**docs/video**: Gravar vídeo de até 7 min e publicar no Drive.
