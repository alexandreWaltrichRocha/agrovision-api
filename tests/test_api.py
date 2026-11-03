from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_status_endpoint():
    response = client.get("/")
    assert response.status_code == 200

def test_classificar_sem_imagem():
    response = client.post("/classificar-folha")
    assert response.status_code == 422

def test_detectar_fruto_sem_imagem():
    response = client.post("/detectar-fruto")
    assert response.status_code == 422