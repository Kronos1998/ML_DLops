import numpy as np
from fastapi.testclient import TestClient
import api
from src.ml_pipeline import save_pipeline


def test_predict(fitted, tmp_path, monkeypatch):
    pipeline, X = fitted
    path = save_pipeline(pipeline, tmp_path / 'model.pkl')
    # Подменяем только путь: настоящий lifespan загружает настоящий Pipeline.
    monkeypatch.setattr(api, 'MODEL_PATH', str(path))
    rows = X.iloc[2:5]
    with TestClient(api.app) as client:
        assert client.get('/health').json()['model_loaded'] is True
        response = client.post('/predict', json={'instances': rows.to_dict('records')})
        assert response.status_code == 200
        np.testing.assert_allclose(response.json()['predictions'], pipeline.predict(rows))
        assert client.post('/predict', json={'instances': []}).status_code == 422
    assert 'pipeline' not in api.state
