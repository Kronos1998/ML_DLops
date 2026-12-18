from io import BytesIO
from unittest.mock import Mock
import pandas as pd
import pytest
from src.ml_pipeline import load_data_from_s3, prepare_features


def test_s3_read(monkeypatch):
    # Подменяем сетевой клиент объектом с тем же интерфейсом.
    session = Mock()
    client = session.client.return_value
    client.get_object.return_value = {'Body': BytesIO(b'price,rooms\n100,2\n200,3\n')}
    monkeypatch.setattr('src.ml_pipeline.boto3.session.Session', lambda: session)
    result = load_data_from_s3(bucket='test-bucket', key='test.csv')
    client.get_object.assert_called_once_with(Bucket='test-bucket', Key='test.csv')
    pd.testing.assert_frame_equal(result, pd.DataFrame({'price': [100, 200], 'rooms': [2, 3]}))


def test_prepare_features():
    data = pd.DataFrame({'listing_id': [1,2,3], 'price': ['$1,200', 'bad', '90'], 'rooms': [2,3,1]})
    X, y = prepare_features(data)
    assert list(X.columns) == ['rooms']
    assert X.index.tolist() == y.index.tolist() == [0,2]
    assert y.tolist() == [1200.,90.]
    assert 'price' in data  # Исходный DataFrame не меняется.


def test_missing_target():
    with pytest.raises(ValueError, match='Target column'):
        prepare_features(pd.DataFrame({'rooms': [2]}))
