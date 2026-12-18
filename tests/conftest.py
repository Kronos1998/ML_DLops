import numpy as np
import pandas as pd
import pytest
from src.ml_pipeline import build_pipeline, prepare_features


@pytest.fixture
def sample_data():
    # Искусственные данные: никакого доступа к S3 и персональным данным.
    return pd.DataFrame({'listing_id': range(24), 'price': [100 + 5*i for i in range(24)],
                         'accommodates': [1, 2, 3, 4]*6,
                         'room_type': ['Private', 'Entire']*12})


@pytest.fixture
def fitted(sample_data):
    X, y = prepare_features(sample_data)
    X.loc[0, 'accommodates'] = np.nan
    X.loc[1, 'room_type'] = np.nan
    # Маленький лес ускоряет тесты; проверяем контракт, а не качество модели.
    pipeline = build_pipeline(X).set_params(model__n_estimators=5, model__n_jobs=1)
    return pipeline.fit(X, y), X
