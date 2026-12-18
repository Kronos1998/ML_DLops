import numpy as np
from src.ml_pipeline import save_pipeline, load_pipeline


def test_transform_and_predict(fitted):
    pipeline, X = fitted
    new = X.copy()
    new.loc[2, 'room_type'] = 'Unseen category'
    transformed = pipeline.named_steps['preprocessor'].transform(new)
    # OneHotEncoder может возвращать sparse matrix.
    dense = transformed.toarray() if hasattr(transformed, 'toarray') else transformed
    assert dense.shape[0] == len(new)
    assert np.isfinite(dense).all()
    predictions = pipeline.predict(new)
    assert predictions.shape == (len(new),)
    assert np.isfinite(predictions).all()


def test_serialization(fitted, tmp_path):
    pipeline, X = fitted
    path = save_pipeline(pipeline, tmp_path / 'model.pkl')
    np.testing.assert_allclose(pipeline.predict(X), load_pipeline(path).predict(X))
