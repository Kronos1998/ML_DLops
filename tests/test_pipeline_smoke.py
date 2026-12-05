import numpy as np
import pandas as pd

from src.ml_pipeline import prepare_features, build_pipeline, save_pipeline, load_pipeline


def test_pipeline_fit_predict_and_pickle(tmp_path):

    frame = pd.DataFrame({
        "price": [100, 120, 90, 150, 130, 110, 95, 160, 140, 105],
        "accommodates": [2, 3, 1, 4, 3, 2, 1, 5, 4, 2],
        "room_type": ["Private", "Entire", "Private", "Entire", "Private",
                      "Private", "Shared", "Entire", "Entire", "Private"],
    })
    X, y = prepare_features(frame, "price")
    pipeline = build_pipeline(X)
    pipeline.fit(X, y)
    before = pipeline.predict(X)

    path = save_pipeline(pipeline, tmp_path / "model.pkl")
    loaded = load_pipeline(path)
    after = loaded.predict(X)

    assert len(after) == len(frame)
    assert np.allclose(before, after)
