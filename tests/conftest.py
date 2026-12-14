import numpy as np, pandas as pd, pytest
from sklearn.datasets import make_classification


@pytest.fixture
def toy():
    Xa, y = make_classification(n_samples=400, n_features=6, n_informative=3, weights=[0.84], random_state=0)
    X = pd.DataFrame(Xa, columns=[f"f{i}" for i in range(6)]); X["dept"] = np.where(np.arange(400) % 3 == 0, "a", "b")
    return X, pd.Series(y)
