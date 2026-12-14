import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_xy(cfg):
    d = pd.read_csv(cfg["data"]["csv"])
    y = (d[cfg["data"]["outcome"]] == cfg["data"]["positive_label"]).astype(int)
    X = d.drop(columns=[cfg["data"]["outcome"]] + [c for c in cfg["data"]["drop_columns"] if c in d.columns])
    if cfg["data"]["drop_constant"]:
        X = X.loc[:, X.nunique() > 1]
    return X, y


def locked_split(X, y, cfg):
    """The locked test set is carved out first, once, and is never touched by tuning or model selection."""
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=cfg["split"]["locked_test_size"], stratify=y, random_state=cfg["seed"])
    assert not set(X_dev.index) & set(X_test.index), "a row is on both sides of the locked split"
    return X_dev, X_test, y_dev, y_test
