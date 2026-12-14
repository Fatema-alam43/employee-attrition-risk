import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold

from .model import build_pipeline


def outer_splits(X, y, cfg):
    cv = RepeatedStratifiedKFold(n_splits=cfg["cv"]["outer_splits"], n_repeats=cfg["cv"]["outer_repeats"], random_state=cfg["seed"])
    return list(cv.split(X, y))


def nested_cv(X, y, cfg):
    """Tune C in an inner loop on the training rows only, then score on the untouched validation fold."""
    scores = []
    inner = StratifiedKFold(cfg["cv"]["inner_splits"], shuffle=True, random_state=cfg["seed"])
    for tr, va in outer_splits(X, y, cfg):
        gs = GridSearchCV(build_pipeline(X), {"clf__C": cfg["model"]["C_grid"]}, scoring=cfg["cv"]["primary_metric"], cv=inner)
        gs.fit(X.iloc[tr], y.iloc[tr])
        scores.append(average_precision_score(y.iloc[va], gs.predict_proba(X.iloc[va])[:, 1]))
    return np.array(scores)
