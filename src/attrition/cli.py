import argparse, json, os
import numpy as np

from .config import load_config
from .cv import nested_cv
from .data import file_sha256, load_xy, locked_split


def main(argv=None):
    ap = argparse.ArgumentParser(prog="attrition", description="Run the leakage-free nested CV.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--debug", action="store_true", help="one outer repeat for a quick check")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.debug:
        cfg["cv"]["outer_repeats"] = 1
    np.random.seed(cfg["seed"])
    X, y = load_xy(cfg)
    X_dev, X_test, y_dev, y_test = locked_split(X, y, cfg)          # the locked test set is not used by this command
    scores = nested_cv(X_dev, y_dev, cfg)
    os.makedirs(cfg["output_dir"], exist_ok=True)
    out = {"config_hash": cfg["config_hash"], "data_sha256": file_sha256(cfg["data"]["csv"]), "dev_rows": int(len(X_dev)), "locked_test_rows": int(len(X_test)),
           "outer_folds": int(len(scores)), "mean_pr_auc": float(scores.mean()), "fold_pr_auc": scores.round(4).tolist()}
    json.dump(out, open(os.path.join(cfg["output_dir"], "nested_cv_result.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "fold_pr_auc"}, indent=2))


if __name__ == "__main__":
    main()
