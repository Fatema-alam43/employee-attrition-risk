import hashlib, json
import yaml


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["config_hash"] = config_hash(cfg)
    return cfg


def config_hash(cfg):
    clean = {k: v for k, v in cfg.items() if k != "config_hash"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:12]
