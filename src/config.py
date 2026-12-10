"""Wczytywanie config.yaml i rozwiazywanie sciezek wzgledem katalogu projektu."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
_config = None


def load_config():
    global _config
    if _config is None:
        with open(ROOT / "config.yaml", encoding="utf-8") as f:
            _config = yaml.safe_load(f)
    return _config


def project_path(rel):
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def metric_ids():
    return [m["id"] for m in load_config()["metrics"]]
