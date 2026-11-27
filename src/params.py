import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MODELS_DIR = ROOT / "models"


def load_params(path=None):
    path = Path(path) if path else DATA_DIR / "vehicle_params.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs():
    for d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
