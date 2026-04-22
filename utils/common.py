import json
import joblib
from pathlib import Path

def save_object(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)

def load_object(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return joblib.load(path)

def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
