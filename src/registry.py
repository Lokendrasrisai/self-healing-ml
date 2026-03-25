from pathlib import Path
from typing import Dict, List

from src.config import MODEL_REGISTRY_PATH
from src.utils import load_json, save_json


def load_registry() -> Dict:
    return load_json(MODEL_REGISTRY_PATH, {"production_model": None, "versions": []})


def register_model(version_name: str, metrics: Dict, reason: str, path: Path) -> None:
    registry = load_registry()
    versions: List[Dict] = registry.get("versions", [])
    payload = {
        "version": version_name,
        "metrics": metrics,
        "reason": reason,
        "artifact_path": str(path),
    }
    versions.append(payload)
    registry["versions"] = versions
    registry["production_model"] = version_name
    save_json(MODEL_REGISTRY_PATH, registry)
