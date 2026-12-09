import hashlib
from importlib.metadata import version

from src.utils.paths import ANNOTATIONS_XLSX, PROJECT_ROOT, SPLITS_DIR


def experiment_fingerprint(split: str) -> dict:
    files = sorted((PROJECT_ROOT / "src").rglob("*.py"))
    files += [
        PROJECT_ROOT / "scripts" / name
        for name in (
            "run_checkpoint.py",
            "cache_checkpoint.py",
            "evaluate_checkpoint.py",
        )
    ]
    return {
        "code": {
            str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in files
        },
        "split": hashlib.sha256((SPLITS_DIR / f"{split}.csv").read_bytes()).hexdigest(),
        "annotations": hashlib.sha256(ANNOTATIONS_XLSX.read_bytes()).hexdigest(),
        "packages": {
            name: version(name)
            for name in ("torch", "torchvision", "numpy", "pandas", "scikit-learn")
        },
    }


def verify_fingerprint(config: dict, expected: dict) -> None:
    if config.get("fingerprint") != expected:
        raise ValueError(
            "Сохранённый запуск не соответствует коду, данным или окружению. "
            "Укажите новую папку для результатов"
        )
