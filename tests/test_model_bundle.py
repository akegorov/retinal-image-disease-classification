"""Model packaging tests"""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import model_bundle
import pytest


def test_bundle_roundtrip_and_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"model.pt": b"weights", "thresholds.json": b"thresholds"}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(
        model_bundle,
        "DIGESTS",
        {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
    )
    archive = tmp_path / "bundle.zip"
    model_bundle.pack(tmp_path, archive)
    dest = tmp_path / "installed"
    model_bundle.install(archive, dest)
    model_bundle.install(archive, dest)
    assert {f.name: f.read_bytes() for f in dest.iterdir()} == files
    (dest / "model.pt").write_bytes(b"custom")
    with pytest.raises(FileExistsError):
        model_bundle.install(archive, dest)
    assert (dest / "model.pt").read_bytes() == b"custom"


def test_invalid_bundle_cannot_install(tmp_path: Path) -> None:
    archive = tmp_path / "bundle.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("model.pt", b"mismatched")
        bundle.writestr("thresholds.json", b"{}")
    dest = tmp_path / "installed"
    with pytest.raises(ValueError, match="SHA-256"):
        model_bundle.install(archive, dest)
    assert not dest.exists()
