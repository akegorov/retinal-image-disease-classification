"""Package and install the trained model"""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

# Weights and validation thresholds from finetune-s42-f1-brightness (split_v2)
DIGESTS = {
    "model.pt": "307cb76b6f1557e957ac400159079a1aeb00e21120519185b1b6f7920853cb88",
    "thresholds.json": "c7aee6f664742ace6297ebb203bcbf64473810f24349b105d0c152f71bfc39a2",
}
ROOT = Path(__file__).resolve().parents[1]


def verify(files: dict[str, bytes]) -> None:
    for name, digest in DIGESTS.items():
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def pack(folder: Path, archive: Path) -> None:
    files = {name: (folder / name).read_bytes() for name in DIGESTS}
    verify(files)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)


def install(archive: Path, folder: Path) -> None:
    with ZipFile(archive) as bundle:
        if sorted(bundle.namelist()) != sorted(DIGESTS):
            raise ValueError("Expected only model.pt and thresholds.json")
        if sum(info.file_size for info in bundle.infolist()) > 50 * 1024**2:
            raise ValueError("Unexpected bundle size")
        files = {name: bundle.read(name) for name in DIGESTS}
    verify(files)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        dest = folder / name
        if dest.exists() and dest.read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite {dest}")
    for name, content in files.items():
        dest = folder / name
        if not dest.exists():
            with dest.open("xb") as out:
                out.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    create = cmds.add_parser("pack")
    create.add_argument("run", type=Path)
    create.add_argument(
        "--archive", type=Path, default=ROOT / "outputs" / "odir-resnet18-s42.zip"
    )
    extract = cmds.add_parser("install")
    extract.add_argument("archive", type=Path)
    extract.add_argument("--dest", type=Path, default=ROOT / "checkpoints")
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.run, args.archive)
        print(f"Created {args.archive}")
    else:
        install(args.archive, args.dest)
        print(f"Verified model and thresholds in {args.dest}")


if __name__ == "__main__":
    main()
