#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

docker info >/dev/null
docker compose version >/dev/null
export MSYS_NO_PATHCONV=1
helper=(docker run --rm -i --user "$(id -u):$(id -g)")
image=python:3.12-slim

if [[ ! -e .env ]]; then
    (
        umask 077
        tmp=$(mktemp .env.XXXXXX)
        trap 'rm -f "$tmp"' EXIT
        "${helper[@]}" "$image" python - > "$tmp" <<'PY'
import secrets
for name in ("POSTGRES_PASSWORD", "JWT_SECRET"):
    print(f"{name}={secrets.token_hex(32)}")
PY
        mv -n "$tmp" .env
    )
fi

bundle=odir-resnet18-s42.zip
url="https://github.com/akegorov/retinal-image-disease-classification/releases/download/model-v1.0/$bundle"
mkdir -p checkpoints
root=$(pwd -W 2>/dev/null || pwd)
if [[ -f "outputs/$bundle" ]]; then
    helper+=(-v "$root/outputs/$bundle:/bundle.zip:ro")
fi

"${helper[@]}" -v "$root/scripts/model_bundle.py:/scripts/model_bundle.py:ro" \
    -v "$root/checkpoints:/checkpoints" -e "MODEL_BUNDLE_URL=${MODEL_BUNDLE_URL:-$url}" \
    -w /scripts "$image" python - <<'PY'
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

from model_bundle import DIGESTS, install, verify

folder = Path("/checkpoints")
if all((folder / name).is_file() for name in DIGESTS):
    verify({name: (folder / name).read_bytes() for name in DIGESTS})
else:
    archive = Path("/bundle.zip")
    if not archive.exists():
        print("Downloading the model and thresholds...", flush=True)
        archive = Path("/tmp/model.zip")
        try:
            urlretrieve(os.environ["MODEL_BUNDLE_URL"], archive)
        except URLError as exc:
            raise SystemExit(f"Download failed ({exc}). Place odir-resnet18-s42.zip in outputs/ and retry.")
    install(archive, folder)
PY

docker compose up --build -d --wait
echo "Swagger UI: http://localhost:8000/docs"
