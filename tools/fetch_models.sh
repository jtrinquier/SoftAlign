#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
converter_python="${SOFTALIGN_PYTHON:-python3}"
"$converter_python" -c 'import numpy; print("Model converter NumPy:", numpy.__version__)'
mkdir -p model_sources/jean_zay
rsync -av --progress --include='*/' --include='bundle.json' --include='configuration.json' \
 --include='best_params.pkl' --include='protocol.json' --exclude='*' \
 uaw64es@jean-zay.idris.fr:/lustre/fsn1/projects/rech/god/uaw64es/SoftAlign/ds_v100_2026-11-25/finished_models_v1/ model_sources/jean_zay/
"$converter_python" tools/import_models.py model_sources/jean_zay
