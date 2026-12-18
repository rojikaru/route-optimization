#!/usr/bin/env bash
# Build the local ODT/PDF and offline notebook from a completed, verified experiment.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo"
results=$(realpath -- "${1:?path to the completed results.json}")
thesis=$(realpath -- "${2:?path to the existing thesis ODT}")
publish=$(realpath -m -- "${3:?output directory}")
bachelor=$(dirname -- "$thesis")
tool="$bachelor/Tools/odt/chapter3.py"
export PATH="$repo/.venv/bin:$PATH"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mvp-mpl}"
export IPYTHONDIR="${IPYTHONDIR:-/tmp/mvp-ipython}"
export JUPYTER_RUNTIME_DIR="${JUPYTER_RUNTIME_DIR:-/tmp/mvp-jupyter}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p -- "$publish"
december_stage=$(mktemp -d "$publish/.december-stage-XXXXXX")
export DECEMBER_FIGURES="$december_stage/figures"
export DECEMBER_RESULTS="$results"
python - "$DECEMBER_RESULTS" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = json.loads(path.read_text())
search = data["search"]
if len(search["runs"]) != 4 * search["seeds"] or not path.with_name("verification.json").is_file():
    raise SystemExit("Complete all runs and independent verification before packaging")
PY
jupyter nbconvert --execute --to notebook --output-dir "$december_stage" \
  --output december.ipynb notebooks/december.ipynb
python scripts/export_december.py "$december_stage/december.ipynb" "$december_stage/december.html"
python scripts/chapter3_report.py "$results" "$december_stage/Розділ 3.md"
python scripts/december_tables.py "$results" "$december_stage"
PYTHONPATH="${MVP_PANDOC_LIB:-}" /usr/bin/python3 "$tool" \
  "$december_stage/Розділ 3.md" "$thesis" "$december_stage/Пояснювальна записка — груднева чернетка.odt" \
  --pdf "$december_stage/Пояснювальна записка — груднева чернетка.pdf"
PYTHONPATH="${MVP_PANDOC_LIB:-}" /usr/bin/python3 "$tool" \
  "$december_stage/Розділ 3.md" "$thesis" "$december_stage/Пояснювальна записка — пропозиції.odt" \
  --propose
cp -- "$results" "$(dirname -- "$results")/"{verification,indicators}.json "$december_stage/"
chmod u+rw -- "$december_stage/"*.odt
# Publish only after all renderers succeed. Keep figures with the Markdown.
for deliverable in "$december_stage/"*; do
  mv -- "$deliverable" "$publish/"
done
rmdir -- "$december_stage"
