#!/usr/bin/env bash
# Build the WebShop environment of the WebShop test (data/r2orch/test/ood/webshop.jsonl): the upstream simulator at
# a pinned revision, its own Python 3.8 interpreter, the product data and the Lucene search index.
#
#   scripts/r2orch/eval/webshop_setup.sh                          full product set; the 128 test goals need it
#   WEBSHOP_PRODUCTS=1000 scripts/r2orch/eval/webshop_setup.sh    1,000 products, to check the installation quickly
#
# Requirements: R2ORCH_DATA_ROOT; Python 3.8 (WEBSHOP_PYTHON, default python3.8); Java 11 (JAVA_HOME, or java on
# PATH); git and curl.  The full product file is 5.5 GB; the simulator parses it into memory, and the search-engine
# build writes the products a second time and four Lucene indexes.  Measured on our installation of the full set:
# 17 GB of memory at the peak of the build, 19 GB of disk with the interpreter, 8 minutes of building after the
# download, and 15 GB of memory for the running service.  The data come from the pinned copy named in
# data/r2orch/test/ood/SOURCES.json (same revision) and are checked by sha256.
# Result: $R2ORCH_DATA_ROOT/webshop/WebShop (simulator, data/, search_engine/indexes*) and
# $R2ORCH_DATA_ROOT/envs/webshop (interpreter).  A second run keeps the search index when it was built from the
# same product set or from the full one (WEBSHOP_REBUILD=1 builds it again).  Start the environment with
# scripts/r2orch/eval/webshop_serve.sh.
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed -e '$d' -e 's/^# \{0,1\}//'
  exit 0
fi

: "${R2ORCH_DATA_ROOT:?set R2ORCH_DATA_ROOT}"
# The WebShop interpreter must not see packages or libraries of another Python (for example the training
# environment's): a library directory inside another site-packages is searched before this environment's own.
unset PYTHONPATH PYTHONHOME
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  LD_LIBRARY_PATH="$(tr ':' '\n' <<<"$LD_LIBRARY_PATH" | grep -v -E '/(site|dist)-packages/' | paste -sd: - || true)"
  export LD_LIBRARY_PATH
fi
REVISION=64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd
MIRROR=https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453
PRODUCTS="${WEBSHOP_PRODUCTS:-all}"
PYTHON="${WEBSHOP_PYTHON:-python3.8}"
SOURCE="$R2ORCH_DATA_ROOT/webshop/WebShop"
VENV="$R2ORCH_DATA_ROOT/envs/webshop"

case "$PRODUCTS" in
  all)
    FILES=(
      "items_shuffle.json 2ef591d65df3af89e972ab72468eb82cbf124d876552d9f3678667edd620a6c8"
      "items_ins_v2.json 1d36af476bdb8f82a5da62bd8acdabe54cd8de2fa84010d37da5c4890feb447e"
    ) ;;
  1000)
    FILES=(
      "items_shuffle_1000.json 30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269"
      "items_ins_v2_1000.json f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f"
    ) ;;
  *) echo "WEBSHOP_PRODUCTS must be all or 1000" >&2; exit 2 ;;
esac
FILES+=("items_human_ins.json cf78667548a71786e1d9049c24b802e48e1084ad4bb021cae56ce1f6d96954a3")

JAVA="${JAVA_HOME:+$JAVA_HOME/bin/}java"
if ! "$JAVA" -version 2>&1 | head -n 1 | grep -q '"11\.'; then
  echo "WebShop's search engine (pyserini 0.17) needs Java 11: install OpenJDK 11 and set JAVA_HOME" >&2
  exit 2
fi
"$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 8))' || {
  echo "WebShop's pinned requirements need Python 3.8: set WEBSHOP_PYTHON" >&2; exit 2; }

mkdir -p "$(dirname "$SOURCE")" "$(dirname "$VENV")"
[[ -d "$SOURCE/.git" ]] || git clone https://github.com/princeton-nlp/WebShop.git "$SOURCE"
git -C "$SOURCE" checkout --quiet -- web_agent_site/utils.py
git -C "$SOURCE" checkout --quiet "$REVISION"

# The simulator's pinned requirements, without the packages the text environment never imports (the unpinned web
# demo and download tools, the test tools) and with the additions it needs to import today: faiss for pyserini,
# a Werkzeug that still matches the pinned Flask 2.1, and a typing_extensions that the pinned spaCy 3.3 (pydantic
# 1.8) still imports with.  --prefer-binary keeps the unpinned dependencies of the 2022 pins on their last
# releases with Python 3.8 wheels instead of compiling newer ones.
[[ -x "$VENV/bin/python" ]] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
grep -v -E '^(gradio|gdown|pytest|requests_mock|env==|train==)' "$SOURCE/requirements.txt" >"$SOURCE/requirements.text_env.txt"
"$VENV/bin/python" -m pip install --prefer-binary -r "$SOURCE/requirements.text_env.txt" faiss-cpu "Werkzeug<3" \
  "typing_extensions<4.6"
# The simulator's goal module loads this spaCy model when it is imported.
"$VENV/bin/python" -m spacy download en_core_web_sm

mkdir -p "$SOURCE/data"
for entry in "${FILES[@]}"; do
  read -r name sha256 <<<"$entry"
  path="$SOURCE/data/$name"
  [[ -f "$path" ]] || { curl -L --fail --retry 5 -C - -o "$path.part" "$MIRROR/$name"; mv "$path.part" "$path"; }
  "$VENV/bin/python" - "$path" "$sha256" <<'PY'
import hashlib, sys
digest = hashlib.sha256()
with open(sys.argv[1], "rb") as handle:
    for block in iter(lambda: handle.read(1 << 22), b""):
        digest.update(block)
if digest.hexdigest() != sys.argv[2]:
    sys.exit("sha256 mismatch for {}: {}".format(sys.argv[1], digest.hexdigest()))
PY
done

# The simulator reads the 1,000-product files by default; the full set is selected in its utils.py, as upstream says.
if [[ "$PRODUCTS" == all ]]; then
  sed -i.orig -e 's#items_ins_v2_1000\.json#items_ins_v2.json#' -e 's#items_shuffle_1000\.json#items_shuffle.json#' \
    "$SOURCE/web_agent_site/utils.py"
fi

# Search index, as in the upstream setup.sh: one build indexes the product files selected above and writes all
# four indexes, so the index of the full set is complete only after a build from the full set.  indexes.built
# names the product set of the last finished build.
cd "$SOURCE/search_engine"
BUILT="$(cat indexes.built 2>/dev/null || true)"
if [[ "${WEBSHOP_REBUILD:-0}" == 1 || ( "$BUILT" != all && "$BUILT" != "$PRODUCTS" ) ]]; then
  : >indexes.built
  mkdir -p resources resources_100 resources_1k resources_100k indexes
  export PATH="$VENV/bin:$PATH"
  python convert_product_file_format.py
  bash run_indexing.sh
  echo "$PRODUCTS" >indexes.built
fi

echo "WebShop is ready in $SOURCE (revision $REVISION, products: $PRODUCTS)."
echo "Start it with: scripts/r2orch/eval/webshop_serve.sh <episodes.jsonl>"
