#!/bin/bash
# The Python tests, run against the INSTALLED kci-vec (not the source tree), from a scratch folder.
# usage: bash tools/wheel_tests.sh <repository root>      (the python on PATH has the wheel installed)
set -eo pipefail
SRC=$1; T=$(mktemp -d); cd "$T"
for f in test_smoke.py test_sparse.py test_hybrid.py test_defaults.py test_filter_large.py test_calibrate.py test_near_equal.py \
         test_knn_graph.py test_score_exact.py test_half_exact.py test_threads.py test_fuzz_defaults.py test_fuzz_sparse.py \
         test_where.py test_cli.py test_text_exact.py test_compat.py test_bridge.py \
         test_within.py test_char1.py test_move_files.py \
         test_forget.py test_build_exact.py test_few_ids.py test_text_forget.py; do
  sed -e 's/^sys\.path\.insert([^;]*); *//' -e '/^sys\.path\.insert/d' "$SRC/clients/python/$f" > "$f"
done
cp "$SRC/tools/run_doc_code.py" "$SRC/docs/API.md" .
python -c "import kci_vec, platform, importlib.metadata as m; print(platform.machine(), m.version('kci-vec'), kci_vec.__file__)"
for t in test_*.py; do
  python -W ignore -u $t > t.out 2>&1 || { cat t.out; echo "FAILED $t"; exit 1; }
  echo "$t: $(tail -1 t.out)"
done
python run_doc_code.py API.md notext | tail -3
python -c "from kci_vec.text import TextIndex; ix = TextIndex('en', mode='sparse', sparse='bm25', verbose=False); ix.add(['paid leave is ten days', 'expenses close at month end']); print(ix.search('how many days of leave', k=1)[0].text)"
echo "wheel tests: all passed"
