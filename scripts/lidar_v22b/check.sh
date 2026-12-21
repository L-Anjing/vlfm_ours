set -e
p=/home/carl/miniforge3/envs/vlfm/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/search_v2:$PWD/scripts/search_v21" MPLCONFIGDIR=$PWD/runtime/matplotlib OPENBLAS_NUM_THREADS=1
for f in test/lidar_b test/lidar test/bamos test/object_bayes test/search test/search_v2; do "$p" -m unittest discover -s "$f"; done
"$p" -m unittest test_diag
mkdir -p runtime/lidar_v22b/legacy
cd runtime/lidar_v22b/legacy
"$p" - <<'PY'
import runpy
from pathlib import Path
runpy.run_path('../../../test/test_setup.py')['test_load_and_save_config'](Path.cwd())
runpy.run_path('../../../test/test_visualization.py')['test_visualization']()
print("2 original tests OK")
PY
