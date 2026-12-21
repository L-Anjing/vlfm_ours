set -eu
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/scripts:$PWD/scripts/search_v2" MPLCONFIGDIR=$PWD/runtime/matplotlib OPENBLAS_NUM_THREADS=1
for d in nav_n3 navigation search_v2 search bamos object_bayes lidar lidar_b;do
 /home/carl/miniforge3/envs/vlfm/bin/python -m unittest discover -s test/$d
done
