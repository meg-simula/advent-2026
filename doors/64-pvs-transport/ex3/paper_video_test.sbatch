#!/bin/bash -l
#SBATCH --job-name=xmas-64-pvideo-test
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Env and output test for the paper's own movie script
# (scripts/make_video.py, Snakefile rule makeVideo), before the full run
# (paper_video.sbatch):
#   1. the rule's conda env: imports, then an off-screen volume render with
#      the GPU mapper (as the script), tried plain, with EGL and under xvfb-run
#   2. a short version of the movie on modelA: a scratch copy of the script
#      with a 100^3 grid instead of 300^3, two hold frames instead of 240 and
#      its own output path; times 0, 12, 24 h (--target-dt 43200)
# Prints the working render mode, the time per frame and the peak memory.
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
cd "$R"
ENV=$(for d in "$R"/.snakemake/conda/*/; do ls -d "$d"lib/python3*/site-packages/k3d >/dev/null 2>&1 && echo "$d"; done | head -1)
[ -n "$ENV" ] || { echo "ERROR: no env with k3d"; exit 1; }
echo "env $ENV"
PY=(conda run -p "$ENV" --no-capture-output python)  # activated, as the rule (dolfin needs it)
export PYTHONPATH="$R/scripts" MPLCONFIGDIR="/tmp/mpl-$SLURM_JOB_ID" LP_NUM_THREADS=16
T=$D/pvideo_test
rm -rf "$T" && mkdir -p "$T"
cat > "$T/vol_check.py" <<'EOF'
import sys, time
import numpy as np
import pyvista as pv
import k3d, cmap, typer, kimimaro  # noqa: F401  (the script's imports)
from extract_vessels import get_tubes  # noqa: F401
from plot_csf_flow import from_k3d  # noqa: F401
g = pv.ImageData(dimensions=(64, 64, 64))
g["v"] = np.linalg.norm(g.points - g.center, axis=1)
pl = pv.Plotter(off_screen=True, window_size=(400, 400))
print("window", pl.ren_win.GetClassName())
pl.add_volume(g, scalars="v", opacity=[0, 0.15], mapper="gpu", shade=False)
t0 = time.time()
img = pl.screenshot(return_img=True)
n = int((img.sum(2) > 0).sum())
print(f"volume render ok: {n} lit pixels, {time.time() - t0:.2f} s")
sys.exit(0 if n > 1000 else 1)
EOF
MODE=""
if timeout 180 "${PY[@]}" "$T/vol_check.py"; then MODE=plain
elif VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow timeout 180 "${PY[@]}" "$T/vol_check.py"; then MODE=egl
elif timeout 180 xvfb-run -a -s "-screen 0 1600x1600x24" "${PY[@]}" "$T/vol_check.py"; then MODE=xvfb
else echo "ENV TEST FAIL: no off-screen volume rendering"; exit 1; fi
echo "ENV TEST PASS (render mode: $MODE)"
echo "$MODE" > "$T/mode"

# 2. the short movie
sed -e 's/^    N = 300$/    N = 100/' \
    -e 's/\[video_times\[-1\]\]\*24\*10/[video_times[-1]]*2/' \
    -e "s#f\"plots/{modelname}/{modelname}.mp4\"#\"$T/modelA-test.mp4\"#" \
    scripts/make_video.py > "$T/make_video_test.py"
diff scripts/make_video.py "$T/make_video_test.py" || true
grep -q "N = 100" "$T/make_video_test.py" && grep -q "$T/modelA-test.mp4" "$T/make_video_test.py" \
  || { echo "ERROR: test copy not patched"; exit 1; }
RUN=("${PY[@]}" "$T/make_video_test.py" modelA --target-dt 43200)
case $MODE in
  egl) export VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow ;;
  xvfb) RUN=(xvfb-run -a -s "-screen 0 1600x1600x24" "${RUN[@]}") ;;
esac
s0=$(date +%s)
/usr/bin/time -v -o "$T/time.txt" "${RUN[@]}" 2>&1 | grep -v "it/s]$" | tail -20
echo "short movie: $(( $(date +%s) - s0 )) s; peak RSS $(grep Maximum "$T/time.txt")"
"${PY[@]}" - "$T/modelA-test.mp4" <<'EOF'
import sys
import imageio.v2 as iio
fr = [f for f in iio.get_reader(sys.argv[1])]
lit = [(f.astype(int).sum(2) > 30).mean() for f in fr]
print("frames", len(fr), fr[0].shape, "lit fraction first/last", round(lit[0], 3), round(lit[-1], 3))
iio.imwrite(sys.argv[1].replace(".mp4", "-last.png"), fr[-1])
sys.exit(0 if len(fr) >= 4 and max(lit) > 0.02 else 1)
EOF
echo "OUTPUT TEST PASS"
