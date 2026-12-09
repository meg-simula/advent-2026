#!/bin/bash -l
#SBATCH --job-name=xmas-60-setup
#SBATCH --partition=defq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Francis et al., Nat Comput Sci 2024, on eX3: the image of run.sh/run_mito.sh
# without Docker. The authors' SMART v2.2.1 image (pinned digest; Apptainer
# takes the digest alone) plus the
# same upstream one-line fix (patches/smart-2.2.1-sym_expr-type.patch), applied
# to a copy of smart/model_assembly.py that the run jobs bind over the
# original. Then a launch check and the mesh preprocessing for both cases
# (uniform: --single-compartment-im; cristae: without).
set -eo pipefail
DOOR=$HOME/xmas/60
SIF=$DOOR/smart_v2.2.1.sif
IMG=docker://ghcr.io/rangamanilabucsd/smart@sha256:93580e4b619b3be32c67425ef913435e2db79d6463dfba90428b0ea4c301729b
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/cache" "$WORK/tmp" "$WORK/home"
export APPTAINER_CACHEDIR=$WORK/cache APPTAINER_TMPDIR=$WORK/tmp
module load apptainer/1.5.0
[ -f "$SIF" ] || apptainer pull "$SIF" "$IMG"
SMART=/usr/lib/python3/dist-packages/smart/model_assembly.py
mkdir -p "$DOOR/fix"
apptainer exec "$SIF" cat "$SMART" > "$DOOR/fix/model_assembly.orig.py"
cp "$DOOR/fix/model_assembly.orig.py" "$DOOR/fix/model_assembly.py"
(cd "$DOOR/fix" && sed -n '/^--- a/,$p' "$DOOR/patches/smart-2.2.1-sym_expr-type.patch" \
    | sed 's#a/smart/model_assembly.py#model_assembly.py#; s#b/smart/model_assembly.py#model_assembly.py#' \
    | patch model_assembly.py)
diff "$DOOR/fix/model_assembly.orig.py" "$DOOR/fix/model_assembly.py" || true
APP=(apptainer exec --cleanenv --home "$WORK/home" -B "$DOOR/fix/model_assembly.py:$SMART:ro"
    -B "$DOOR/smart-comp-sci:/work" -B "$DOOR/meshes:/meshes:ro" -B "$DOOR:/door"
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg --pwd /work/scripts "$SIF")
timeout 300 "${APP[@]}" python3 -c "import smart, dataclasses; from smart.model_assembly import Parameter; print('smart', smart.__version__ if hasattr(smart, '__version__') else '?', [f.type for f in dataclasses.fields(Parameter) if f.name == 'sym_expr'])"
mkdir -p "$DOOR/mesh"
for CASE in uniform cristae; do
    FLAG=""; [ "$CASE" = uniform ] && FLAG=--single-compartment-im
    [ -f "$DOOR/mesh/mito_mesh_$CASE.h5" ] || timeout 1200 "${APP[@]}" python3 main.py mito-preprocess \
        --input-mesh-file /meshes/mito1_mesh.xml --input-curv-file /meshes/mito1_curvature.xml \
        --output-mesh-file /door/mesh/mito_mesh_$CASE.h5 --output-curv-file /door/mesh/mito_curv_$CASE.xdmf $FLAG
done
ls -la "$DOOR/mesh"
echo "[$(date)] done"
