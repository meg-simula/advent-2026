#!/bin/bash -l
#SBATCH --job-name=xmas-43-run
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/xmas/43/logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Causemann et al., Fluids Barriers CNS 2022: the published simulation
# on a finer mesh (MESH=fineBrainMesh, the paper's; or midBrainMesh), config
# standardNt240 (3 heartbeats, 240 steps), then the authors' post-processing
# of the flow and pressure time series, then extract_views.py (the door's
# frames need only views.npz and the *.yml, a few hundred MB, not the
# ~15 GB of fields).
#
# Sizing: the release's own table (config_files/computational_resources.yml):
# fine mesh 128 cores, ~4000 s factorisation + ~20 s per step (~2.5 h). A
# defq node has 2 x 32 cores with 2 threads each (128 Slurm CPUs): 64 ranks,
# one per physical core, with the whole node to themselves; the
# coarse run here took 60 s + 1.7 s per step on 8 ranks with N = 427,165, and
# the fine mesh is 64x larger (4.5 M cells, N ~ 27 M): direct MUMPS factors
# of several hundred GB, so a whole defq node (~2 TB; Slurm here does not
# track memory, hence --exclusive) and a time limit with margin.
#
# Setup: setup.sbatch (the image as a SIF; the release copied to $D/release
# beforehand); submit this with --dependency=afterok:<setup job>.
set -eo pipefail
D=$HOME/xmas/43
MESH=${MESH:-fineBrainMesh}
CFG=standardNt240
OUT=results/${MESH}_${CFG}
mkdir -p "$D/release/$OUT" "$D/home"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, $SLURM_NTASKS ranks, $MESH"
module load apptainer
# No squashfuse on the nodes: unpack the image once, to node-local /work
W=/work/$USER/$SLURM_JOB_ID
mkdir -p "$W"
export APPTAINER_TMPDIR=$W
apptainer build --sandbox "$W/image" "$D/brainsim.sif" > /dev/null
trap 'rm -rf "$W"' EXIT

# MPI inside the image is MPICH 3.3 (Hydra): launch the ranks on this node
# directly (-launcher fork; under Slurm it would try srun and hang), and check
# that first, briefly, so a hang cannot hold the node.
RUN=(apptainer exec --home "$D/home" -B "$D/release:/work" --pwd /work
    --env PYTHONPATH=/work,OMP_NUM_THREADS=1,HYDRA_LAUNCHER=fork,MPLBACKEND=Agg
    "$W/image")
timeout 120 "${RUN[@]}" mpirun -launcher fork -n 2 python3 -c \
    "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.rank, 'of', MPI.COMM_WORLD.size)" || {
    echo "ERROR: MPI launch check failed or hung; stopping before the run"
    exit 1
}

# the Snakefile's runBrainSim rule (srun -> mpirun -launcher fork)
/usr/bin/time -v "${RUN[@]}" mpirun -launcher fork -n "$SLURM_NTASKS" \
    python3 scripts/runFluidPorousBrainSim.py -c config_files/$CFG.yml \
    -m meshes/$MESH/$MESH.xdmf -o $OUT/results.xdmf
cp "$D/release/config_files/$CFG.yml" "$D/release/$OUT/config.yml"
echo "[$(date)] simulation done"

# the Snakefile's extractFlowData, extractPressureData (half the ranks, as
# there; without xvfb-run, which hangs at exit here) and the key
# quantities (flowPlots.py, pressurePlots.py, displacementPlots.py)
for s in extractFlowData extractPressureData; do
    "${RUN[@]}" mpirun -launcher fork -n $((SLURM_NTASKS / 2)) \
        python3 scripts/$s.py "$MESH" "$CFG" || echo "WARNING: $s failed"
done
for s in flowPlots pressurePlots displacementPlots; do
    "${RUN[@]}" python3 scripts/$s.py "$MESH" "$CFG" || echo "WARNING: $s failed"
done
echo "[$(date)] post-processing done"

# the door's views (extract_views.py): surfaces and cuts with the
# fields of the last beat, a few hundred MB, the only thing copied back with
# the *.yml (the fields stay here)
~/conda-envs/endfoot-fenics/bin/python "$D/extract_views.py" "$D/release/$OUT" \
    "$D/release/meshes/$MESH/${MESH}_labels.xdmf" "$D/release/$OUT/views.npz" \
    || echo "WARNING: extract_views failed"
echo "[$(date)] all done"
