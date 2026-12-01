#!/bin/bash -l
#SBATCH --job-name=xmas-render-tex
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# What the door template needs beyond the conda env on eX3's nodes:
# - pdftoppm (the paper card): poppler from conda-forge into xmas-render;
# - LaTeX for the eq_tex cards (amsmath + arev, as on the workstation) and
#   matplotlib's usetex (type1cm, cm-super with type1ec, underscore, geometry,
#   dvipng): a minimal TeX Live (scheme-basic, no docs or sources) in
#   $TL, put on PATH by the env's activation script.
# Then render_check.py, which also typesets a LaTeX label and runs pdftoppm.
# Submit from the folder on the cluster that holds render_check.py.
set -eo pipefail
ENV=$HOME/conda-envs/xmas-render
TL=$HOME/xmas/texlive
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pkgs" "$WORK/tl"
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$WORK/pkgs
conda install -y -q -p "$ENV" -c conda-forge --override-channels --freeze-installed poppler

if [ ! -x "$TL/bin/x86_64-linux/latex" ]; then
    cd "$WORK/tl"
    curl -sSL -o install-tl-unx.tar.gz https://mirror.ctan.org/systems/texlive/tlnet/install-tl-unx.tar.gz
    tar xzf install-tl-unx.tar.gz
    cat > tl.profile <<PROF
selected_scheme scheme-basic
TEXDIR $TL
TEXMFLOCAL $TL/texmf-local
TEXMFSYSVAR $TL/texmf-var
TEXMFSYSCONFIG $TL/texmf-config
TEXMFHOME $TL/texmf-home
TEXMFVAR $TL/texmf-var
TEXMFCONFIG $TL/texmf-config
instopt_adjustpath 0
tlpdbopt_install_docfiles 0
tlpdbopt_install_srcfiles 0
PROF
    ./install-tl-*/install-tl --profile=tl.profile --no-interaction
fi
# (type1ec ships inside cm-super; arev needs bera, mathdesign and charter; tlmgr skips packages already present)
"$TL/bin/x86_64-linux/tlmgr" install arev bera mathdesign charter type1cm cm-super underscore geometry dvipng
mkdir -p "$ENV/etc/conda/activate.d"
echo "export PATH=$TL/bin/x86_64-linux:\$PATH" > "$ENV/etc/conda/activate.d/texlive.sh"

conda activate "$ENV"
which pdftoppm latex dvipng
cd "$HOME/xmas/render"
PYTHONPATH=$HOME/xmas/render python render_check.py
