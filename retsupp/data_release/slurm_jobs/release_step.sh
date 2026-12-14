#!/bin/bash -l
# One per-subject step of the OpenNeuro release, as a SLURM array over subject numbers.
#   sbatch --array=3-30 retsupp/data_release/slurm_jobs/release_step.sh stage_anat
#   sbatch --array=3-30 retsupp/data_release/slurm_jobs/release_step.sh deface_subject
# Env: np_deface (FSL flirt + pydeface + nibabel; spec in ../environment_deface.yml).
# Code: the clean clone ~/git/retsupp_release (never the working clone ~/git/retsupp).
#SBATCH --job-name=rs_release
#SBATCH --account=zne.uzh
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/dev/null

set -eo pipefail
STEP=${1:?step name required}
SUBJECT=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")
WORKDIR=/shares/zne.uzh/gdehol/ds-retsupp-openneuro-work
CODE="$HOME/git/retsupp_release"

export TMPDIR="/scratch/$USER/tmp/${SLURM_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMPDIR"

LOGFILE="$WORKDIR/logs/rs_release_${STEP}_sub-${SUBJECT}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}.txt"
mkdir -p "$(dirname "$LOGFILE")"
exec >"$LOGFILE" 2>&1
scontrol update jobid="${SLURM_JOB_ID}" name="rs_${STEP}" || true
echo "Host: $(hostname)  sub-${SUBJECT}  step ${STEP}  started $(date)"
# A node with a stale /shares mount returns empty listings: fail early.
ls /shares/zne.uzh/gdehol/ds-retsupp/sub-01 >/dev/null

ENV="$HOME/data/conda/envs/np_deface"
export FSLDIR="$ENV"
export FSLOUTPUTTYPE=NIFTI_GZ
export PATH="$ENV/bin:$PATH"
export PYTHONPATH="$CODE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
echo "code: $(git -C "$CODE" rev-parse --short HEAD)"

"$ENV/bin/python" -u -m "retsupp.data_release.${STEP}" "$SUBJECT" "${@:2}"
echo "Finished $(date)"
rm -rf "$TMPDIR"
