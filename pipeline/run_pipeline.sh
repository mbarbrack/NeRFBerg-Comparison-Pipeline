#!/bin/bash
#SBATCH --job-name=nerfberg_train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=12:00:00
#SBATCH --output=/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu/logs/pipeline_%j.out
#SBATCH --error=/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu/logs/pipeline_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=mbarbrack@uri.edu


# NeRFBerg Full Pipeline Job
# USAGE:
#   sbatch run_pipeline.slurm --iceberg iceberg_01
#   sbatch run_pipeline.slurm --iceberg iceberg_01 --start-at 02

ICEBERG_NAME=""
START_AT="01"

while [[ $# -gt 0 ]]; do
    case $1 in
        --iceberg)  ICEBERG_NAME="$2"; shift 2 ;;
        --start-at) START_AT="$2";     shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ -z "$ICEBERG_NAME" ]]; then
    echo "ERROR: --iceberg <name> is required"
    exit 1
fi

# ---- Paths (dynamic — works on any machine) -----------------
BASE="/work/pi_indrani_mandal_uri_edu/mbarbrack_uri_edu"
FRAMES_DIR="${BASE}/data/${ICEBERG_NAME}/frames"
PROJECT_DIR="${BASE}/projects/${ICEBERG_NAME}"
PIPELINE_DIR="${BASE}/pipeline"
PYTHON="${BASE}/.conda/envs/nerfstudio/bin/python"

mkdir -p "${BASE}/logs" "$PROJECT_DIR"

# ---- Environment --------------------------------------------
module purge
module load cuda/12.1 gcc/9.4.0 ffmpeg/7.0.2 uri/main

source /modules/opt/linux-ubuntu24.04-x86_64/miniforge3/24.7.1/etc/profile.d/conda.sh
conda activate "${BASE}/.conda/envs/nerfstudio"

export PATH="${BASE}/.conda/envs/nerfstudio/bin:$PATH"
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export NERFSTUDIO_NUM_WORKERS=0

# ---- Verify environment -------------------------------------
echo "============================================"
echo "Job:      $SLURM_JOB_ID"
echo "Node:     $SLURMD_NODENAME"
echo "GPU:      $CUDA_VISIBLE_DEVICES"
echo "Iceberg:  $ICEBERG_NAME"
echo "Frames:   $FRAMES_DIR"
echo "Project:  $PROJECT_DIR"
echo "Base:     $BASE"
echo "Start at: stage $START_AT"
echo "Python:   $(which python)"
echo "ns-train: $(which ns-train)"
echo "Time:     $(date)"
echo "============================================"

cd "$BASE"

# ---- Helper -------------------------------------------------
run_stage() {
    local STAGE=$1
    local SCRIPT=$2
    shift 2
    echo ""
    echo ">>> STAGE $STAGE: $SCRIPT $@"
    echo "    Started: $(date)"
    "$PYTHON" "$PIPELINE_DIR/$SCRIPT" "$@"
    local EXIT=$?
    if [[ $EXIT -ne 0 ]]; then
        echo "ERROR: Stage $STAGE failed (exit $EXIT)"
        exit $EXIT
    fi
    echo "    Finished: $(date)"
}

should_run() {
    local stages=("01" "01b" "02" "03" "04")
    local target_idx=0
    local current_idx=0
    for i in "${!stages[@]}"; do
        [[ "${stages[$i]}" == "$START_AT" ]] && target_idx=$i
        [[ "${stages[$i]}" == "$1" ]]        && current_idx=$i
    done
    [[ $current_idx -ge $target_idx ]]
}

# ---- Stage 01: COLMAP sparse --------------------------------
if should_run "01"; then
    run_stage "01" 01_process.py \
        --input  "$FRAMES_DIR" \
        --output "${BASE}/projects" \
        --name   "$ICEBERG_NAME"
fi
# ---- Stage 01b: MVS dense -----------------------------------
if should_run "01b"; then
    run_stage "01b" 01b_dense.py \
        --data "$PROJECT_DIR"
fi

# ---- Stage 02: NeRF training --------------------------------
if should_run "02"; then
    run_stage "02" 02_train.py \
        --data "$PROJECT_DIR" \
        --train-args "--vis tensorboard"

    # Fix experiment_name in config.yml to prevent double-path bug
    CONFIG=$(ls -t "${PROJECT_DIR}/outputs/nerfacto"/*/config.yml 2>/dev/null | head -1)
    if [[ -n "$CONFIG" ]]; then
        sed -i 's/^experiment_name: .*/experiment_name: ""/' "$CONFIG"
        echo "    Patched experiment_name in $CONFIG"
    fi
    # Run evaluation to get PSNR/SSIM
    echo "    Running ns-eval..."
    EVAL_OUTPUT="${PROJECT_DIR}/eval_metrics.json"
    ns-eval \
        --load-config "$CONFIG" \
        --output-path "$EVAL_OUTPUT"
    echo "    Eval metrics saved: $EVAL_OUTPUT"	
fi

# ---- Stage 03: Point cloud export ---------------------------
if should_run "03"; then
    CONFIG=$(ls -t "${PROJECT_DIR}/outputs/nerfacto"/*/config.yml 2>/dev/null | head -1)
    if [[ -z "$CONFIG" ]]; then
        echo "ERROR: No config.yml found in ${PROJECT_DIR}/outputs/nerfacto/"
        exit 1
    fi
    echo "    Using config: $CONFIG"

    ns-export pointcloud \
        --load-config "$CONFIG" \
        --output-dir "${PROJECT_DIR}/exports/pointcloud" \
        --num-points 1000000 \
        --num-rays-per-batch 4096 \
        --normal-method open3d
fi

# ---- Stage 04: Compare & metrics ----------------------------
if should_run "04"; then
    run_stage "04" 04_compare.py \
        --nerf  "${PROJECT_DIR}/exports/pointcloud/point_cloud.ply" \
        --colmap "${PROJECT_DIR}/colmap/dense/0/fused.ply" \
        --measure \
        --export-mesh "${PROJECT_DIR}/exports/iceberg_mesh.ply" \
        --scale-factor "$(python -c "import json; d=json.load(open('${PROJECT_DIR}/scale_factor.json')); print(d['scale_factor'])")" \
	--output "${PROJECT_DIR}/comparison_metrics.json"
fi

# ---- Done ---------------------------------------------------
echo ""
echo "============================================"
echo "Pipeline complete: $ICEBERG_NAME"
echo "Outputs:  $PROJECT_DIR"
echo "Metrics:  $PROJECT_DIR/comparison_metrics.json"
echo "Finished: $(date)"
echo "============================================"
