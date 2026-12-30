#!/bin/bash
#SBATCH --job-name=xview_frcnn
#SBATCH --account=y404
#SBATCH --partition=standard-gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=frcnn-%j.out
#SBATCH --error=frcnn-%j.err
set -euo pipefail
# Enviar DESDE two_stage_experiments. Permisos/partición deben seguir vigentes.
cd "${SLURM_SUBMIT_DIR:?Enviar con sbatch desde two_stage_experiments}"
if [[ ! -f environment.sh ]]; then
  echo 'Falta environment.sh: configurar primero PyTorch en CeSViMa.' >&2
  exit 1
fi
source ./environment.sh
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"
export XVIEW_DETECTION_DIR="${XVIEW_DETECTION_DIR:-/home/y404/PROJECT/xview_detection}"
CONFIG="${1:-configs/01.json}"
MODE="${2:-smoke}"
EXTRA=()
if [[ "${3:-}" == resume ]]; then EXTRA+=(--resume); fi
python - <<'PY'
import torch, torchvision
from torchvision.ops import nms
print('PyTorch:',torch.__version__,'torchvision:',torchvision.__version__,flush=True)
assert torch.cuda.is_available(), 'Sin GPU: se cancela antes de entrenar'
print('GPU:',torch.cuda.get_device_name(),flush=True)
b=torch.tensor([[0.,0.,10.,10.]],device='cuda');s=torch.tensor([.9],device='cuda')
print('NMS GPU:',nms(b,s,.5),flush=True)
PY
srun python -u runner.py --config "$CONFIG" --mode "$MODE" --data "$XVIEW_DETECTION_DIR" "${EXTRA[@]}"
