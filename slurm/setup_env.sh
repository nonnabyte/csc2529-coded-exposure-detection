#!/usr/bin/env bash
# One-time setup, run on comps0 (login node: downloads are allowed here, GPU work is not).
#   bash slurm/setup_env.sh
# Safe to rerun: finished steps are skipped.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
mkdir -p "$P"/{env,cache,data,repos,runs,logs}

[ -x "$P/env/bin/python" ] || uv venv -q --python 3.11 "$P/env"
uv pip install -q -p "$P/env" torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -q -p "$P/env" -r "$P/code/requirements.txt"

# Detector weights into $TORCH_HOME so GPU jobs never download.
"$P/env/bin/python" -c "from torchvision.models.detection import fasterrcnn_resnet50_fpn as f, FasterRCNN_ResNet50_FPN_Weights as W; f(weights=W.DEFAULT)"

# L-SVPE (reference only; we reuse its STE and U-Net design).
[ -d "$P/repos/lsvpe" ] || git clone -q https://github.com/computational-imaging/lsvpe.git "$P/repos/lsvpe"

# Need for Speed 240 fps (official host ci2cv.net is down; Hugging Face mirror,
# same layout). Streams and unpacks ~49 GB; drops the 30 fps copies.
if [ ! -f "$P/data/nfs_raw/.done" ]; then
    mkdir -p "$P/data/nfs_raw" && cd "$P/data/nfs_raw"
    curl -sSL --retry 5 https://huggingface.co/datasets/xche32/nfs/resolve/main/nfs.tar.gz \
        | tar xz --no-same-owner --no-same-permissions --exclude='*.DS_Store' --exclude='*/30/*'
    touch .done
fi
ln -sfn "$P/data/nfs_raw/nfs" "$P/data/nfs"
echo "sequences: $(ls "$P/data/nfs" | wc -l)"
