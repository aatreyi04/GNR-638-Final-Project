#!/usr/bin/env bash
# setup.bash
# Run once before inference. Requires internet.
# Creates conda env 'gnr_project_env' (Python 3.11),
# installs all deps, downloads Qwen2.5-VL-7B weights locally.

set -euo pipefail

REPO_URL="https://github.com/aatreyi04/GNR-638-Final-Project.git"

echo "=== [1/5] Cloning repository ==="
git clone "$REPO_URL" .

echo "=== [2/5] Creating conda environment: gnr_project_env (Python 3.11) ==="
conda create -n gnr_project_env python=3.11 -y

echo "=== [3/5] Installing PyTorch (CUDA 12.6) ==="
conda run -n gnr_project_env pip install \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cu124

echo "=== [4/5] Installing Python dependencies ==="
conda run -n gnr_project_env pip install \
    "transformers>=4.49.0" \
    "accelerate>=0.30.0" \
    "bitsandbytes>=0.43.0" \
    "qwen-vl-utils>=0.0.8" \
    "opencv-python-headless>=4.9.0" \
    "Pillow>=10.0.0" \
    "pandas>=2.0.0" \
    "tqdm>=4.66.0" \
    "huggingface_hub>=0.22.0" \
    numpy

echo "=== [5/5] Downloading Qwen2.5-VL-7B-Instruct weights to ./qwen2_5_vl_7b ==="
conda run -n gnr_project_env python - <<'PYEOF'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
    local_dir="./qwen2_5_vl_7b",
    ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
)
print("[setup.bash] Model weights saved to ./qwen2_5_vl_7b")
PYEOF

echo "=== Setup complete ==="
echo "Run inference with:"
echo "  conda activate gnr_project_env"
echo "  python inference.py --test_dir <absolute_path_to_test_dir>"
