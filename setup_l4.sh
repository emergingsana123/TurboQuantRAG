#!/bin/bash
# Setup script for NVIDIA L4 instance (GCP, us-central1-a)
# Run once after SSH-ing into the instance:
#   gcloud compute ssh l4-instance --zone=us-central1-a --project=smooth-state-472414-s4 --tunnel-through-iap
#   bash setup_l4.sh

set -e

echo "=== TurboQuantRAG environment setup ==="

# --- System deps ---
sudo apt-get update -qq
sudo apt-get install -y python3-pip python3-venv git tmux htop nvtop

# --- Python virtual env ---
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# --- PyTorch with CUDA 12 (L4 supports CUDA 12.x) ---
pip install torch==2.3.0 torchvision --index-url https://download.pytorch.org/whl/cu121

# --- FAISS GPU ---
pip install faiss-gpu

# --- Project deps ---
pip install -r requirements.txt

echo ""
echo "=== GPU check ==="
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo ""
echo "=== Setup complete. Activate with: source .venv/bin/activate ==="
echo ""
echo "Run order:"
echo "  1. python scripts/build_index.py"
echo "  2. python scripts/validate_distortion.py"
echo "  3. python scripts/run_retrieval.py"
echo "  4. python scripts/run_qa.py"
echo ""
echo "Or all at once:"
echo "  python scripts/run_full_experiment.py"
