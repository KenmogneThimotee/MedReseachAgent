#!/bin/bash
set -euo pipefail

echo "============================================"
echo " MedResearchAgent — AMD MI300X Setup"
echo "============================================"

# Check for AMD GPU
if ! rocm-smi &>/dev/null; then
    echo "ERROR: rocm-smi not found or no AMD GPU detected."
    echo "This script must run on an AMD GPU instance."
    exit 1
fi

echo ""
echo "GPU detected:"
rocm-smi --showproductname 2>/dev/null | head -5 || rocm-smi | head -10

# Install Docker if missing
if ! command -v docker &>/dev/null; then
    echo ""
    echo "[1/5] Installing Docker..."
    apt-get update -qq
    apt-get install -y -qq docker.io docker-compose-plugin
    systemctl enable docker
    systemctl start docker
else
    echo ""
    echo "[1/5] Docker already installed."
fi

docker --version
docker compose version

# Install git if missing
if ! command -v git &>/dev/null; then
    echo ""
    echo "[2/5] Installing git..."
    apt-get update -qq
    apt-get install -y -qq git curl
else
    echo ""
    echo "[2/5] git already installed."
fi

# Clone repo
REPO_URL="${1:-https://github.com/KenmogneThimotee/MedReseachAgent.git}"
REPO_DIR="medResearchAgent"

echo ""
echo "[3/5] Cloning repository: $REPO_URL"
if [ -d "$REPO_DIR" ]; then
    echo "Directory $REPO_DIR exists, pulling latest..."
    cd "$REPO_DIR"
    git pull || true
else
    git clone "$REPO_URL" "$REPO_DIR"
    cd "$REPO_DIR"
    cp env.example .env
fi

# Pre-download models (optional but saves time on first docker compose up)
echo ""
echo "[4/5] Pre-downloading models (this takes a while)..."
pip install -q huggingface-hub 2>/dev/null || pip3 install -q huggingface-hub 2>/dev/null || true

MODELS_DIR="./models"
mkdir -p "$MODELS_DIR"

for MODEL in "Qwen/Qwen2.5-7B-Instruct" "Qwen/Qwen2.5-32B-Instruct" "Qwen/Qwen2-VL-7B-Instruct"; do
    MODEL_NAME=$(basename "$MODEL")
    if [ -d "$MODELS_DIR/$MODEL_NAME" ]; then
        echo "  ✓ $MODEL already downloaded"
    else
        echo "  Downloading $MODEL..."
        huggingface-cli download "$MODEL" --local-dir "$MODELS_DIR/$MODEL_NAME" 2>/dev/null || {
            echo "  ⚠ Download failed for $MODEL — vLLM will download on first start"
        }
    fi
done

# Pull Docker images
echo ""
echo "[5/5] Pulling vLLM ROCm image..."
docker compose pull 2>/dev/null || docker pull rocm/vllm:latest

# Done
echo ""
echo "============================================"
echo " Setup complete!"
echo "============================================"
echo ""
echo "To start all services:"
echo "  cd $REPO_DIR"
echo "  docker compose up -d"
echo ""
echo "To watch logs:"
echo "  docker compose logs -f"
echo ""
echo "To stop:"
echo "  docker compose down"
echo ""
echo "The app will be available at: http://$(hostname -I 2>/dev/null | awk '{print $1}' || echo 'YOUR-INSTANCE-IP'):7860"
