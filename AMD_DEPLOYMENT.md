# AMD MI300X Deployment Guide

## Architecture

```
MI300X GPU (192GB HBM3)
├── vLLM Server :8000  →  Qwen2.5-7B-Instruct     (~14GB)   coordinator, extraction, QA, report
├── vLLM Server :8001  →  Qwen2.5-32B-Instruct     (~64GB)   analysis
└── vLLM Server :8002  →  Qwen2-VL-7B-Instruct     (~16GB)   vision
                                                      ~94GB total
App Server :7860  →  Gradio web interface (CPU, calls vLLM via HTTP)
```

## Option 1: Docker Compose (Recommended)

### Step 1: Set up AMD Developer Cloud

```bash
# Sign up at https://developer.amd.com/
# Claim $100 credits (covers ~50 hours of MI300X at $1.99/hr)
# Create instance:
#   - Image: Ubuntu 22.04
#   - GPU: AMD Instinct MI300X
#   - Size: 8 vCPU, 64GB RAM
```

### Step 2: Connect and install prerequisites

```bash
ssh root@your-instance-ip

# Update system
apt update && apt upgrade -y

# Install Docker
apt install -y docker.io docker-compose-plugin
systemctl enable docker && systemctl start docker

# Verify ROCm GPU visibility
apt install -y rocm-smi
rocm-smi
```

### Step 3: Clone and configure

```bash
git clone https://github.com/your-username/medResearchAgent.git
cd medResearchAgent

# Copy and edit env if needed (defaults work for Docker)
cp .env .env.local
```

### Step 4: Download models

Models are downloaded automatically by vLLM on first start. To pre-download:

```bash
# Install huggingface hub
pip install huggingface-hub

# Pre-download models (optional — vLLM does this automatically)
huggingface-cli download Qwen/Qwen2.5-7B-Instruct
huggingface-cli download Qwen/Qwen2.5-32B-Instruct
huggingface-cli download Qwen/Qwen2-VL-7B-Instruct
```

### Step 5: Launch everything

```bash
# Start all services (3 vLLM servers + Gradio app)
docker compose up -d

# Watch logs
docker compose logs -f

# Check individual service health
curl http://localhost:8000/health   # text model
curl http://localhost:8001/health   # analysis model
curl http://localhost:8002/health   # vision model
curl http://localhost:7860          # Gradio app
```

The app container waits for all 3 vLLM servers to pass healthchecks before starting.

### Step 6: Access the app

Open `http://your-instance-ip:7860` in a browser.

### Manage services

```bash
docker compose stop          # Stop all
docker compose start         # Start all
docker compose restart       # Restart all
docker compose down          # Stop and remove containers
docker compose logs vllm-text --tail 50   # Check specific service
```

---

## Option 2: Manual Setup (No Docker)

### Step 1: Install ROCm

```bash
# AMD ROCm 6.2 installation
wget https://repo.radeon.com/amdgpu-install/6.2/ubuntu/jammy/amdgpu-install_6.2.60200-1_all.deb
dpkg -i amdgpu-install_6.2.60200-1_all.deb
amdgpu-install --usecase=rocm

# Add user to render group
usermod -aG render $USER
reboot

# Verify
rocm-smi
```

### Step 2: Install vLLM on ROCm

```bash
# Create virtual environment
python3 -m venv vllm-env
source vllm-env/bin/activate

# Install vLLM with ROCm support
pip install vllm
# Or use the ROCm wheel:
# pip install https://github.com/vllm-project/vllm/releases/download/v0.6.0/vllm-0.6.0+rocm62-cp310-cp310-linux_x86_64.whl
```

### Step 3: Start vLLM servers (3 terminals)

```bash
# Terminal 1: Text model (7B)
VLLM_USE_TRITON_FLASH_ATTN=0 python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.25 \
  --download-dir ./models

# Terminal 2: Analysis model (32B)
VLLM_USE_TRITON_FLASH_ATTN=0 python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-32B-Instruct \
  --port 8001 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.50 \
  --download-dir ./models

# Terminal 3: Vision model (VL-7B)
VLLM_USE_TRITON_FLASH_ATTN=0 python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --port 8002 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.25 \
  --download-dir ./models
```

### Step 4: Install and run the app

```bash
# Separate terminal
python3 -m venv app-env
source app-env/bin/activate
pip install -r requirements.txt

python app.py
```

---

## GPU Memory Budget (MI300X 192GB)

| Service | Model | VRAM Allocation | Actual Usage |
|---------|-------|----------------|--------------|
| vllm-text | Qwen2.5-7B | 25% (~48GB) | ~14GB |
| vllm-analysis | Qwen2.5-32B | 50% (~96GB) | ~64GB |
| vllm-vision | Qwen2-VL-7B | 25% (~48GB) | ~16GB |
| **Total** | | **100%** | **~94GB** |

Remaining ~98GB available for KV cache and batching.

---

## AMD-Specific Optimizations

```bash
# Pin to specific GPU (if multiple GPUs)
export HIP_VISIBLE_DEVICES=0
export ROCR_VISIBLE_DEVICES=0

# Memory allocation tuning
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# vLLM ROCm optimizations
export VLLM_USE_TRITON_FLASH_ATTN=0   # Required on some ROCm versions
export HSA_FORCE_FINE_GRAIN_PCIE=1     # MI300X PCIe optimization

# For models that don't fit in a single GPU, use tensor parallelism
# vllm serve Qwen/Qwen2.5-72B-Instruct --tensor-parallel-size 2
```

---

## Troubleshooting

### GPU not detected

```bash
rocm-smi                    # Should show MI300X
/opt/rocm/bin/rocm-smi      # Alternative path
ls /dev/kfd /dev/dri        # Device files must exist
```

### vLLM OOM

Reduce `--gpu-memory-utilization` or `--max-model-len` in the affected service:
```yaml
# In docker-compose.yml, reduce for the failing service:
command: >
  vllm serve Qwen/Qwen2.5-32B-Instruct
  --max-model-len 4096          # Reduce from 8192
  --gpu-memory-utilization 0.40  # Reduce from 0.50
```

### Models downloading slowly

Pre-download on a fast connection and mount via volume:
```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ./models/Qwen2.5-7B-Instruct
# Then mount in docker-compose.yml:
# volumes:
#   - ./models:/root/.cache/huggingface
```

### Port conflicts

```bash
ss -tlnp | grep -E '8000|8001|8002|7860'  # Check what's using the ports
```

---

## Testing the Deployment

```bash
# Test text model
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Hello"}]}'

# Test the full app
curl -X POST http://localhost:7860/api/predict \
  -F "data=[\"efficacy of metformin for PCOS\", null]"
```
