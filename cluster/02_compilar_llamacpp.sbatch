#!/bin/bash
# Compila o llama-server com suporte à GPU (CUDA). Precisa rodar num nó com GPU.
# Rode da pasta do experimento:   sbatch cluster/02_compilar_llamacpp.sbatch
# Saída em logs/compilar_<número>.out. Se terminar com "COMPILOU", está pronto.
#SBATCH --job-name=compilar
# NOTE: set the partition to your cluster's GPU partition
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/compilar_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate            # o cmake vem daqui (instalado pelo 00_preparar.sh)

# acha o nvcc: no PATH, em /usr/local/cuda ou via 'module load'
if ! command -v nvcc >/dev/null; then
    for d in /usr/local/cuda/bin /usr/local/cuda-*/bin; do
        [ -x "$d/nvcc" ] && export PATH="$d:$PATH" && break
    done
fi
if ! command -v nvcc >/dev/null && command -v module >/dev/null; then
    module load cuda 2>/dev/null || true
fi
if ! command -v nvcc >/dev/null; then
    echo "ERRO: não achei o compilador CUDA (nvcc) neste nó."
    echo "Confira o log do diagnóstico (01_diagnostico.sbatch)."
    exit 1
fi
echo "== usando $(nvcc --version | tail -1)"

# 89 = arquitetura da RTX 4090 (Ada). Compila só ela: muito mais rápido.
cmake -S llama.cpp -B llama.cpp/build \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release -j "$(nproc)" --target llama-server

./llama.cpp/build/bin/llama-server --version
echo "COMPILOU"
