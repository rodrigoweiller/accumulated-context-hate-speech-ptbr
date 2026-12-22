#!/bin/bash
# Descobre o que existe no nó de GPU (CUDA, compilador, internet, disco).
# Rode da pasta do experimento:   sbatch cluster/01_diagnostico.sbatch
# A saída vai pra logs/diagnostico_<número>.out -> confira esse arquivo.
#SBATCH --job-name=diagnostico
# NOTE: set the partition to your cluster's GPU partition
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --time=00:10:00
#SBATCH --output=logs/diagnostico_%j.out

echo "== nó: $(hostname)   data: $(date)"
echo "== sistema: $(grep PRETTY_NAME /etc/os-release)"
echo; echo "== GPU"
nvidia-smi || echo "nvidia-smi NÃO encontrado"
echo; echo "== CUDA (compilador nvcc)"
which nvcc && nvcc --version || echo "nvcc não está no PATH"
ls -d /usr/local/cuda* 2>/dev/null || echo "nada em /usr/local/cuda*"
echo; echo "== módulos disponíveis (se existir 'module')"
(module avail 2>&1 | head -40) || echo "sem sistema de módulos"
echo; echo "== ferramentas"
for p in gcc g++ cmake git curl python3; do printf "%-8s " $p; (command -v $p && $p --version 2>&1 | head -1) || echo "não tem"; done
echo; echo "== CPU e RAM"
nproc; free -g | head -2
echo; echo "== disco"
df -h "$HOME" /scratch 2>/dev/null
echo; echo "== internet a partir do nó de GPU"
timeout 10 python3 -c "import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=8); print('TEM internet')" 2>/dev/null || echo "SEM internet (normal: os downloads são feitos no nó de login)"
