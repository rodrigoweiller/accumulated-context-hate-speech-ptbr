#!/bin/bash
# Rode NO NÓ DE LOGIN do cluster, uma vez só, de dentro da pasta do experimento:
#     bash cluster/00_preparar.sh
# Cria o ambiente Python e baixa o código-fonte do llama.cpp (precisa de internet,
# por isso é feito aqui e não no nó de GPU).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== Python: $(python3 --version)"
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q -U pip
pip install -q -r requirements.txt "huggingface_hub[cli]" cmake
echo "== bibliotecas instaladas"

if [ ! -d llama.cpp ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp
fi
echo "== llama.cpp na versão: $(git -C llama.cpp log -1 --format='%h %cd' --date=short)"

mkdir -p logs modelos resultados
echo
echo "Pronto. Próximo passo: sbatch cluster/01_diagnostico.sbatch"
