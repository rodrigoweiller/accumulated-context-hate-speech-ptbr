#!/bin/bash
# Manda o PILOTO de todos os modelos (ou dos que você passar), um job por modelo.
#     bash cluster/piloto.sh
#     bash cluster/piloto.sh llama8b gemma12b
# Depois: python3 cluster/resumo.py piloto
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
for m in ${*:-$(python3 cluster/config_modelo.py locais)}; do
    PILOTO=1 sbatch --job-name="piloto_$m" --time=03:00:00 cluster/rodar_modelo.sbatch "$m"
done
squeue -u "$USER"
