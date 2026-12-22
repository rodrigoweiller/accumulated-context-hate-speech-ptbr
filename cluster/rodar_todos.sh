#!/bin/bash
# Manda o experimento COMPLETO, um job por modelo, com os tempos usados no experimento final.
#     bash cluster/rodar_todos.sh
#     bash cluster/rodar_todos.sh gemma31b            # só um (ex.: pra retomar depois de cair)
# O prompt padrão do rodar_experimento.py é o prompts/prompt_odio_amplo.txt (o do experimento final).
# Acompanhe com:  squeue -u $USER    e    python3 cluster/resumo.py resultados
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
declare -A TEMPO=([gptoss20b]=09:00:00 [gemma31b]=09:00:00 [gemma12b]=05:00:00 [qwen35b]=04:00:00 [llama8b]=02:00:00)
for m in ${*:-$(python3 cluster/config_modelo.py locais)}; do
    sbatch --job-name="$m" --time="${TEMPO[$m]:-23:30:00}" cluster/rodar_modelo.sbatch "$m" \
        --prompt prompts/prompt_odio_amplo.txt
done
squeue -u "$USER"
