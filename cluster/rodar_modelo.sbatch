#!/bin/bash
# Roda o experimento de UM modelo num nó de GPU (RTX 4090): sobe o llama-server com o modelo,
# roda as condições 'novo' e 'acumulado' e desliga o servidor.
#
# Rode da pasta do experimento:
#     sbatch --job-name=gemma31b cluster/rodar_modelo.sbatch gemma31b
#     PILOTO=1 sbatch --job-name=piloto_gemma31b --time=03:00:00 cluster/rodar_modelo.sbatch gemma31b
# (o cluster/piloto.sh e o cluster/rodar_todos.sh já fazem isso pra todos os modelos)
#
# Se o job cair ou bater no limite de tempo, mande o MESMO comando de novo: continua de onde parou.
# Variáveis opcionais:
#   CONDICOES="novo acumulado"     quais condições rodar, nessa ordem
#   AMOSTRA=data/corpus.csv        arquivo com os textos
#   PILOTO=1                       teste: 50 textos (novo) e 200 (acumulado), salva em piloto/
# NOTE: set the partition to your cluster's GPU partition
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=23:30:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
MODELO="${1:?uso: sbatch cluster/rodar_modelo.sbatch <apelido do modelo>}"
shift
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

AMOSTRA="${AMOSTRA:-data/corpus.csv}"
CONDICOES="${CONDICOES:-novo acumulado}"
SERVIDOR=./llama.cpp/build/bin/llama-server
[ -x "$SERVIDOR" ] || { echo "ERRO: $SERVIDOR não existe. Rode o cluster/02_compilar_llamacpp.sbatch antes."; exit 1; }
GGUF=$(python3 cluster/config_modelo.py gguf "$MODELO") || exit 1
mapfile -t ARGS < <(python3 cluster/config_modelo.py args "$MODELO")

PORTA=$((20000 + SLURM_JOB_ID % 20000))
export BASE_URL_LOCAL="http://127.0.0.1:${PORTA}/v1"
LOG_SERVIDOR="logs/servidor_${MODELO}_${SLURM_JOB_ID}.log"

echo "== $(date)  nó $(hostname)  job $SLURM_JOB_ID"
echo "== modelo $MODELO: $GGUF"
echo "== opções do servidor: ${ARGS[*]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"$SERVIDOR" -m "$GGUF" --host 127.0.0.1 --port "$PORTA" "${ARGS[@]}" > "$LOG_SERVIDOR" 2>&1 &
PID_SERVIDOR=$!
trap 'kill $PID_SERVIDOR 2>/dev/null; wait $PID_SERVIDOR 2>/dev/null' EXIT

# espera o modelo carregar (até 60 min: o HOME é por rede, então ler ~20 GB demora)
echo -n "== carregando o modelo"
pronto=0
for _ in $(seq 1 720); do
    if python3 -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=3)" \
            "http://127.0.0.1:${PORTA}/health" 2>/dev/null; then pronto=1; break; fi
    if ! kill -0 "$PID_SERVIDOR" 2>/dev/null; then break; fi
    echo -n "."; sleep 5
done
echo
if [ "$pronto" != 1 ]; then
    echo "ERRO: o servidor não subiu. Últimas linhas de $LOG_SERVIDOR:"
    tail -40 "$LOG_SERVIDOR"
    echo "Se aparecer 'out of memory', o modelo + contexto não cabem na 4090."
    exit 1
fi
echo "== servidor no ar. Memória da GPU em uso:"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

for COND in $CONDICOES; do
    EXTRA=()
    if [ "${PILOTO:-0}" = 1 ]; then
        [ "$COND" = novo ] && EXTRA=(--limite 50) || EXTRA=(--limite 200)
        EXTRA+=(--saida-dir piloto)
    fi
    echo; echo "== $(date)  condição $COND"
    python3 -u rodar_experimento.py --modelo "$MODELO" --condicao "$COND" --amostra "$AMOSTRA" "${EXTRA[@]}" "$@"
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "ERRO: rodar_experimento.py saiu com código $rc. Últimas linhas do servidor:"
        tail -20 "$LOG_SERVIDOR"
        exit $rc
    fi
done

echo; echo "== memória máxima da GPU no fim:"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "== $(date)  FIM: $MODELO"
