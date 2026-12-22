#!/bin/bash
# Rode NO NÓ DE LOGIN (tem internet). Baixa os modelos pra modelos/<apelido>/.
#     bash cluster/03_baixar_modelos.sh              # todos (~65 GB)
#     bash cluster/03_baixar_modelos.sh llama8b      # só um
# Se cair no meio, rode de novo: continua de onde parou.
# Dica: rode dentro do 'tmux' pra não cair se a sua internet oscilar.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

MODELOS="${*:-$(python3 cluster/config_modelo.py locais)}"
echo "== espaço livre no HOME antes:"; df -h "$HOME" | tail -1

for m in $MODELOS; do
    read -r REPO PADRAO DESTINO < <(python3 cluster/config_modelo.py baixar "$m")
    echo; echo "== $m  <-  $REPO  ($PADRAO)"
    hf download "$REPO" --include "$PADRAO" --exclude "*mmproj*" --exclude "*mtp*" --exclude "*MTP*" \
        --local-dir "$DESTINO"
    echo "   arquivo: $(python3 cluster/config_modelo.py gguf "$m")"
    du -sh "$DESTINO"
done

echo; echo "== espaço livre no HOME depois:"; df -h "$HOME" | tail -1
