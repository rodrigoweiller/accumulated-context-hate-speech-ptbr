"""Estima quantos tokens de entrada cada condição vai gastar, ANTES de rodar.

No chat acumulado, cada mensagem reenvia o histórico inteiro, então o custo cresce muito
rápido. Rode isso e multiplique pelo preço por milhão de tokens de cada provedor.

Uso:
    python estimar_tokens.py --limite-contexto 120000
    python estimar_tokens.py --limite-contexto 120000 --max-msgs 200
"""
import argparse
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).parent

ap = argparse.ArgumentParser()
ap.add_argument("--amostra", default="amostra.csv")
ap.add_argument("--prompt", default=str(AQUI / "prompts" / "prompt_odio_amplo.txt"))
ap.add_argument("--limite-contexto", type=int, default=120000)
ap.add_argument("--max-msgs", type=int)
ap.add_argument("--chars-por-token", type=float, default=3.5, help="aprox. para português")
a = ap.parse_args()

tpl = Path(a.prompt).read_text(encoding="utf-8").strip()
textos = pd.read_csv(a.amostra).sort_values("ordem").texto.astype(str)
tok = [len(tpl.replace("{texto}", t)) / a.chars_por_token + 5 for t in textos]  # +5: resposta e formatação

novo = sum(tok)
acum, hist, n, conversas = 0.0, 0.0, 0, 1
for t in tok:
    if (hist + t > a.limite_contexto or (a.max_msgs and n >= a.max_msgs)) and n:
        hist, n, conversas = 0.0, 0, conversas + 1
    hist += t
    acum += hist
    n += 1

print(f"{len(tok)} textos, ~{novo / len(tok):.0f} tokens por mensagem")
print(f"chat novo     : ~{novo / 1e6:8.1f} milhões de tokens de entrada")
print(f"chat acumulado: ~{acum / 1e6:8.1f} milhões de tokens de entrada  ({conversas} conversas, "
      f"~{len(tok) / conversas:.0f} textos por conversa)")
print("Com cache de prompt (o histórico repetido sai bem mais barato em vários provedores), o custo "
      "real do acumulado pode ser bem menor. Confira os preços atuais de cada provedor.")
