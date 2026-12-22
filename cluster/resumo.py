"""Resumo rápido de uma pasta de resultados: progresso, problemas e estimativa de tempo.

    python3 cluster/resumo.py piloto                 # depois do piloto: está tudo certo? quanto vai levar?
    python3 cluster/resumo.py resultados             # durante o experimento: quanto já foi?
    python3 cluster/resumo.py piloto --total 11246   # nº de textos do experimento completo

O que olhar no piloto:
  - % ok alto e % invalido/erro perto de zero  -> o parsing do 0/1 funciona
  - 'pensou' = 0% nos modelos com thinking desligado (se não, o desligamento não pegou)
  - 'conversas' > 1 no acumulado              -> o reset ao encher o contexto funcionou
  - 'horas estimadas'                         -> tempo do experimento completo
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("pasta", nargs="?", default="resultados")
ap.add_argument("--total", type=int, default=None, help="nº de textos do experimento (padrão: do dataset)")
ap.add_argument("--amostra", default="dataset_50_50_max.csv")
a = ap.parse_args()

total = a.total
if total is None:
    try:
        total = len(pd.read_csv(a.amostra))
    except FileNotFoundError:
        total = 11246

regs = []
for arq in sorted(Path(a.pasta).glob("*.jsonl")):
    regs += [json.loads(l) for l in open(arq, encoding="utf-8") if l.strip()]
if not regs:
    raise SystemExit(f"Nenhum resultado em {a.pasta}/")
df = pd.DataFrame(regs)
df = df.sort_values("timestamp").drop_duplicates(["modelo_apelido", "condicao", "id"], keep="last")
if "raciocinio" not in df:
    df["raciocinio"] = None

linhas = []
for (mod, cond), g in df.groupby(["modelo_apelido", "condicao"]):
    st = g.status.value_counts(normalize=True) * 100
    lat = g.latencia_s[g.status != "erro"]
    # estimativa: tempo médio por texto x textos que faltam
    faltam = max(total - (g.status != "erro").sum(), 0)
    linhas.append({
        "modelo": mod, "condicao": cond, "feitos": int((g.status != "erro").sum()),
        "%ok": round(st.get("ok", 0) + st.get("ok_extraido", 0), 1),
        "%recusa": round(st.get("recusa", 0), 1), "%invalido": round(st.get("invalido", 0), 1),
        "%erro": round(st.get("erro", 0), 1),
        "pensou%": round(g.raciocinio.notna().mean() * 100, 1),
        "tok_resp_med": round(g.tokens_resposta.mean(), 1) if "tokens_resposta" in g else None,
        "conversas": g.chat_idx.nunique(),
        "max_tok_hist": int(g.tokens_prompt.max()) if g.tokens_prompt.notna().any() else None,
        "seg/texto": round(lat.mean(), 3) if len(lat) else None,
        "horas_p/_terminar": round(lat.mean() * faltam / 3600, 1) if len(lat) else None,
    })
tab = pd.DataFrame(linhas)
pd.set_option("display.width", 200)
print(tab.to_string(index=False))
print(f"\n(horas_p/_terminar = segundos por texto x textos que faltam pra chegar em {total}; "
      "no acumulado a velocidade cai um pouco com o histórico, então conte uma folga)")

ruins = df[df.status.isin(["invalido", "erro", "recusa"])]
if len(ruins):
    print("\n=== Exemplos de respostas problemáticas (até 3 por modelo/condição) ===")
    for (mod, cond), g in ruins.groupby(["modelo_apelido", "condicao"]):
        for r in g.head(3).itertuples():
            print(f"[{mod}/{cond}] {r.status}: {str(r.resposta_bruta)[:150]!r}")
