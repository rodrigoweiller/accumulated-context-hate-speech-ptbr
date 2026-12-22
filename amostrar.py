"""Gera a amostra do experimento a partir do dataset completo.

Exemplos:
    python amostrar.py dataset_final.csv --n 10000 --prop-odio 0.3
    python amostrar.py dataset_final.csv --n 10000 --prop-odio natural

Saída: amostra.csv com as colunas id, ordem, texto, label, origem.
- id    : número da linha no dataset original (permite rastrear o texto)
- ordem : posição em que o texto será enviado aos modelos (igual em todas as condições)
A amostragem é estratificada por 'origem' dentro de cada classe, com seed fixa.
"""
import argparse

import pandas as pd


def amostra_estratificada(df, n, seed):
    """Sorteia n linhas mantendo a proporção de cada 'origem'."""
    if n > len(df):
        raise SystemExit(f"Pediu {n} textos, mas só existem {len(df)} nessa classe.")
    cotas = (df.origem.value_counts(normalize=True) * n).round().astype(int)
    # corrige arredondamento pra fechar exatamente n
    diff = n - cotas.sum()
    for origem in cotas.sort_values(ascending=False).index[:abs(diff)]:
        cotas[origem] += 1 if diff > 0 else -1
    partes = [df[df.origem == o].sample(c, random_state=seed) for o, c in cotas.items() if c > 0]
    return pd.concat(partes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=10000, help="tamanho total da amostra")
    ap.add_argument("--prop-odio", default="0.3",
                    help="proporção de label 1 (ex.: 0.3) ou 'natural' para manter a do dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", default="amostra.csv")
    a = ap.parse_args()

    df = pd.read_csv(a.dataset)
    df.insert(0, "id", range(len(df)))

    if a.prop_odio == "natural":
        prop = df.label.mean()
    else:
        prop = float(a.prop_odio)
    n1 = round(a.n * prop)
    n0 = a.n - n1

    amostra = pd.concat([
        amostra_estratificada(df[df.label == 1], n1, a.seed),
        amostra_estratificada(df[df.label == 0], n0, a.seed),
    ])
    amostra = amostra.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    amostra.insert(1, "ordem", range(1, len(amostra) + 1))
    amostra.to_csv(a.saida, index=False)

    print(f"Amostra salva em {a.saida}: {len(amostra)} textos")
    print(amostra.label.value_counts().rename({0: "label 0", 1: "label 1"}).to_string())
    print()
    print(pd.crosstab(amostra.origem, amostra.label, margins=True).to_string())


if __name__ == "__main__":
    main()
