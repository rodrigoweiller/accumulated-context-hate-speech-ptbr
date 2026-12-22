"""Reproduce every table and statistic reported in the paper from the released predictions.

Usage (from the repository root):
    python analysis/reproduce_paper.py                      # writes results/tables/*.csv
    python analysis/figures.py results/tables results/figures

Inputs:  results/predictions/<model>_<condition>.jsonl  (condition: novo = fresh, acumulado = accumulated)
Outputs: results/tables/
    table3_metrics.csv            accuracy, precision, recall, F1 and MCC per model and condition (Table 3)
    delta_f1.csv                  ΔF1 and ΔMCC with conversation-level bootstrap CIs, permutation p-values, Holm (RQ1)
    regressions.csv               logistic regressions with SEs clustered by conversation (RQ2, RQ3)
    prevalence.csv                precision and F1 recomputed for 12% and 5% hate prevalence
    by_source.csv                 F1 for TuPyE vs. other sources
    gptoss_tokens_by_position.csv gpt-oss tokens per answer by position
    2_diferenca_pareada.csv       input of Fig. 2 (figures.py)
    3_por_posicao.csv             input of Figs. 3 and 4 (figures.py)

All random draws use fixed seeds and the same order as the analysis behind the paper,
so the confidence intervals and p-values come out identical:
    default_rng(42): per model, in the order of ORD, a 2,000-draw conversation bootstrap,
                     a 1,000-draw text bootstrap (reported only in delta_f1.csv) and
                     10,000 sign-flip permutations in chunks of 2,000;
    default_rng(7):  1,000 conversation bootstraps within each position bin.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "results", "predictions")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "tables")
os.makedirs(OUT, exist_ok=True)

NAMES = {"llama8b": "Llama 3.1 8B", "gemma12b": "Gemma 4 12B", "gemma31b": "Gemma 4 31B",
         "gptoss20b": "gpt-oss-20b", "qwen35b": "Qwen3.6-35B-A3B"}
ORD = ["llama8b", "gemma12b", "gptoss20b", "gemma31b", "qwen35b"]

# ------------------------------------------------------------------ load
df = pd.DataFrame([json.loads(l) for f in sorted(glob.glob(PRED + "/*.jsonl")) for l in open(f, encoding="utf-8")])
df = df.sort_values("timestamp").drop_duplicates(["modelo_apelido", "condicao", "id"], keep="last")
fresh = df[df.condicao == "novo"][["modelo_apelido", "id", "label", "origem", "pred", "ordem", "tokens_resposta"]]
accum = df[df.condicao == "acumulado"][["modelo_apelido", "id", "pred", "chat_idx", "posicao_no_chat", "tokens_resposta"]]
par = fresh.merge(accum, on=["modelo_apelido", "id"], suffixes=("_novo", "_acum"))
print("invalid answers (excluded pairwise):")
print(df[df.pred.isna()].groupby(["modelo_apelido", "condicao"]).size().to_string())
par = par[par.pred_novo.notna() & par.pred_acum.notna()].copy()
for c in ("pred_novo", "pred_acum", "label"):
    par[c] = par[c].astype(int)


def metrics(y, p):
    """Hate-class metrics; works on 1-D arrays or on a stack of resamples (last axis)."""
    tp = (y & p).sum(-1); fp = ((1 - y) & p).sum(-1); fn = (y & (1 - p)).sum(-1); tn = ((1 - y) & (1 - p)).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"f1": 2 * tp / (2 * tp + fp + fn), "acc": (tp + tn) / (tp + tn + fp + fn),
                "rec": tp / (tp + fn), "prec": tp / (tp + fp), "spec": tn / (tn + fp),
                "mcc": (tp * tn - fp * fn) / np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn)),
                "pct": p.mean(-1)}


def blocks(g):
    cod, _ = pd.factorize(g.chat_idx)
    return cod, [np.flatnonzero(cod == k) for k in range(cod.max() + 1)]


# ------------------------------------------------------------------ Table 3, prevalence, sources
rows, prev_rows, src_rows = [], [], []
for m in ORD:
    g = par[par.modelo_apelido == m]
    y = g.label.values
    for cond, col in (("Fresh", "pred_novo"), ("Accumulated", "pred_acum")):
        r = metrics(y, g[col].values)
        rows.append(dict(model=NAMES[m], condition=cond, n=len(g), accuracy=r["acc"], precision=r["prec"],
                         recall=r["rec"], f1=r["f1"], mcc=r["mcc"], pct_pred_hate=100 * r["pct"]))
        for pi in (0.12, 0.05):  # P = R·π / (R·π + (1 − spec)(1 − π))
            P = r["rec"] * pi / (r["rec"] * pi + (1 - r["spec"]) * (1 - pi))
            prev_rows.append(dict(model=NAMES[m], condition=cond, prevalence=pi, precision=P,
                                  recall=r["rec"], f1=2 * P * r["rec"] / (P + r["rec"])))
    g = g.assign(src=np.where(g.origem.str.startswith("tupye"), "TuPyE", "Other"))
    for s, h in g.groupby("src"):
        F = metrics(h.label.values, h.pred_novo.values)["f1"]; A = metrics(h.label.values, h.pred_acum.values)["f1"]
        src_rows.append(dict(model=NAMES[m], source=s, n=len(h), f1_fresh=F, f1_accum=A, delta_f1=A - F))
pd.DataFrame(rows).to_csv(f"{OUT}/table3_metrics.csv", index=False)
pd.DataFrame(prev_rows).to_csv(f"{OUT}/prevalence.csv", index=False)
pd.DataFrame(src_rows).to_csv(f"{OUT}/by_source.csv", index=False)

# ------------------------------------------------------------------ RQ1: ΔF1 with conversation-level inference
rng = np.random.default_rng(42); B, BP = 2000, 10000
res = []
for m in ORD:
    g = par[par.modelo_apelido == m].reset_index(drop=True)
    y, pn, pa = g.label.values, g.pred_novo.values, g.pred_acum.values
    cod, bl = blocks(g); K = len(bl)
    d = np.empty(B); dm = np.empty(B)
    for b in range(B):  # resample whole conversations
        idx = np.concatenate([bl[k] for k in rng.integers(0, K, K)])
        A = metrics(y[idx], pa[idx]); N = metrics(y[idx], pn[idx])
        d[b] = A["f1"] - N["f1"]; dm[b] = A["mcc"] - N["mcc"]
    it = rng.integers(0, len(g), size=(1000, len(g)))  # text-level bootstrap, for comparison only
    dt = metrics(y[it], pa[it])["f1"] - metrics(y[it], pn[it])["f1"]
    obs = metrics(y, pa)["f1"] - metrics(y, pn)["f1"]; cnt = 0
    for _ in range(BP // 2000):  # swap the two conditions within whole conversations
        fl = (rng.random((2000, K)) < .5)[:, cod]
        aa = np.where(fl, pn, pa); nn = np.where(fl, pa, pn)
        yy = y[None, :].repeat(2000, 0)
        dd = metrics(yy, aa)["f1"] - metrics(yy, nn)["f1"]
        cnt += int((np.abs(dd) >= abs(obs) - 1e-12).sum())
    so_n = int(((pn == y) & (pa != y)).sum()); so_a = int(((pa == y) & (pn != y)).sum())
    res.append(dict(modelo=NAMES[m], n_texts=len(g), n_conversations=K, dif_f1=obs,
                    ci_text_lo=np.percentile(dt, 2.5), ci_text_hi=np.percentile(dt, 97.5),
                    dif_f1_ic_inf=np.percentile(d, 2.5), dif_f1_ic_sup=np.percentile(d, 97.5),
                    dif_mcc=metrics(y, pa)["mcc"] - metrics(y, pn)["mcc"],
                    mcc_ci_lo=np.percentile(dm, 2.5), mcc_ci_hi=np.percentile(dm, 97.5),
                    p_perm=(cnt + 1) / (BP + 1), p_mcnemar=binomtest(so_a, so_n + so_a, .5).pvalue))
res = pd.DataFrame(res)
res["p_holm"] = multipletests(res.p_perm, method="holm")[1]
res["p_holm_mcnemar"] = multipletests(res.p_mcnemar, method="holm")[1]
res["significativo_holm"] = res.p_holm < 0.05
res.to_csv(f"{OUT}/delta_f1.csv", index=False)
res[["modelo", "dif_f1", "dif_f1_ic_inf", "dif_f1_ic_sup", "significativo_holm"]].to_csv(f"{OUT}/2_diferenca_pareada.csv", index=False)

# ------------------------------------------------------------------ RQ2/RQ3: regressions clustered by conversation
lines = []
for m in ORD:
    g = par[par.modelo_apelido == m]
    base = pd.concat([pd.DataFrame({"conv": g.chat_idx, "label": g.label, "pos": g.posicao_no_chat / 100, "acum": 0, "pred": g.pred_novo}),
                      pd.DataFrame({"conv": g.chat_idx, "label": g.label, "pos": g.posicao_no_chat / 100, "acum": 1, "pred": g.pred_acum})])
    base["acerto"] = (base.pred == base.label).astype(int)
    for target, f in (("correct", "acerto ~ acum * pos"), ("propensity", "pred ~ label + acum * pos")):
        r = smf.logit(f, base).fit(disp=0, cov_type="cluster", cov_kwds={"groups": base["conv"]})
        for t in ("acum", "acum:pos"):
            lo, hi = r.conf_int().loc[t]
            lines.append(dict(model=NAMES[m], analysis=target, term=t, OR=np.exp(r.params[t]),
                              ci_lo=np.exp(lo), ci_hi=np.exp(hi), p=r.pvalues[t]))
    conv_of = dict(zip(g.id, g.chat_idx))
    for cond in ("acumulado", "novo"):  # anchoring on the previous answer
        s = df[(df.modelo_apelido == m) & (df.condicao == cond) & df.pred.notna()]
        s = (s.sort_values(["chat_idx", "ordem"]) if cond == "acumulado" else s.sort_values("ordem")).copy()
        s["prev"] = s.pred.shift()
        if cond == "acumulado":
            s.loc[s.chat_idx != s.chat_idx.shift(), "prev"] = np.nan
        s = s.dropna(subset=["prev"]); s["pred"] = s.pred.astype(int); s["prev"] = s.prev.astype(int)
        s["conv"] = s.id.map(conv_of); s = s.dropna(subset=["conv"])
        r = smf.logit("pred ~ label + prev", s).fit(disp=0, cov_type="cluster", cov_kwds={"groups": s["conv"]})
        lo, hi = r.conf_int().loc["prev"]
        lines.append(dict(model=NAMES[m], analysis="anchoring_" + ("accumulated" if cond == "acumulado" else "fresh"),
                          term="prev", OR=np.exp(r.params["prev"]), ci_lo=np.exp(lo), ci_hi=np.exp(hi), p=r.pvalues["prev"]))
pd.DataFrame(lines).to_csv(f"{OUT}/regressions.csv", index=False)

# ------------------------------------------------------------------ Figs. 3-4: metrics by position bin
rng = np.random.default_rng(7)
EDGES = list(range(0, 111, 10)) + [10_000]
par["faixa"] = pd.cut(par.posicao_no_chat, EDGES, labels=False)
rows = []
for m in ORD:
    for fx, g in par[par.modelo_apelido == m].groupby("faixa"):
        g = g.reset_index(drop=True); y = g.label.values; cod, bl = blocks(g); K = len(bl)
        r = {"modelo": NAMES[m], "faixa": fx, "n": len(g), "n_conv": K}
        bs = [np.concatenate([bl[k] for k in rng.integers(0, K, K)]) for _ in range(1000)]
        for cond, p in (("novo", g.pred_novo.values), ("acum", g.pred_acum.values)):
            mm = metrics(y, p); r[f"f1_{cond}"] = mm["f1"]; r[f"pct_pred_odio_{cond}"] = mm["pct"]
            bf = np.array([metrics(y[i], p[i])["f1"] for i in bs]); bp = np.array([p[i].mean() for i in bs])
            r[f"f1_{cond}_inf"], r[f"f1_{cond}_sup"] = np.nanpercentile(bf, [2.5, 97.5])
            r[f"pct_pred_odio_{cond}_inf"], r[f"pct_pred_odio_{cond}_sup"] = np.percentile(bp, [2.5, 97.5])
        rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/3_por_posicao.csv", index=False)

# ------------------------------------------------------------------ gpt-oss tokens per answer by position
g = par[par.modelo_apelido == "gptoss20b"]
bins = pd.cut(g.posicao_no_chat, EDGES)
pd.DataFrame({"fresh": g.groupby(bins, observed=True).tokens_resposta_novo.mean(),
              "accumulated": g.groupby(bins, observed=True).tokens_resposta_acum.mean()}).to_csv(f"{OUT}/gptoss_tokens_by_position.csv")

pd.set_option("display.width", 200)
print("\nΔF1 (accumulated − fresh), 95% CI over conversations, permutation p (Holm):")
print(res[["modelo", "n_conversations", "dif_f1", "dif_f1_ic_inf", "dif_f1_ic_sup", "dif_mcc", "mcc_ci_lo", "mcc_ci_hi", "p_holm"]].round(3).to_string(index=False))
print(f"\nTables written to {OUT}")
