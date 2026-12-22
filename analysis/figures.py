"""Paper figures (Figs. 2-4). Usage: python analysis/figures.py results/tables results/figures"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TAB = sys.argv[1]; OUT = sys.argv[2]
import os; os.makedirs(OUT, exist_ok=True)
AZUL, LARANJA = "#257de0", "#f47230"          # accumulated, fresh
TINTA, TINTA2, GRADE = "#191919", "#666666", "#e6e6e6"
ORDEM = ["Llama 3.1 8B", "Gemma 4 12B", "gpt-oss-20b", "Gemma 4 31B", "Qwen3.6-35B-A3B"]  # by size
# STIXGeneral ships with matplotlib and is Times-like, matching the JBCS body text
_serif = "STIXGeneral"
plt.rcParams.update({
    "font.family": _serif, "font.size": 8, "axes.titlesize": 8.5,
    "axes.edgecolor": TINTA2, "axes.linewidth": 0.6, "axes.labelcolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
def num(x, d=2): return f"{x:.{d}f}"  # English: decimal point

# ---------- Figure: F1 difference ----------
d = pd.read_csv(f"{TAB}/2_diferenca_pareada.csv").set_index("modelo").loc[ORDEM[::-1]]
fig, ax = plt.subplots(figsize=(3.4, 2.3))  # one journal column
y = np.arange(len(d))
ax.axvline(0, color=TINTA2, lw=0.8)
for i, (m, r) in enumerate(d.iterrows()):
    sig = bool(r.significativo_holm)
    ax.plot([r.dif_f1_ic_inf, r.dif_f1_ic_sup], [i, i], color=AZUL, lw=2, solid_capstyle="round")
    ax.plot(r.dif_f1, i, "o", ms=6, mfc=AZUL if sig else "white", mec=AZUL, mew=1.6, zorder=3)
    rot = ("+" if r.dif_f1 > 0 else "−") + num(abs(r.dif_f1), 3) + ("" if sig else "  (n.s.)")
    if r.dif_f1 < 0:  # label left of the interval, clear of the zero line
        ax.text(r.dif_f1_ic_inf - 0.008, i, rot, va="center", ha="right", fontsize=7, color=TINTA)
    else:
        ax.text(r.dif_f1_ic_sup + 0.008, i, rot, va="center", fontsize=7, color=TINTA)
ax.set_yticks(y, d.index); ax.tick_params(axis="y", length=0, labelsize=7.5)
ax.set_xlabel("F1 difference (accumulated − fresh)")
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
ax.set_xlim(-0.16, 0.47)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
ax.grid(axis="x", color=GRADE, lw=0.6); ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
fig.savefig(f"{OUT}/fig_diferenca_f1.pdf")

# ---------- Figures by position (2x3 grid, legend in the 6th panel) ----------
p = pd.read_csv(f"{TAB}/3_por_posicao.csv")
rotulos_x = ["1–10", "", "", "", "", "51–60", "", "", "", "", "", "111+"]
def por_posicao(col, ylab, nome, ref=None, ylim=None, pct=False):
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.3), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, ORDEM):
        g = p[p.modelo == m].reset_index(drop=True)
        x = np.arange(len(g))
        f = (lambda s: s * 100) if pct else (lambda s: s)
        for cond, cor, ls, mfc in (("novo", LARANJA, "--", "white"), ("acum", AZUL, "-", AZUL)):
            ax.fill_between(x, f(g[f"{col}_{cond}_inf"]), f(g[f"{col}_{cond}_sup"]), color=cor, alpha=0.13, lw=0)
            ax.plot(x, f(g[f"{col}_{cond}"]), ls=ls, color=cor, lw=1.6, marker="o", ms=3.2, mfc=mfc, mec=cor, mew=1)
        if ref is not None: ax.axhline(ref, color=TINTA2, lw=0.8, ls=":")
        ax.set_title(m, loc="left", color=TINTA)
        ax.set_xticks(x, rotulos_x)
        ax.grid(axis="y", color=GRADE, lw=0.6); ax.set_axisbelow(True)
        if ylim: ax.set_ylim(*ylim)
    leg = axs.flat[5]; leg.axis("off")
    h = [Line2D([], [], color=LARANJA, ls="--", lw=1.6, marker="o", ms=4, mfc="white", mec=LARANJA, label="Fresh context"),
         Line2D([], [], color=AZUL, ls="-", lw=1.6, marker="o", ms=4, mfc=AZUL, mec=AZUL, label="Accumulated context")]
    if ref is not None: h.append(Line2D([], [], color=TINTA2, ls=":", lw=0.8, label="True proportion (50%)"))
    leg.legend(handles=h, loc="center left", fontsize=8, handlelength=2.6)
    # every panel repeats its tick labels and axis titles, so each can be read on its own
    for ax in list(axs.flat)[:5]:
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Position in conversation")
        ax.set_ylabel(ylab)
    if pct: axs[0, 0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    else: axs[0, 0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 1)))
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    fig.savefig(f"{OUT}/{nome}.pdf")

por_posicao("f1", "F1 (hate class)", "fig_f1_por_posicao", ylim=(0.2, 0.85))
por_posicao("pct_pred_odio", "Classified as hate", "fig_pct_odio_por_posicao", ref=50, ylim=(0, 70), pct=True)
print("ok")
