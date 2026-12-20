import os
import glob
import re

import numpy as np
import pandas as pd
import matplotlib
if os.environ.get("MPLBACKEND") is None and not hasattr(__builtins__, "__IPYTHON__"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator
from scipy import stats

import idioma  # IEA37_LANG=en: figuras em inglês, ponto decimal

TAMANHOS = (16, 36, 64)
MODELOS = ("gaussiano", "jensen_area")
NOMES = {"gaussiano": "Gaussiano", "jensen_area": "Jensen (área)"}
COR = {"ag": "#1f77b4", "hc": "#ff7f0e"}   # as mesmas cores das outras figuras
ROT = {"ag": "AG", "hc": "Subida de encosta"}
CINZA = "#6B6B6B"
LARGURA = 6.3   # \textwidth do manuscrito (A4, margens de 2,5 cm)
D, DMIN = 130.0, 260.0
RAIO = {16: 1300.0, 36: 2000.0, 64: 3000.0}
TOL_M = 1.0    # violação considerada (m)


def estilo():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight",
    })


def _num(v, casas=1):
    return idioma.num(v, casas).replace("-", "−")


def _tex(v, casas=1):
    """Número para LaTeX: vírgula decimal e sinal de menos em modo matemático."""
    t = f"{v:.{casas}f}".replace(".", "{,}")
    return f"${t}$"


def virgula(ax, eixo="y"):
    f = FuncFormatter(lambda v, p: (f"{v:g}" if idioma.EN else f"{v:g}".replace(".", ",")).replace("-", "−"))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(f)


def letra(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def pasta(N):
    return "tabelas/" if N == 36 else f"casos/n{N}/tabelas/"


def hl(x, y, nivel=0.95):
    """Hodges-Lehmann (mediana das diferenças x - y) e IC de Moses (aprox. normal),
    a mesma definição de v4_robustez.py."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, m = len(x), len(y)
    d = np.sort((x[:, None] - y[None, :]).ravel())
    z = stats.norm.ppf(0.5 + nivel / 2)
    k = int(np.floor(n * m / 2 - z * np.sqrt(n * m * (n + m + 1) / 12)))
    return float(np.median(d)), float(d[max(k - 1, 0)]), float(d[min(n * m - k, n * m - 1)])


def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))


def ic95(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


# Dados

def carregar_execucoes():
    """Uma linha por execução: ganho (%) sobre o layout-base avaliado com a mesma rosa."""
    linhas = []
    for N in TAMANHOS:
        ex = pd.read_csv(pasta(N) + "E5_execucoes.csv")
        rs = pd.read_csv(pasta(N) + "E5_resumo.csv")
        for m in MODELOS:
            b = rs[(rs.modelo == m) & rs.linha.str.startswith("Layout-base")].iloc[0]
            for _, x in ex[ex.modelo == m].iterrows():
                if x.rosa_otim == 16:
                    linhas.append(dict(N=N, modelo=m, metodo=x.metodo, cond="16/16", semente=x.semente,
                                       aep=x.aep16, ganho=100 * (x.aep16 / b.aep16 - 1)))
                linhas.append(dict(N=N, modelo=m, metodo=x.metodo, cond=f"{x.rosa_otim}/240",
                                   semente=x.semente, aep=x.aep_aval,
                                   ganho=100 * (x.aep_aval / b.aep_aval_media - 1)))
    return pd.DataFrame(linhas)


def viabilidade(repo="iea37-wflo-casestudies"):
    """Menor distância entre turbinas e maior raio de cada layout publicado (m)."""
    import yaml
    saida = {}
    for N in TAMANHOS:
        for f in glob.glob(os.path.join(repo, "cs1-2", "iea37-cs1-results", f"iea37-par*-opt{N}.yaml")):
            p = yaml.safe_load(open(f))["definitions"]["position"]["items"]
            L = np.c_[p["xc"], p["yc"]]
            d = np.hypot(*(L[:, None, :] - L[None, :, :]).transpose(2, 0, 1))
            np.fill_diagonal(d, np.inf)
            k = int(re.search(r"par(\d+)", f).group(1))
            saida[(N, k)] = dict(d_min_m=d.min(), excesso_raio_m=np.hypot(L[:, 0], L[:, 1]).max() - RAIO[N])
    if not saida:
        raise FileNotFoundError(f"Não encontrei os layouts publicados em {repo}/cs1-2/iea37-cs1-results")
    return saida


def carregar_participantes():
    via = viabilidade()
    linhas = []
    for N in TAMANHOS:
        arq = pasta(N) + ("participantes_iea37.csv" if N == 36 else "item1_participantes.csv")
        p = pd.read_csv(arq)
        for _, x in p.iterrows():
            v = via[(N, int(x.participante))]
            linhas.append(dict(N=N, participante=int(x.participante), ganho16=x.ganho16,
                               ganho240=x.ganho_aval, **v,
                               viavel=bool(v["d_min_m"] >= DMIN - TOL_M and v["excesso_raio_m"] <= TOL_M)))
    return pd.DataFrame(linhas)



# Tabelas-síntese

def sintese(ex):
    linhas = []
    for N in TAMANHOS:
        for m in MODELOS:
            lin = dict(N=N, modelo=m)
            for c in ("16/16", "16/240", "64/240"):
                g = ex[(ex.N == N) & (ex.modelo == m) & (ex.cond == c)]
                x, y = g[g.metodo == "ag"], g[g.metodo == "hc"]
                lin[f"ganho_ag_{c}"] = x.ganho.mean()
                lin[f"ganho_hc_{c}"] = y.ganho.mean()
                h, lo, hi = hl(x.aep, y.aep)
                ref = y.aep.mean()
                lin[f"A12_{c}"] = a12(x.aep, y.aep)
                lin[f"HL_pct_{c}"], lin[f"HL_lo_{c}"], lin[f"HL_hi_{c}"] = (100 * h / ref, 100 * lo / ref,
                                                                           100 * hi / ref)
                lin[f"p_{c}"] = stats.mannwhitneyu(x.aep, y.aep, alternative="two-sided").pvalue
                lin["n"] = len(x)
            linhas.append(lin)
    s = pd.DataFrame(linhas)
    s.to_csv("tabelas/V10_sintese_tamanhos.csv", index=False)
    t = []
    for _, r in s.iterrows():
        for met in ("ag", "hc"):
            t.append(" & ".join([str(r.N) if met == "ag" else "", NOMES[r.modelo] if met == "ag" else "",
                                 ROT[met]] + [_tex(r[f"ganho_{met}_{c}"]) for c in ("16/16", "16/240", "64/240")]
                                + ([_tex(r[f"A12_{c}"], 2) for c in ("16/16", "16/240", "64/240")]
                                   if met == "ag" else ["", "", ""])) + r" \\")
        t.append(r"\addlinespace")
    tex = "\n".join([r"\begin{tabular}{lllrrrrrr}", r"\toprule",
                     r" & & & \multicolumn{3}{c}{Ganho médio (\%)} & \multicolumn{3}{c}{$\hat{A}_{12}$ (AG $\times$ subida)} \\",
                     r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
                     r"$N$ & Modelo & Método & 16/16 & 16/240 & 64/240 & 16/16 & 16/240 & 64/240 \\",
                     r"\midrule"] + t[:-1] + [r"\bottomrule", r"\end{tabular}"])
    open("tabelas_tex/tab_V10_sintese.tex", "w", encoding="utf-8").write(tex + "\n")
    return s


def spearman(part):
    linhas = []
    for N in TAMANHOS:
        p = part[part.N == N]
        for conj, q in (("todos", p), ("viáveis", p[p.viavel])):
            rho, pv = stats.spearmanr(q.ganho16, q.ganho240)
            linhas.append(dict(N=N, conjunto=conj, n=len(q), rho=rho, p=pv,
                               ganho16_min=q.ganho16.min(), ganho16_max=q.ganho16.max(),
                               ganho240_min=q.ganho240.min(), ganho240_max=q.ganho240.max(),
                               inviaveis=",".join(map(str, sorted(p[~p.viavel].participante)))))
    s = pd.DataFrame(linhas)
    s.to_csv("tabelas/V10_participantes_spearman.csv", index=False)
    t = [" & ".join([str(r.N) if r.conjunto == "todos" else "", r.conjunto, str(r.n),
                     f"{_tex(r.ganho16_min)} a {_tex(r.ganho16_max)}",
                     f"{_tex(r.ganho240_min)} a {_tex(r.ganho240_max)}", _tex(r.rho, 2), _tex(r.p, 2)]) + r" \\"
         for _, r in s.iterrows()]
    tex = "\n".join([r"\begin{tabular}{llrrrrr}", r"\toprule",
                     r"$N$ & Layouts & $n$ & Ganho, 16 dir. (\%) & Ganho, 240 dir. (\%) & $\rho$ & $p$ \\",
                     r"\midrule"] + t + [r"\bottomrule", r"\end{tabular}"])
    open("tabelas_tex/tab_V10_spearman.tex", "w", encoding="utf-8").write(tex + "\n")
    return s


# Figuras

def _pontos_e_media(ax, xpos, v, cor, rng, marcador="o"):
    v = np.asarray(v, float)
    ax.scatter(xpos + rng.uniform(-0.06, 0.06, len(v)), v, s=5, color=cor, alpha=0.35, lw=0, zorder=2)
    ax.errorbar(xpos, v.mean(), yerr=ic95(v), fmt=marcador, ms=4.5, color=cor, mec="black", mew=0.5,
                ecolor="black", elinewidth=0.9, capsize=2, zorder=3)


def fig_ganho_tamanhos(ex):
    """Linhas: condição (rosa de otimização / rosa de avaliação); colunas: modelo."""
    conds = [("16/16", "Otimizado e avaliado com 16 direções"),
             ("16/240", "Otimizado com 16 direções, avaliado com 240"),
             ("64/240", "Otimizado com 64 direções, avaliado com 240")]
    fig, axs = plt.subplots(3, 2, figsize=(LARGURA, 6.4), sharex=True)
    rng = np.random.default_rng(0)
    for i, (c, tit) in enumerate(conds):
        for j, m in enumerate(MODELOS):
            ax = axs[i, j]
            for k, N in enumerate(TAMANHOS):
                for met, dx in (("ag", -0.17), ("hc", 0.17)):
                    g = ex[(ex.N == N) & (ex.modelo == m) & (ex.cond == c) & (ex.metodo == met)]
                    _pontos_e_media(ax, k + dx, g.ganho, COR[met], rng, "o" if met == "ag" else "s")
            ax.axhline(0, color=CINZA, lw=0.8, ls="--", zorder=1)
            ax.set_xticks(range(len(TAMANHOS)), [f"{N} turbinas" for N in TAMANHOS])
            ax.set_xlim(-0.55, len(TAMANHOS) - 0.45)
            virgula(ax)
            if j == 0:
                ax.set_ylabel("Ganho sobre o\nlayout-base (%)")
        axs[i, 0].text(0.0, 1.03, tit, transform=axs[i, 0].transAxes, fontsize=8, ha="left", va="bottom")
    for i in (1, 2):                    # mesma escala nas duas linhas avaliadas com 240 direções
        lo = min(axs[r, c].get_ylim()[0] for r in (1, 2) for c in (0, 1))
        hi = max(axs[r, c].get_ylim()[1] for r in (1, 2) for c in (0, 1))
        for c in (0, 1):
            axs[i, c].set_ylim(lo, hi)
    for i in range(3):
        for c in range(2):
            letra(axs[i, c], "abcdef"[2 * i + c], dx=-0.2 if c == 0 else -0.12)
    h = [plt.Line2D([], [], marker="o", ls="", color=COR["ag"], mec="black", mew=0.5, label=ROT["ag"]),
         plt.Line2D([], [], marker="s", ls="", color=COR["hc"], mec="black", mew=0.5, label=ROT["hc"]),
         plt.Line2D([], [], color=CINZA, ls="--", lw=0.8, label="Layout-base")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=1.8)
    for j, m in enumerate(MODELOS):          # cabeçalho de cada coluna
        bb = axs[0, j].get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.975, NOMES[m], ha="center", va="center", fontsize=9)
    return fig


def fig_ag_menos_hc(s):
    conds = [("16/16", "16 → 16 dir.", "o", "#8c8c8c"),
             ("16/240", "16 → 240 dir.", "s", "#4d4d4d"),
             ("64/240", "64 → 240 dir.", "D", "#000000")]
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 2.9), sharey=True)
    for ax, m in zip(axs, MODELOS):
        r = s[s.modelo == m].set_index("N")
        for k, N in enumerate(TAMANHOS):
            for i, (c, rot, mk, cor) in enumerate(conds):
                y = k + (i - 1) * 0.22
                h, lo, hi = r.loc[N, f"HL_pct_{c}"], r.loc[N, f"HL_lo_{c}"], r.loc[N, f"HL_hi_{c}"]
                ax.errorbar(h, y, xerr=[[h - lo], [hi - h]], fmt=mk, ms=4.5, color=cor, mfc="white" if i == 0 else cor,
                            ecolor=cor, elinewidth=1, capsize=2, label=rot if (k == 0) else None)
        ax.axvline(0, color=CINZA, lw=0.8, ls="--")
        ax.set_yticks(range(len(TAMANHOS)), [f"{N} turbinas" for N in TAMANHOS])
        ax.set_ylim(len(TAMANHOS) - 0.5, -0.5)
        ax.set_title(NOMES[m], loc="center")
        ax.set_xlabel("AG:  subida de encosta (% do AEP)")
        virgula(ax, "x")
    letra(axs[0], "a", dx=-0.32)
    letra(axs[1], "b", dx=-0.08)
    for ax in axs:
        ax.text(1.0, 1.02, "AG melhor -->", transform=ax.transAxes, fontsize=8, color=CINZA,
                ha="right", va="bottom")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.02),
               title="Direções na otimização --> na avaliação", title_fontsize=8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def fig_rosa_otimizacao():
    d = pd.read_csv("tabelas/item2_execucoes.csv")
    rosas = sorted(d.rosa_otim.unique())
    fig, axs = plt.subplots(2, 2, figsize=(LARGURA, 4.6), sharex=True)
    rng = np.random.default_rng(1)
    for j, m in enumerate(MODELOS):
        for met, dx in (("ag", -0.15), ("hc", 0.15)):
            for k, n in enumerate(rosas):
                g = d[(d.modelo == m) & (d.metodo == met) & (d.rosa_otim == n)]
                _pontos_e_media(axs[0, j], k + dx, g["ganho720_%"], COR[met], rng, "o" if met == "ag" else "s")
            med = [d[(d.modelo == m) & (d.metodo == met) & (d.rosa_otim == n)]["excesso_otim_sobre_720_%"]
                   for n in rosas]
            axs[1, j].plot(np.arange(len(rosas)) + dx, [np.median(v) for v in med], color=COR[met], lw=1,
                           marker="o" if met == "ag" else "s", ms=4, mec="black", mew=0.5, zorder=3)
            for k, v in enumerate(med):
                axs[1, j].scatter(k + dx + rng.uniform(-0.05, 0.05, len(v)), v, s=5,
                                  color=COR[met], alpha=0.35, lw=0, zorder=2)
        axs[0, j].axhline(0, color=CINZA, lw=0.8, ls="--")
        axs[0, j].set_title(NOMES[m], loc="center")
        # escala simétrica-log: alguns valores com 240 direções são ligeiramente negativos
        axs[1, j].set_yscale("symlog", linthresh=1e-3, linscale=0.6)
        axs[1, j].axhline(0, color=CINZA, lw=0.8, ls="--")
        axs[1, j].set_ylim(-4e-3, 40)
        axs[1, j].yaxis.set_major_locator(FixedLocator([0, 1e-3, 1e-2, 1e-1, 1, 10]))
        axs[1, j].yaxis.set_minor_locator(NullLocator())
        axs[1, j].yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}" if idioma.EN else f"{v:g}".replace(".", ",")))
        axs[1, j].set_xticks(range(len(rosas)), [str(n) for n in rosas])
        axs[1, j].set_xlabel("Direções usadas na otimização")
        virgula(axs[0, j])
    axs[0, 0].set_ylabel("Ganho sobre o layout-base\ncom 720 direções (%)")
    axs[1, 0].set_ylabel("AEP de otimização sobre\nAEP com 720 dir. (%)")
    for ax, l in zip(axs.ravel(), "abcd"):
        letra(ax, l, dx=-0.2 if l in "ac" else -0.12)
    h = [plt.Line2D([], [], marker="o", ls="", color=COR["ag"], mec="black", mew=0.5, label=ROT["ag"]),
         plt.Line2D([], [], marker="s", ls="", color=COR["hc"], mec="black", mew=0.5, label=ROT["hc"])]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def fig_participantes(part, sp):
    fig, axs = plt.subplots(1, 3, figsize=(LARGURA, 3.3), sharey=True)
    for ax, N in zip(axs, TAMANHOS):
        p = part[part.N == N]
        for _, x in p.iterrows():
            if x.viavel:
                ax.plot([0, 1], [x.ganho16, x.ganho240], color="#8c8c8c", lw=0.9, marker="o", ms=3, zorder=2)
            else:
                ax.plot([0, 1], [x.ganho16, x.ganho240], color="#8c8c8c", lw=0.9, ls=":", marker="o", ms=3,
                        mfc="white", zorder=2)
        pv = p[p.viavel]                       # destaques só entre os layouts viáveis
        top16 = pv.loc[pv.ganho16.idxmax()]
        top240 = pv.loc[pv.ganho240.idxmax()]
        for x, cor in ((top16, "black"), (top240, "#2a7f62")):
            ax.plot([0, 1], [x.ganho16, x.ganho240], color=cor, lw=1.6, marker="o", ms=3.5, zorder=3,
                    ls="-" if x.viavel else ":")
            ax.text(1.06, x.ganho240, f"P{int(x.participante)}", color=cor, fontsize=7, va="center")
        ax.axhline(0, color=CINZA, lw=0.8, ls="--", zorder=1)
        r = sp[(sp.N == N)].set_index("conjunto")
        ax.text(0.5, -0.22, f"ρ = {_num(r.loc['todos', 'rho'], 2)} (todos, n = {int(r.loc['todos', 'n'])})\n"
                            f"ρ = {_num(r.loc['viáveis', 'rho'], 2)} (viáveis, n = {int(r.loc['viáveis', 'n'])})",
                transform=ax.transAxes, fontsize=8, va="top", ha="center", color=CINZA)
        ax.set_xticks([0, 1], ["16 dir.", "240 dir."])
        ax.set_xlim(-0.2, 1.35)
        ax.set_title(f"{N} turbinas", loc="center")
        virgula(ax)
    axs[0].set_ylabel("Ganho sobre a base (%)")
    for ax, l in zip(axs, "abc"):
        letra(ax, l, dx=-0.25 if l == "a" else -0.1)
    h = [plt.Line2D([], [], color="black", lw=1.6, marker="o", ms=3.5, label="Melhor viável com 16 dir."),
         plt.Line2D([], [], color="#2a7f62", lw=1.6, marker="o", ms=3.5, label="Melhor viável com 240 dir."),
         plt.Line2D([], [], color="#8c8c8c", lw=0.9, ls=":", marker="o", ms=3, mfc="white",
                    label="Viola as restrições")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig


def fig_setores(modelo="jensen_area"):
    """AEP por setor de 22,5 graus (gravado por v4_robustez.py direcoes em
    tabelas/R2_aep_por_setor_<modelo>.csv): layout-base e melhores layouts do AG
    otimizados com 16 e com 64 direções, avaliados com 16 e com 240 direções."""
    arq = f"tabelas/R2_aep_por_setor_{modelo}.csv"
    if not os.path.exists(arq):
        print(f"[setores] {arq} não encontrado; rode antes: python script/v4_robustez.py direcoes")
        return None
    df = pd.read_csv(arq)
    nomes = list(dict.fromkeys(df.layout))
    setores = np.sort(df.setor.unique())
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 2.6), sharey=True)
    larg = 18 / len(nomes)
    for ax, col, tit in [(axs[0], "aep16_GWh", "16 direções"),
                         (axs[1], "aep240_GWh", "240 direções (soma por setor)")]:
        for k, nome in enumerate(nomes):
            v = df[df.layout == nome].set_index("setor").loc[setores, col].values
            ax.bar(setores + (k - (len(nomes) - 1) / 2) * larg, v, larg, label=nome)
        ax.set_title(tit, loc="center")
        ax.set_xticks(setores[::4])
        ax.set_xlabel("direção de onde sopra o vento (°)")
    axs[0].set_ylabel("AEP (GWh)")
    letra(axs[0], "a", dx=-0.18)
    letra(axs[1], "b", dx=-0.08)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def tab_rosa_casos():
    """Tabela da sensibilidade à rosa (como tab_rosa do caso de 36 turbinas)
    para os parques de 16 e 64 turbinas, a partir de casos/nN/tabelas/item1_rosa.csv:
    layout-base, grade regular (melhor rotação para cada modelo) e média dos 30
    layouts do AG otimizados com 16 direções, avaliados com 16 a 240 direções, e o
    ganho sobre o layout-base com 240 direções."""
    nomes_mod = {"jensen_centro": "Jensen (centro)", "jensen_area": "Jensen (área)",
                 "gaussiano": "Gaussiano"}
    for n, grade in ((16, r"Grade $4\times4$"), (64, r"Grade $8\times8$")):
        arq = f"casos/n{n}/tabelas/item1_rosa.csv"
        if not os.path.exists(arq):
            print(f"[rosa] {arq} não encontrado; rode antes: python script/v5_itens.py item1 --n {n}")
            continue
        r = pd.read_csv(arq)
        dirs = sorted(r.n_dir.unique())
        linhas = [r"\begin{tabular}{ll" + "r" * len(dirs) + "r}", r"\toprule",
                  "Modelo & Layout & " + " & ".join(str(d) for d in dirs)
                  + r" & Ganho 240 dir. (\%) \\", r"\midrule"]
        for m in ("jensen_centro", "jensen_area", "gaussiano"):
            x = r[r.modelo == m].set_index("n_dir").loc[dirs]
            b240 = x.loc[240, "base"]
            for k, (col, rot) in enumerate((("base", "Layout-base IEA37"), ("grade", grade),
                                            ("ag", "AG (média)"))):
                g = 100 * (x.loc[240, col] / b240 - 1)
                ini = nomes_mod[m] if k == 0 else ""
                linhas.append(f"{ini} & {rot} & " + " & ".join(_tex(v) for v in x[col])
                              + f" & {_tex(g)} \\\\")
        linhas += [r"\bottomrule", r"\end{tabular}"]
        open(f"tabelas_tex/tab_V11_rosa_n{n}.tex", "w", encoding="utf-8").write("\n".join(linhas) + "\n")
        print(f"tabelas_tex/tab_V11_rosa_n{n}.tex")


def tab_e5_ag_hc():
    """[V11] AG x subida de encosta no E5 (36 turbinas), avaliação com 240 direções:
    medianas, A12 e p de Holm (tabelas/E5_testes_ag_hc.csv) e o deslocamento de
    Hodges-Lehmann com IC de 95% (tabelas/S1_hodges_lehmann.csv)."""
    a1, a2 = "tabelas/E5_testes_ag_hc.csv", "tabelas/S1_hodges_lehmann.csv"
    if not (os.path.exists(a1) and os.path.exists(a2)):
        print("[E5 AG x subida] faltam E5_testes_ag_hc.csv ou S1_hodges_lehmann.csv")
        return
    t, hl = pd.read_csv(a1), pd.read_csv(a2)
    hl = hl[hl.exp.str.startswith("E5")]
    nomes_mod = {"jensen_area": "Jensen (área)", "gaussiano": "Gaussiano"}
    linhas = [r"\begin{tabular}{llrrrrr}", r"\toprule",
              r"Modelo & Rosa na otimização & Mediana AG & Mediana subida & $\hat{A}_{12}$ (AG) & "
              r"$\Delta_{\mathrm{HL}}$ [IC 95\%] & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for _, x in t.iterrows():
        h = hl[(hl.modelo == x.modelo) & (hl.A == f"ag_{x.rosa_otim}dir") & (hl.B == f"hc_{x.rosa_otim}dir")].iloc[0]
        p = r"$< 10^{-4}$" if x.p_holm < 1e-4 else _tex(x.p_holm, 4)
        linhas.append(f"{nomes_mod[x.modelo]} & {x.rosa_otim} dir. & {_tex(x.mediana_ag)} & {_tex(x.mediana_hc)} & "
                      f"{_tex(x.A12_ag_sobre_hc, 2)} & {_tex(h.HL_A_menos_B)} [{_tex(h.IC95_inf)}; {_tex(h.IC95_sup)}] & {p} \\\\")
    linhas += [r"\bottomrule", r"\end{tabular}"]
    open("tabelas_tex/tab_V11_E5_ag_hc.tex", "w", encoding="utf-8").write("\n".join(linhas) + "\n")
    print("tabelas_tex/tab_V11_E5_ag_hc.tex")


def gerar_tudo():
    estilo()
    for p in ("figuras", "tabelas", "tabelas_tex"):
        os.makedirs(p, exist_ok=True)
    ex = carregar_execucoes()
    s = sintese(ex)
    part = carregar_participantes()
    sp = spearman(part)
    figs = {"V10_ganho_tamanhos": fig_ganho_tamanhos(ex), "V10_ag_menos_hc": fig_ag_menos_hc(s),
            "V10_rosa_otimizacao": fig_rosa_otimizacao(), "V10_participantes": fig_participantes(part, sp),
            "V11_setores_jensen_area": fig_setores("jensen_area")}
    for nome, fig in figs.items():
        if fig is None:
            continue
        idioma.traduzir_figura(fig)
        fig.savefig(f"figuras/{nome}.pdf")
        print(f"figuras/{nome}.pdf")
    tab_rosa_casos()
    tab_e5_ag_hc()
    print("tabelas_tex/tab_V10_sintese.tex\ntabelas_tex/tab_V10_spearman.tex")
    print(sp.round(3).to_string(index=False))
    return figs, s, sp, part


if __name__ == "__main__":
    gerar_tudo()
    plt.close("all")
