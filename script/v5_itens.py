import os
import sys
import time
import pickle

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

ORCAMENTO = 10_000
E6_ORCAMENTO = 50_000
SUBDIV_AVAL = 15   # 240 direções
SUBDIV_FORA = 45   # 720 direções (só avaliação, item 2)
MODELOS_CONT = ("gaussiano", "jensen_area")

# Tempo estimado no i7-10750H com 6 processos (estimativa de 10/12/2026, ±50%)
ESTIMATIVA = {
  "item1_16": "≈ 10 a 20 min", "item1_64": "≈ 4 h",
    "item3_16": "≈ 30 min", "item3_64": "≈ 4,5 h",
   "item2_128": "≈ 2 h", "item2_240": "≈ 4 h",
    "item4": "≈ 5 a 10 min", "item5": "segundos",
}

b = r = None    # módulos carregados depois de escolher a pasta e o caso


def _modulos():
    """Importa v4_robustez (e, com ele, v4_baseline) só depois de a pasta e a
    variável IEA37_N estarem definidas. Também é chamada nos processos filhos."""
    global b, r
    if r is None:
        import v4_robustez as _r
        r, b = _r, _r.b
    return b, r


# Execução de uma tarefa (nível de módulo: funciona com multiprocessamento)


class _OrcamentoEsgotado(Exception):
    pass


def slsqp_multistart(semente, modelo="gaussiano", orcamento=ORCAMENTO, direcoes=None, freq=None,
                     maxiter=1000):
    """SLSQP com gradiente por diferenças finitas (2 pontos) e reinícios a partir
    de layouts viáveis aleatórios (disco de Poisson), até esgotar o orçamento de
    avaliações de AEP. Variáveis em diâmetros (x/D); restrições com jacobiano
    analítico (não contam como avaliações de AEP):
        d_ij^2 - (d_min/D)^2 >= 0  e  (R/D)^2 - r_i^2 >= 0.
    Guarda o melhor layout viável entre todos os pontos avaliados."""
    from scipy.optimize import minimize
    b, _ = _modulos()
    direcoes = b.DIRECOES if direcoes is None else direcoes
    freq = b.FREQ if freq is None else freq
    D, N = b.CFG.ROTOR_DIAMETER, b.CFG.N_TURBINAS
    dmin2, R2 = (b.CFG.D_MIN / D) ** 2, (b.CFG.R_FRONTEIRA / D) ** 2
    iu, ju = np.triu_indices(N, 1)
    rng = np.random.default_rng(semente)
    estado = {"n": 0, "melhor": -np.inf, "layout": None}
    historico, reinicios, iteracoes = [], 0, []

    def f(z):
        if estado["n"] >= orcamento:
            raise _OrcamentoEsgotado
        L = z.reshape(N, 2) * D
        aep = b.energia_total(L, modelo, direcoes, freq)
        estado["n"] += 1
        if aep > estado["melhor"] and b.layout_viavel(L):
            estado["melhor"], estado["layout"] = aep, L.copy()
        historico.append(estado["melhor"])
        return -aep / b.AEP_SEM_ESTEIRA

    def g(z):
        p = z.reshape(N, 2)
        dif = p[iu] - p[ju]
        return np.r_[(dif ** 2).sum(1) - dmin2, R2 - (p ** 2).sum(1)]

    def jac_g(z):
        p = z.reshape(N, 2)
        dif = p[iu] - p[ju]
        J = np.zeros((len(iu) + N, 2 * N))
        k = np.arange(len(iu))
        J[k, 2 * iu], J[k, 2 * iu + 1] = 2 * dif[:, 0], 2 * dif[:, 1]
        J[k, 2 * ju], J[k, 2 * ju + 1] = -2 * dif[:, 0], -2 * dif[:, 1]
        m = len(iu) + np.arange(N)
        J[m, 2 * np.arange(N)], J[m, 2 * np.arange(N) + 1] = -2 * p[:, 0], -2 * p[:, 1]
        return J

    t0 = time.time()
    while estado["n"] < orcamento:
        z0 = b.gerar_layout_aleatorio(rng).ravel() / D
        try:
            res = minimize(f, z0, method="SLSQP",
                           constraints=[dict(type="ineq", fun=g, jac=jac_g)],
                           options=dict(maxiter=maxiter, ftol=1e-10))
            iteracoes.append(int(res.nit))
        except _OrcamentoEsgotado:
            iteracoes.append(-1)
            break
        reinicios += 1
    return {"aep": estado["melhor"], "layout": estado["layout"],
            "historico": np.array(historico), "n_aval": estado["n"],
            "reinicios_completos": reinicios, "iteracoes": iteracoes,
            "tempo": time.time() - t0}


def _rodar(spec):
    """spec: dict(arquivo, tipo in {ag, hc, aleat, gr}, semente, modelo, kw)."""
    arquivo = spec["arquivo"]
    if os.path.exists(arquivo):
        return arquivo
    b, _ = _modulos()
    kw = dict(spec.get("kw", {}))
    if "subdiv" in kw:
        d, fr = b.rosa_refinada(kw.pop("subdiv"))
        kw.update(direcoes=d, freq=fr)
    t0 = time.time()
    tipo, s = spec["tipo"], spec["semente"]
    if tipo == "ag":
        res = b.executar_ag_deap(s, spec["modelo"], **kw)
    elif tipo == "hc":
        res = b.subida_encosta(s, spec["modelo"], **kw)
    elif tipo == "aleat":
        res = b.busca_aleatoria(s, **kw)
    elif tipo == "gr":
        res = slsqp_multistart(s, spec["modelo"], **kw)
    else:
        raise ValueError(tipo)
    res["tempo_total"] = time.time() - t0
    tmp = arquivo + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    os.replace(tmp, arquivo)
    return arquivo


def _rodar_lista(specs, n_jobs=1):
    _, r = _modulos()
    from concurrent.futures import as_completed
    pend = [sp for sp in specs if not os.path.exists(sp["arquivo"])]
    print(f"{len(specs) - len(pend)} de {len(specs)} já feitas; {len(pend)} pendentes; "
          f"n_jobs={n_jobs}", flush=True)
    if not pend:
        return
    t0 = time.time()

    def prog(k, arq):
        dec = time.time() - t0
        print(f"{k}/{len(pend)}  {os.path.basename(arq)}  ({dec / 60:.1f} min; "
              f"faltam ~{dec / k * (len(pend) - k) / 60:.0f} min)", flush=True)

    if n_jobs <= 1:
        for k, sp in enumerate(pend, 1):
            prog(k, _rodar(sp))
        return
    with r._pool(n_jobs) as ex:
        fut = [ex.submit(_rodar, sp) for sp in pend]
        for k, fu in enumerate(as_completed(fut), 1):
            prog(k, fu.result())


#
# Estatística
#

def _hl(x, y, nivel=0.95):
    _, r = _modulos()
    return r.hodges_lehmann(np.asarray(x, float), np.asarray(y, float), nivel)


def _mw(x, y):
    from scipy import stats
    return stats.mannwhitneyu(x, y, alternative="two-sided").pvalue


def _comparar(pares, rotulo_a="A", rotulo_b="B"):
    """pares: lista de dicts com chaves de identificação + x, y. Holm sobre a lista."""
    b, _ = _modulos()
    linhas = []
    for p in pares:
        x, y = np.asarray(p.pop("x"), float), np.asarray(p.pop("y"), float)
        hl, lo, hi = _hl(x, y)
        linhas.append(dict(**p, n_a=len(x), n_b=len(y), mediana_a=np.median(x),
                           mediana_b=np.median(y), media_a=x.mean(), media_b=y.mean(),
                           A12=b.a12(x, y), p=_mw(x, y), HL=hl, IC95_inf=lo, IC95_sup=hi))
    df = pd.DataFrame(linhas)
    if not df.empty:
        df["p_holm"] = b.holm(df.p.values)
    return df


def tost(x, y, margens_pct=(0.5, 1.0)):
    """Equivalência de locação entre x e y (TOST com alfa = 5%): equivalentes se o
    IC de 90% de Hodges-Lehmann (Moses) estiver dentro de ±margem; o TOST de Welch
    (médias) é dado como conferência. Margem em % da média conjunta."""
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    ref = np.mean(np.r_[x, y])
    hl, lo, hi = _hl(x, y, 0.90)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    gl = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    dif = x.mean() - y.mean()
    saida = []
    for mp in margens_pct:
        M = ref * mp / 100
        p_tost = max(1 - stats.t.cdf((dif + M) / se, gl), stats.t.cdf((dif - M) / se, gl))
        saida.append(dict(n_a=len(x), n_b=len(y), media_a=x.mean(), media_b=y.mean(),
                          margem_pct=mp, margem_GWh=M, HL=hl, IC90_inf=lo, IC90_sup=hi,
                          equivalente=bool(lo > -M and hi < M), p_tost_welch=p_tost))
    return saida


def _tex_comparacao(df, nome, rotulos):
    """Tabela .tex de comparações: rotulos = lista de (coluna, título)."""
    _, r = _modulos()
    t = pd.DataFrame({tit: df[c].values for c, tit in rotulos})
    t["Média A"] = [r.num(v, 1) for v in df.media_a]
    t["Média B"] = [r.num(v, 1) for v in df.media_b]
    t[r"$\hat{A}_{12}$"] = [r.num(v, 2) for v in df.A12]
    t[r"$\Delta_{\mathrm{HL}}$ [IC 95\%]"] = [f"{r.num(h, 1)} [{r.num(lo, 1)}; {r.num(hi, 1)}]"
                                              for h, lo, hi in zip(df.HL, df.IC95_inf, df.IC95_sup)]
    t[r"$p_{\mathrm{Holm}}$"] = [r.pval(v) for v in df.p_holm]
    r.salvar_tex(t, nome, alinhamento="l" * len(rotulos) + "rrrrr")


def _ganho(v, base):
    return 100 * (np.asarray(v) / base - 1)


#
# Item 5:equivalência AG x subida de encosta
# 

def item5(margens=(0.5, 1.0)):
    b, r = _modulos()
    linhas = []
    e1 = r._carregar("E1__")
    for m in MODELOS_CONT:
        x = e1[e1.config == f"ag_{m}"].aep if not e1.empty else []
        y = e1[e1.config == f"hc_{m}"].aep if not e1.empty else []
        if len(x) > 2 and len(y) > 2:
            for t in tost(x, y, margens):
                linhas.append(dict(comparacao="E1, 16 dir., 10 000 aval. (AEP 16 dir.)", modelo=m, **t))
    e6 = r._carregar("E6__")
    if not e6.empty:
        e6 = e6[e6.config.str.endswith(f"_b{E6_ORCAMENTO}")]
        for m in MODELOS_CONT:
            x = e6[e6.config == f"ag_{m}_b{E6_ORCAMENTO}"].aep
            y = e6[e6.config == f"hc_{m}_b{E6_ORCAMENTO}"].aep
            if len(x) > 2 and len(y) > 2:
                for t in tost(x, y, margens):
                    linhas.append(dict(comparacao="E6, 16 dir., 50 000 aval. (AEP 16 dir.)", modelo=m, **t))
    arq = "tabelas/item3_E6r64_execucoes.csv"
    if os.path.exists(arq):
        d = pd.read_csv(arq)
        for m in MODELOS_CONT:
            x = d[(d.modelo == m) & (d.metodo == "ag")].aep_aval
            y = d[(d.modelo == m) & (d.metodo == "hc")].aep_aval
            if len(x) > 2 and len(y) > 2:
                orc = int(d.orcamento.iloc[0]) if "orcamento" in d else E6_ORCAMENTO
                rot = "64 dir., " + f"{orc:,}".replace(",", " ") + " aval. (AEP 240 dir.)"
                for t in tost(x, y, margens):
                    linhas.append(dict(comparacao=rot, modelo=m, **t))
    df = pd.DataFrame(linhas)
    if df.empty:
        print("[item5] não há resultados do E1 em resultados/")
        return df
    df.to_csv("tabelas/item5_equivalencia.csv", index=False)
    print(df.round(3).to_string(index=False))
    r.salvar_tex(pd.DataFrame({
        "Comparação": df.comparacao, "Modelo": [r.NOMES[m] for m in df.modelo],
        r"$n$": [f"{a}/{c}" for a, c in zip(df.n_a, df.n_b)],
        r"Margem (\%)": [r.num(v, 1) for v in df.margem_pct],
        "Margem (GWh)": [r.num(v, 1) for v in df.margem_GWh],
        r"$\Delta_{\mathrm{HL}}$ [IC 90\%]": [f"{r.num(h, 1)} [{r.num(lo, 1)}; {r.num(hi, 1)}]"
                                              for h, lo, hi in zip(df.HL, df.IC90_inf, df.IC90_sup)],
        "Equivalentes": ["sim" if e else "não" for e in df.equivalente],
        r"$p$ (TOST, Welch)": [r.pval(v) for v in df.p_tost_welch],
    }), "tab_item5_equivalencia", alinhamento="llrrrrlr")
    print("Atenção: as margens precisam ser justificadas no texto (por exemplo, menores que a "
          "diferença entre modelos de esteira na avaliação cruzada).")
    return df


#
# Item 1: parques de 16 e 64 turbinas
#

def specs_item1(sementes):
    b, _ = _modulos()
    sp = []
    for s in sementes:
        for m in b.MODELOS:
            for met in ("ag", "hc"):
                sp.append(dict(arquivo=f"resultados/E1__{met}_{m}__{s}.pkl", tipo=met, semente=s, modelo=m))
        sp.append(dict(arquivo=f"resultados/E1__aleat__{s}.pkl", tipo="aleat", semente=s, modelo=None))
        for m in MODELOS_CONT:
            for met in ("ag", "hc"):
                sp.append(dict(arquivo=f"resultados/E5__{met}_{m}_r64__{s}.pkl", tipo=met, semente=s,
                               modelo=m, kw=dict(subdiv=4)))
    return sp


def analisar_item1():
    b, r = _modulos()
    from scipy import stats
    N = b.CFG.N_TURBINAS
    e1 = b.carregar_resultados("resultados")
    e1 = e1[e1.exp == "E1"]
    if e1.empty:
        print("[item1] sem E1 nesta pasta")
        return
    from iea37_casos import CASOS
    reg = {m: b.layouts_regulares(m) for m in b.MODELOS}
    nome_grade = [k for k in reg["gaussiano"] if k.startswith("Grade")][0]
    tex_grade = nome_grade.replace("Grade ", "Grade $").replace("x", r"\times") + "$"

    #E1: resumo e testes
    linhas, testes = [], []
    for m in b.MODELOS:
        base = b.energia_total(b.LAYOUT_BASE, m)
        for met in ("aleat", "hc", "ag"):
            g = e1[(e1.modelo == m) & (e1.metodo == met)]
            if g.empty:
                continue
            linhas.append(dict(modelo=m, layout={"aleat": "Busca aleatória", "hc": "Subida de encosta",
                                                 "ag": "AG"}[met], n=len(g), media=g.aep.mean(),
                               dp=g.aep.std(), mediana=g.aep.median(), melhor=g.aep.max(),
                               eta=100 * g.aep.mean() / b.AEP_SEM_ESTEIRA,
                               ganho=_ganho(g.aep.mean(), base)))
        for nome, L in [("IEA37 base", b.LAYOUT_BASE), ("Participante 2 (publicado)", b.layout_par2),
                        (nome_grade, reg[m][nome_grade]["layout"]), ("Escalonada", reg[m]["Escalonada"]["layout"])]:
            a = b.energia_total(L, m)
            linhas.append(dict(modelo=m, layout=nome, n=np.nan, media=a, dp=np.nan, mediana=np.nan,
                               melhor=np.nan, eta=100 * a / b.AEP_SEM_ESTEIRA, ganho=_ganho(a, base)))
        grupos = {met: e1[(e1.modelo == m) & (e1.metodo == met)].aep.values for met in ("ag", "hc", "aleat")}
        if all(len(v) > 1 for v in grupos.values()):
            kw = stats.kruskal(*grupos.values())
            print(f"N={N} {r.NOMES[m]}: Kruskal-Wallis H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")
            t = _comparar([dict(modelo=m, A=a, B=c, x=grupos[a], y=grupos[c])
                           for a, c in [("ag", "hc"), ("ag", "aleat"), ("hc", "aleat")]])
            t["kw_H"], t["kw_p"] = kw.statistic, kw.pvalue
            testes.append(t)
    res = pd.DataFrame(linhas)
    res.to_csv("tabelas/item1_E1_resumo.csv", index=False)
    print(res.round(2).to_string(index=False))
    r.salvar_tex(pd.DataFrame({
        "Modelo": [r.NOMES[m] for m in res.modelo],
        "Método/layout": [l.replace(nome_grade, tex_grade) for l in res.layout],
        "Média": [r.num(v, 2) for v in res.media], "DP": [r.num(v, 2) for v in res.dp],
        "Melhor": [r.num(v, 2) for v in res.melhor], r"$\eta$ (\%)": [r.num(v, 2) for v in res.eta],
        r"Ganho (\%)": [r.num(v, 2) for v in res.ganho]}), "tab_item1_E1", alinhamento="llrrrrr")
    if testes:
        t = pd.concat(testes, ignore_index=True)
        t.to_csv("tabelas/item1_E1_testes.csv", index=False)
        print(t.round(4).to_string(index=False))
        t["A"] = t.A.map({"ag": "AG", "hc": "Subida", "aleat": "Aleatória"})
        t["B"] = t.B.map({"ag": "AG", "hc": "Subida", "aleat": "Aleatória"})
        t["Mod"] = t.modelo.map(r.NOMES)
        _tex_comparacao(t, "tab_item1_E1_testes", [("Mod", "Modelo"), ("A", "A"), ("B", "B")])
        tt = []
        for m in MODELOS_CONT:
            x, y = e1[(e1.modelo == m) & (e1.metodo == "ag")].aep, e1[(e1.modelo == m) & (e1.metodo == "hc")].aep
            if len(x) > 2 and len(y) > 2:
                tt += [dict(modelo=m, **d) for d in tost(x, y)]
        if tt:
            pd.DataFrame(tt).to_csv("tabelas/item1_equivalencia_E1.csv", index=False)
            print(pd.DataFrame(tt).round(3).to_string(index=False))

    #E4: avaliação cruzada dos layouts do AG
    cruz = []
    for mo in b.MODELOS:
        g = e1[(e1.modelo == mo) & (e1.metodo == "ag")]
        if g.empty:
            continue
        cruz.append(dict(layout=f"AG otimizado com {r.NOMES[mo]}",
                         **{ma: np.mean([b.energia_total(L, ma) for L in g.layout]) for ma in b.MODELOS}))
    cruz.append(dict(layout="IEA37 base", **{ma: b.energia_total(b.LAYOUT_BASE, ma) for ma in b.MODELOS}))
    cruz.append(dict(layout=nome_grade, **{ma: reg[ma][nome_grade]["aep"] for ma in b.MODELOS}))
    cruz = pd.DataFrame(cruz)
    cruz.to_csv("tabelas/item1_E4_cruzada.csv", index=False)
    print(cruz.round(2).to_string(index=False))
    r.salvar_tex(pd.DataFrame({"Layout": [l.replace(nome_grade, tex_grade) for l in cruz.layout],
                               **{r.NOMES[ma]: [r.num(v, 2) for v in cruz[ma]] for ma in b.MODELOS}}),
                 "tab_item1_E4")

    #refinamento da rosa (layouts fixos)
    rosa = []
    for sub in (1, 2, 4, 8, SUBDIV_AVAL):
        d, fr = b.rosa_refinada(sub) if sub > 1 else (b.DIRECOES, b.FREQ)
        for m in b.MODELOS:
            lin = dict(modelo=m, n_dir=len(d), base=b.energia_total(b.LAYOUT_BASE, m, d, fr),
                       grade=b.energia_total(reg[m][nome_grade]["layout"], m, d, fr))
            for met in ("ag", "hc"):
                g = e1[(e1.modelo == m) & (e1.metodo == met)]
                lin[met] = np.mean([b.energia_total(L, m, d, fr) for L in g.layout]) if len(g) else np.nan
            rosa.append(lin)
    rosa = pd.DataFrame(rosa)
    rosa.to_csv("tabelas/item1_rosa.csv", index=False)
    print(rosa.pivot_table(index="modelo", columns="n_dir", values=["base", "grade", "ag", "hc"]).round(1).T)

    #12 layouts publicados (modelo gaussiano)
    d_av, f_av = b.rosa_refinada(SUBDIV_AVAL)
    b16, bav = b.energia_total(b.LAYOUT_BASE, "gaussiano"), b.energia_total(b.LAYOUT_BASE, "gaussiano", d_av, f_av)
    part = []
    for k, p in CASOS[N]["participantes"].items():
        L = p["layout"]
        a16, aav = b.energia_total(L, "gaussiano"), b.energia_total(L, "gaussiano", d_av, f_av)
        v_esp, v_fr = b.violacoes_adimensionais(L)
        part.append(dict(participante=k, aep_publicado=p["aep_publicado_mwh"] / 1e3, aep16=a16,
                         ganho16=_ganho(a16, b16), aep_aval=aav, ganho_aval=_ganho(aav, bav),
                         erro_rel_publicado=a16 / (p["aep_publicado_mwh"] / 1e3) - 1,
                         violacao_max_m=b.CFG.ROTOR_DIAMETER * np.sqrt(max(v_esp, v_fr)),
                         viavel=b.layout_viavel(L, tol=1e-6)))
    part = pd.DataFrame(part).sort_values("aep16", ascending=False)
    rho, pr = stats.spearmanr(part.aep16, part.aep_aval)
    part.to_csv("tabelas/item1_participantes.csv", index=False)
    print(part.round(3).to_string(index=False))
    print(f"N={N}: Spearman 16 x 240 dir.: rho = {rho:.2f}, p = {pr:.2f}, n = {len(part)}; "
          f"maior erro contra o publicado = {part.erro_rel_publicado.abs().max():.1e}; "
          f"layouts com violação > 1e-6: {list(part[~part.viavel].participante)}")
    tab = pd.DataFrame({"Participante": part.participante.astype(str).values,
                        "AEP, 16 dir.": [r.num(v, 1) for v in part.aep16],
                        r"Ganho 16 dir. (\%)": [r.num(v, 1) for v in part.ganho16],
                        "AEP, 240 dir.": [r.num(v, 1) for v in part.aep_aval],
                        r"Ganho 240 dir. (\%)": [r.num(v, 1) for v in part.ganho_aval]})
    tab.loc[len(tab)] = ["Layout-base", r.num(b16, 1), "--", r.num(bav, 1), "--"]
    r.salvar_tex(tab, "tab_item1_participantes", alinhamento="lrrrr")
    with open("tabelas/item1_spearman.txt", "w") as fh:
        fh.write(f"rho = {rho:.4f}\np = {pr:.4f}\nn = {len(part)}\n")

    # --- E5 (64 direções), com a mesma análise do caso de 36 turbinas
    if any(n.startswith("E5__") for n in os.listdir("resultados")):
        r.analisar_e5()


#
# Item 3:orçamento (E6 com 30 sementes; E6 com 64 direções)
#

def specs_item3(parte, sementes, orc):
    sp = []
    for s in sementes:
        for m in MODELOS_CONT:
            for met in ("ag", "hc"):
                if parte == "16":
                    sp.append(dict(arquivo=f"resultados/E6__{met}_{m}_b{orc}__{s}.pkl", tipo=met,
                                   semente=s, modelo=m, kw=dict(orcamento=orc)))
                else:
                    sp.append(dict(arquivo=f"resultados/E6r64__{met}_{m}_b{orc}__{s}.pkl", tipo=met,
                                   semente=s, modelo=m, kw=dict(orcamento=orc, subdiv=4)))
    return sp


def analisar_item3_64(orc, marcos=(10_000, 20_000, 50_000)):
    b, r = _modulos()
    df = r._carregar("E6r64__")
    if df.empty:
        print("[item3] sem resultados E6r64 em resultados/")
        return
    df = df[df.config.str.endswith(f"_b{orc}")]
    d64, f64 = b.rosa_refinada(4)
    d_av, f_av = b.rosa_refinada(SUBDIV_AVAL)
    marcos = sorted({k for k in marcos if k < orc} | {orc})
    linhas = []
    for _, x in df.iterrows():
        met, resto = x.config.split("_", 1)
        m = resto.rsplit("_b", 1)[0]
        f = b.curva_ag if met == "ag" else b.curva_hc
        curva = f(x.historico, np.array(marcos))
        linhas.append(dict(modelo=m, metodo=met, semente=x.semente, orcamento=orc, aep64=x.aep,
                           aep_aval=b.energia_total(x.layout, m, d_av, f_av),
                           base_aval=b.energia_total(b.LAYOUT_BASE, m, d_av, f_av),
                           **{f"aep64_{k}": v for k, v in zip(marcos, curva)}))
    d = pd.DataFrame(linhas)
    d["ganho_aval_%"] = _ganho(d.aep_aval, d.base_aval)
    d.to_csv("tabelas/item3_E6r64_execucoes.csv", index=False)
    marc = d.groupby(["modelo", "metodo"])[[f"aep64_{k}" for k in marcos] + ["aep_aval", "ganho_aval_%"]].median()
    marc.to_csv("tabelas/item3_E6r64_medianas.csv")
    print(marc.round(2).to_string())
    t = _comparar([dict(modelo=m, x=d[(d.modelo == m) & (d.metodo == "ag")].aep_aval,
                        y=d[(d.modelo == m) & (d.metodo == "hc")].aep_aval) for m in MODELOS_CONT
                   if len(d[(d.modelo == m)]) > 0])
    t.to_csv("tabelas/item3_E6r64_testes.csv", index=False)
    print(t.round(4).to_string(index=False))
    t["Mod"] = t.modelo.map(r.NOMES)
    _tex_comparacao(t, "tab_item3_E6r64_testes", [("Mod", "Modelo")])
    b.figura_convergencia(df, orc, "item3_E6r64_convergencia", MODELOS_CONT)

    # Conferência: até 10 000 avaliações, a trajetória deve ser a do E5 (mesma semente)
    e5 = r._carregar("E5__")
    chk = []
    for _, x in df.iterrows():
        met, resto = x.config.split("_", 1)
        m = resto.rsplit("_b", 1)[0]
        y = e5[(e5.config == f"{met}_{m}_r64") & (e5.semente == x.semente)] if not e5.empty else e5
        if y.empty:
            continue
        y = y.iloc[0]
        n = len(y.historico)
        a = x.historico["melhor_aep_viavel"].iloc[n - 1] if met == "ag" else x.historico[n - 1]
        chk.append(dict(config=x.config, semente=x.semente, aep_e5=y.aep, aep_item3=a, dif=a - y.aep))
    if chk:
        chk = pd.DataFrame(chk)
        chk.to_csv("tabelas/item3_checagem_E5.csv", index=False)
        print(f"Checagem item 3 x E5: {len(chk)} pares; maior |diferença| = {chk.dif.abs().max():.3g} GWh "
              f"({'OK' if chk.dif.abs().max() < 1e-9 else 'ATENÇÃO'})")


#
# Item 2: rosa mais fina na otimização

def specs_item2(rosas, sementes, orc):
    sp = []
    for n in rosas:
        sub = n // 16
        suf = "" if orc == ORCAMENTO else f"_b{orc}"
        for s in sementes:
            for m in MODELOS_CONT:
                for met in ("ag", "hc"):
                    sp.append(dict(arquivo=f"resultados/E5__{met}_{m}_r{n}{suf}__{s}.pkl", tipo=met,
                                   semente=s, modelo=m, kw=dict(subdiv=sub, orcamento=orc)))
    return sp


def analisar_item2(orc):
    b, r = _modulos()
    e1, e5 = r._carregar("E1__"), r._carregar("E5__")
    suf = "" if orc == ORCAMENTO else f"_b{orc}"
    d_av, f_av = b.rosa_refinada(SUBDIV_AVAL)
    d_fo, f_fo = b.rosa_refinada(SUBDIV_FORA)
    linhas = []
    for m in MODELOS_CONT:
        base_av = b.energia_total(b.LAYOUT_BASE, m, d_av, f_av)
        base_fo = b.energia_total(b.LAYOUT_BASE, m, d_fo, f_fo)
        for met in ("ag", "hc"):
            fontes = [(16, e1, f"{met}_{m}")] + [(n, e5, f"{met}_{m}_r{n}" + ("" if n == 64 else suf))
                                                for n in (64, 128, 240)]
            for n, df, cfg in fontes:
                g = df[df.config == cfg] if not df.empty else df
                if g.empty:
                    continue
                d_ot, f_ot = b.rosa_refinada(n // 16) if n > 16 else (b.DIRECOES, b.FREQ)
                for _, x in g.iterrows():
                    L = x.layout
                    linhas.append(dict(modelo=m, metodo=met, rosa_otim=n, semente=x.semente,
                                       aep_otim=b.energia_total(L, m, d_ot, f_ot),
                                       aep240=b.energia_total(L, m, d_av, f_av),
                                       aep720=b.energia_total(L, m, d_fo, f_fo),
                                       base240=base_av, base720=base_fo))
    d = pd.DataFrame(linhas)
    if d.empty:
        print("[item2] nada para analisar")
        return
    d["ganho240_%"] = _ganho(d.aep240, d.base240)
    d["ganho720_%"] = _ganho(d.aep720, d.base720)
    d["excesso_otim_sobre_720_%"] = 100 * (d.aep_otim / d.aep720 - 1)
    d.to_csv("tabelas/item2_execucoes.csv", index=False)
    res = d.groupby(["modelo", "metodo", "rosa_otim"]).agg(
        n=("semente", "size"), aep720_media=("aep720", "mean"), aep720_dp=("aep720", "std"),
        ganho240=("ganho240_%", "mean"), ganho720=("ganho720_%", "mean"),
        excesso=("excesso_otim_sobre_720_%", "mean")).reset_index()
    res.to_csv("tabelas/item2_resumo.csv", index=False)
    print(res.round(3).to_string(index=False))
    r.salvar_tex(pd.DataFrame({
        "Modelo": [r.NOMES[m] for m in res.modelo], "Método": [r.METODOS[k] for k in res.metodo],
        "Rosa na otimização": [f"{n} dir." for n in res.rosa_otim], r"$n$": res.n.astype(str),
        "AEP, 720 dir.": [r.num(v, 1) for v in res.aep720_media],
        r"Ganho 240 dir. (\%)": [r.num(v, 2) for v in res.ganho240],
        r"Ganho 720 dir. (\%)": [r.num(v, 2) for v in res.ganho720],
        r"AEP otim./720 $-1$ (\%)": [r.num(v, 2) for v in res.excesso]}),
        "tab_item2_resumo", alinhamento="lllrrrrr")
    # Rosas consecutivas (avaliação com 720 dir.) e AG x subida em cada rosa
    pares_r, pares_m = [], []
    for m in MODELOS_CONT:
        for met in ("ag", "hc"):
            ns = sorted(d[(d.modelo == m) & (d.metodo == met)].rosa_otim.unique())
            for a, c in zip(ns[1:], ns[:-1]):
                pares_r.append(dict(modelo=m, metodo=met, rosa_a=a, rosa_b=c,
                                    x=d[(d.modelo == m) & (d.metodo == met) & (d.rosa_otim == a)].aep720,
                                    y=d[(d.modelo == m) & (d.metodo == met) & (d.rosa_otim == c)].aep720))
        for n in sorted(d[d.modelo == m].rosa_otim.unique()):
            x = d[(d.modelo == m) & (d.metodo == "ag") & (d.rosa_otim == n)].aep720
            y = d[(d.modelo == m) & (d.metodo == "hc") & (d.rosa_otim == n)].aep720
            if len(x) > 1 and len(y) > 1:
                pares_m.append(dict(modelo=m, rosa_otim=n, x=x, y=y))
    for pares, nome, rot in [(pares_r, "item2_testes_rosas",
                              [("Mod", "Modelo"), ("Met", "Método"), ("Comp", "Rosas (A x B)")]),
                             (pares_m, "item2_testes_ag_hc", [("Mod", "Modelo"), ("Comp", "Rosa")])]:
        pares = [p for p in pares if len(p["x"]) > 1 and len(p["y"]) > 1]
        if not pares:
            continue
        t = pd.concat([_comparar([p for p in pares if p["modelo"] == m]) for m in MODELOS_CONT
                       if any(p["modelo"] == m for p in pares)], ignore_index=True)
        t.to_csv(f"tabelas/{nome}.csv", index=False)
        print(t.round(4).to_string(index=False))
        t["Mod"] = t.modelo.map(r.NOMES)
        if "metodo" in t:
            t["Met"] = t.metodo.map(r.METODOS)
            t["Comp"] = [f"{a} x {c}" for a, c in zip(t.rosa_a, t.rosa_b)]
        else:
            t["Comp"] = [f"{n} dir." for n in t.rosa_otim]
        _tex_comparacao(t, f"tab_{nome}", rot)


#
# Item 4:SLSQP (gradiente) como referência

def specs_item4(sementes, orc, modelos=("gaussiano",), rosas=(16, 64)):
    suf = "" if orc == ORCAMENTO else f"_b{orc}"
    return [dict(arquivo=f"resultados/GR__gr_{m}_r{n}{suf}__{s}.pkl", tipo="gr", semente=s, modelo=m,
                 kw=dict(subdiv=n // 16, orcamento=orc))
            for s in sementes for m in modelos for n in rosas]


def analisar_item4(orc, modelos=("gaussiano",)):
    b, r = _modulos()
    gr, e1, e5 = r._carregar("GR__"), r._carregar("E1__"), r._carregar("E5__")
    if gr.empty:
        print("[item4] sem resultados GR em resultados/")
        return
    suf = "" if orc == ORCAMENTO else f"_b{orc}"
    d_av, f_av = b.rosa_refinada(SUBDIV_AVAL)
    linhas = []
    for m in modelos:
        base16, base_av = b.energia_total(b.LAYOUT_BASE, m), b.energia_total(b.LAYOUT_BASE, m, d_av, f_av)
        for n in (16, 64):
            fontes = [("gr", gr, f"gr_{m}_r{n}{suf}"),
                      ("ag", e1 if n == 16 else e5, f"ag_{m}" if n == 16 else f"ag_{m}_r64"),
                      ("hc", e1 if n == 16 else e5, f"hc_{m}" if n == 16 else f"hc_{m}_r64")]
            for met, df, cfg in fontes:
                g = df[df.config == cfg] if not df.empty else df
                for _, x in g.iterrows():
                    if x.layout is None:
                        continue
                    linhas.append(dict(modelo=m, metodo=met, rosa_otim=n, semente=x.semente,
                                       aep16=b.energia_total(x.layout, m),
                                       aep240=b.energia_total(x.layout, m, d_av, f_av),
                                       ganho16=_ganho(b.energia_total(x.layout, m), base16),
                                       ganho240=_ganho(b.energia_total(x.layout, m, d_av, f_av), base_av),
                                       reinicios=x.get("reinicios_completos", np.nan),
                                       n_aval=x.get("n_aval", np.nan)))
    d = pd.DataFrame(linhas)
    d.to_csv("tabelas/item4_execucoes.csv", index=False)
    res = d.groupby(["modelo", "rosa_otim", "metodo"]).agg(
        n=("semente", "size"), aep16=("aep16", "mean"), aep240=("aep240", "mean"),
        dp240=("aep240", "std"), melhor240=("aep240", "max"), ganho16=("ganho16", "mean"),
        ganho240=("ganho240", "mean"), reinicios=("reinicios", "mean")).reset_index()
    res.to_csv("tabelas/item4_resumo.csv", index=False)
    print(res.round(3).to_string(index=False))
    nomes = {"gr": "SLSQP (gradiente)", "ag": "AG", "hc": "Subida de encosta"}
    r.salvar_tex(pd.DataFrame({
        "Modelo": [r.NOMES[m] for m in res.modelo], "Rosa na otimização": [f"{n} dir." for n in res.rosa_otim],
        "Método": [nomes[k] for k in res.metodo], r"$n$": res.n.astype(str),
        "AEP, 16 dir.": [r.num(v, 1) for v in res.aep16], "AEP, 240 dir.": [r.num(v, 1) for v in res.aep240],
        "DP (240)": [r.num(v, 1) for v in res.dp240],
        r"Ganho 240 dir. (\%)": [r.num(v, 2) for v in res.ganho240]}),
        "tab_item4_resumo", alinhamento="lllrrrrr")
    pares = []
    for m in modelos:
        for n in (16, 64):
            for outro in ("ag", "hc"):
                x = d[(d.modelo == m) & (d.rosa_otim == n) & (d.metodo == "gr")]
                y = d[(d.modelo == m) & (d.rosa_otim == n) & (d.metodo == outro)]
                col = "aep16" if n == 16 else "aep240"
                for aval in ((col, "aep240") if n == 16 else (col,)):
                    if len(x) > 1 and len(y) > 1:
                        pares.append(dict(modelo=m, rosa_otim=n, B=outro, avaliacao=aval,
                                          x=x[aval], y=y[aval]))
    if pares:
        t = _comparar(pares)
        t.to_csv("tabelas/item4_testes.csv", index=False)
        print(t.round(4).to_string(index=False))
        t["Mod"] = t.modelo.map(r.NOMES)
        t["Rosa"] = [f"{n} dir." for n in t.rosa_otim]
        t["Bn"] = t.B.map(nomes)
        t["Av"] = t.avaliacao.map({"aep16": "16 dir.", "aep240": "240 dir."})
        _tex_comparacao(t, "tab_item4_testes", [("Mod", "Modelo"), ("Rosa", "Otimização"),
                                                ("Bn", "B (A = SLSQP)"), ("Av", "Avaliação")])


# Linha de comando

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Itens de robustez do manuscrito V9 (um de cada vez).")
    sub = ap.add_subparsers(dest="item", required=True)
    p5 = sub.add_parser("item5", help="equivalência (TOST) AG x subida de encosta; segundos")
    p5.add_argument("--margens", type=float, nargs="+", default=[0.5, 1.0], help="margens em %% do AEP")
    p1 = sub.add_parser("item1", help="parques de 16 ou 64 turbinas (pasta casos/nN)")
    p1.add_argument("--n", type=int, choices=(16, 64), required=True)
    p3 = sub.add_parser("item3", help="orçamento: E6 com 30 sementes (16) ou com 64 direções (64)")
    p3.add_argument("--parte", choices=("16", "64"), required=True)
    p2 = sub.add_parser("item2", help="E5 otimizando com 128 e/ou 240 direções")
    p2.add_argument("--rosas", type=int, nargs="+", choices=(128, 240), default=[128])
    p4 = sub.add_parser("item4", help="SLSQP (gradiente) com o modelo gaussiano, 16 e 64 direções")
    for p in (p1, p3, p2, p4):
        p.add_argument("--n-jobs", type=int, default=1)
        p.add_argument("--sementes", type=int, default=30)
        p.add_argument("--so-analisar", action="store_true")
        p.add_argument("--orcamento", type=int, default=None,
                       help="só para teste rápido (padrão: 10 000; item 3: 50 000)")
    a = ap.parse_args(argv)

    # Caso de 16/64 turbinas: variável de ambiente e pasta própria ANTES de importar
    if a.item == "item1":
        os.environ["IEA37_N"] = str(a.n)
        pasta = os.path.join("casos", f"n{a.n}")
        os.makedirs(pasta, exist_ok=True)
        os.chdir(pasta)
        print(f"[item1] parque de {a.n} turbinas; resultados em {os.getcwd()}")
    b, r = _modulos()
    if a.item == "item1" and b.CFG.N_TURBINAS != a.n:
        raise RuntimeError("v4_baseline foi importado antes de IEA37_N ser definido")
    sem = range(getattr(a, "sementes", 30))
    chave = {"item1": f"item1_{getattr(a, 'n', '')}", "item3": f"item3_{getattr(a, 'parte', '')}",
             "item2": "item2_" + "_".join(map(str, getattr(a, "rosas", []))), "item4": "item4",
             "item5": "item5"}[a.item]
    est = ESTIMATIVA.get(chave, " + ".join(ESTIMATIVA.get(f"item2_{n}", "?") for n in getattr(a, "rosas", [])))
    print(f"== {a.item}: tempo estimado com 6 processos e 30 sementes: {est} ==", flush=True)
    b.registrar_ambiente(f"tabelas/ambiente_{chave}.txt", verbose=False)
    t0 = time.time()

    if a.item == "item5":
        item5(tuple(a.margens))
    elif a.item == "item1":
        if a.orcamento not in (None, ORCAMENTO):
            raise SystemExit("item1 usa o orçamento padrão (10 000), para comparar com o caso de 36 turbinas")
        if not a.so_analisar:
            _rodar_lista(specs_item1(sem), a.n_jobs)
        analisar_item1()
    elif a.item == "item3":
        orc = a.orcamento or E6_ORCAMENTO
        if not a.so_analisar:
            _rodar_lista(specs_item3(a.parte, sem, orc), a.n_jobs)
        if a.parte == "16":
            r.E6_ORCAMENTO = orc
            r.analisar_e6()
        else:
            analisar_item3_64(orc)
    elif a.item == "item2":
        orc = a.orcamento or ORCAMENTO
        if not a.so_analisar:
            _rodar_lista(specs_item2(a.rosas, sem, orc), a.n_jobs)
        analisar_item2(orc)
    elif a.item == "item4":
        orc = a.orcamento or ORCAMENTO
        if not a.so_analisar:
            _rodar_lista(specs_item4(sem, orc), a.n_jobs)
        analisar_item4(orc)
    print(f"Concluído em {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
