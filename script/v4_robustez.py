import os
import time
import pickle

import sys

import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules:      # em script, só grava as figuras
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from concurrent.futures import ProcessPoolExecutor, as_completed

import v4_baseline as b

os.makedirs("resultados", exist_ok=True)
os.makedirs("tabelas", exist_ok=True)
os.makedirs("figuras", exist_ok=True)
os.makedirs("tabelas_tex", exist_ok=True)

NOMES = {"jensen_centro": "Jensen (centro)", "jensen_area": "Jensen (área)",
         "gaussiano": "Gaussiano"}
METODOS = {"ag": "AG", "hc": "Subida de encosta"}

# Parâmetros dos novos experimentos (alterar aqui, não no meio do código)
E5_SUBDIV_OTIM = 4            # 16 x 4 = 64 direções na otimização
E5_SUBDIV_AVAL = 15           # 16 x 15 = 240 direções na avaliação
E5_MODELOS = ("gaussiano", "jensen_area")
E5_SEMENTES = range(30)
E6_ORCAMENTO = 50_000
E6_MODELOS = ("gaussiano", "jensen_area")
E6_SEMENTES = range(10)


# Utilidades


def num(x, casas=2):
    """Número com vírgula decimal; negativos em modo matemático (sinal de menos)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    txt = f"{abs(x):.{casas}f}"
    if x < 0 and float(txt) != 0:
        return "$-" + txt.replace(".", "{,}") + "$"
    return txt.replace(".", ",")


def sci(x, casas=1):
    """Notação científica com vírgula decimal: $1{,}0 \\times 10^{-15}$; zero vira 0."""
    if x == 0:
        return "0"
    m, e = f"{x:.{casas}e}".split("e")
    return f"${m.replace('.', '{,}')} \\times 10^{{{int(e)}}}$"


def pval(p):
    return r"$< 10^{-4}$" if p < 1e-4 else num(p, 4)


def salvar_tex(df, nome, alinhamento=None):
    """Mesmo formato das tabelas do script principal (booktabs, só o tabular)."""
    alinhamento = alinhamento or "l" + "r" * (df.shape[1] - 1)
    linhas = [r"\begin{tabular}{" + alinhamento + "}", r"\toprule",
              " & ".join(df.columns) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        linhas.append(" & ".join(str(v) for v in row.values) + r" \\")
    linhas += [r"\bottomrule", r"\end{tabular}"]
    with open(f"tabelas_tex/{nome}.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print(f"tabelas_tex/{nome}.tex")


def _carregar(padrao_inicio):
    linhas = []
    for nome in sorted(os.listdir("resultados")):
        if not nome.startswith(padrao_inicio) or not nome.endswith(".pkl"):
            continue
        exp, config, semente = nome[:-4].split("__")
        with open(os.path.join("resultados", nome), "rb") as f:
            r = pickle.load(f)
        linhas.append(dict(exp=exp, config=config, semente=int(semente), **r))
    return pd.DataFrame(linhas)


def _a12(x, y):
    return b.a12(np.asarray(x), np.asarray(y))



# V1:validação independente dos modelos de Jensen (PyWake)


def validar_jensen_pywake(layout=None, salvar=True, verbose=True):
    """Compara, direção a direção, o AEP do layout-base calculado com o código
    do estudo e com o PyWake, para os três modelos.

    Configuração do PyWake equivalente à formulação do manuscrito:
      - NOJDeficit(k=0,04) com ct2a = momento 1D, isto é, 2a = 1 - sqrt(1 - C_T)
        (o padrão do PyWake 2.6 é a correlação de Madsen, que daria outro déficit);
      - sobreposição de áreas: rotorAvgModel = AreaOverlapAvgModel();
      - critério de centro:    rotorAvgModel = RotorCenter();
      - superposição SquaredSum com déficits referidos à velocidade livre;
      - mesma curva de potência (Eq. 10) e C_T = 8/9 constante;
      - controle: IEA37SimpleBastankhahGaussian para o modelo gaussiano.
    """
    from py_wake.site import UniformSite
    from py_wake.wind_turbines import WindTurbine
    from py_wake.wind_turbines.power_ct_functions import PowerCtFunction
    from py_wake.deficit_models import NOJDeficit
    from py_wake.deficit_models.utils import ct2a_mom1d
    from py_wake.deficit_models.gaussian import IEA37SimpleBastankhahGaussian
    from py_wake.rotor_avg_models import AreaOverlapAvgModel, RotorCenter
    from py_wake.superposition_models import SquaredSum
    from py_wake.wind_farm_models import PropagateDownwind

    import warnings
    # O PyWake avisa que IEA37SimpleBastankhahGaussian, com seus parâmetros padrão,
    # não reproduz o caso da literatura. Aqui ele recebe a mesma turbina, rosa e C_T
    # do estudo, e a comparação direção a direção é o próprio teste dessa equivalência.
    warnings.filterwarnings("ignore", message="The IEA37SimpleBastankhahGaussian model")
    layout = b.LAYOUT_BASE if layout is None else layout
    x, y = layout[:, 0], layout[:, 1]

    def curva(ws, run_only=0, **kwargs):
        ws = np.asarray(ws, dtype=float)
        if run_only == 0:
            return b.potencia(ws)                       # W
        return np.full_like(ws, b.CFG.CT)               # C_T constante

    turbina = WindTurbine(name="IEA37 3.35MW", diameter=b.CFG.ROTOR_DIAMETER,
                          hub_height=110.0,
                          powerCtFunction=PowerCtFunction(["ws"], curva, "w",
                                                          additional_models=[]))
    sitio = UniformSite(p_wd=b.FREQ, ti=0.075, ws=b.CFG.VEL_VENTO_LIVRE)

    modelos_pw = {
        "jensen_area": PropagateDownwind(sitio, turbina,
            NOJDeficit(k=b.CFG.WAKE_DECAY, ct2a=ct2a_mom1d, rotorAvgModel=AreaOverlapAvgModel()),
            superpositionModel=SquaredSum()),
        "jensen_centro": PropagateDownwind(sitio, turbina,
            NOJDeficit(k=b.CFG.WAKE_DECAY, ct2a=ct2a_mom1d, rotorAvgModel=RotorCenter()),
            superpositionModel=SquaredSum()),
        "gaussiano": IEA37SimpleBastankhahGaussian(sitio, turbina),
    }

    linhas = []
    for m, wfm in modelos_pw.items():
        sim = wfm(x, y, wd=b.DIRECOES, ws=[b.CFG.VEL_VENTO_LIVRE])
        pot = sim.Power.values[:, :, 0]                  # (turbina, direção) em W
        aep_pw = 8760 / 1e6 * b.FREQ * pot.sum(0)          # MWh por direção
        aep_est = np.asarray(b.aep_por_direcao(layout, m))  # MWh por direção (código do estudo)
        for d, f, a1, a2 in zip(b.DIRECOES, b.FREQ, aep_est, aep_pw):
            linhas.append(dict(modelo=m, direcao=d, frequencia=f,
                               AEP_estudo_MWh=a1, AEP_pywake_MWh=a2,
                               erro_rel=(a1 - a2) / a2 if a2 else np.nan))

    df = pd.DataFrame(linhas)
    resumo = df.groupby("modelo").agg(AEP_estudo_MWh=("AEP_estudo_MWh", "sum"),
                                      AEP_pywake_MWh=("AEP_pywake_MWh", "sum"),
                                      erro_max_direcao=("erro_rel", lambda e: np.nanmax(np.abs(e))))
    resumo["erro_rel_total"] = resumo.AEP_estudo_MWh / resumo.AEP_pywake_MWh - 1
    if verbose:
        print(resumo.to_string())

    if salvar:
        df.to_csv("tabelas/V1_validacao_pywake_direcoes.csv", index=False)
        resumo.to_csv("tabelas/V1_validacao_pywake.csv")
        salvar_tex(pd.DataFrame({
            "Modelo": [NOMES[m] for m in resumo.index],
            "AEP, este estudo (MWh)": [num(v, 2) for v in resumo.AEP_estudo_MWh],
            "AEP, PyWake (MWh)": [num(v, 2) for v in resumo.AEP_pywake_MWh],
            "Erro relativo total": [sci(v) for v in resumo.erro_rel_total],
            "Maior erro por direção": [sci(v) for v in resumo.erro_max_direcao],
        }), "tab_V1_pywake")
    return df, resumo


def validar_jensen_pywake_varios(n_aleatorios=5, semente=0):
    """Repete a validação no layout do participante 2 e em layouts viáveis
    aleatórios, que têm muito mais sobreposições parciais que o layout-base."""
    rng = np.random.default_rng(semente)
    casos = [("Participante 2", b.layout_par2)] + \
            [(f"Aleatório {i + 1}", b.gerar_layout_aleatorio(rng)) for i in range(n_aleatorios)]
    linhas = []
    for nome, L in casos:
        _, r = validar_jensen_pywake(L, salvar=False, verbose=False)
        for m, v in r.erro_max_direcao.items():
            linhas.append(dict(layout=nome, modelo=m, erro_max_direcao=v))
    df = pd.DataFrame(linhas)
    df.to_csv("tabelas/V1_validacao_pywake_varios.csv", index=False)
    print("Maior erro relativo por direção, por modelo (participante 2 e layouts aleatórios):")
    print(df.groupby("modelo").erro_max_direcao.max().to_string())
    return df


# C1:convergência do E1 com AG e subida de encosta (sem rodar nada novo)


_curva_ag = b.curva_ag   # mesmas funções do script principal
_curva_hc = b.curva_hc
figura_convergencia = b.figura_convergencia


def figura_convergencia_e1():
    """figuras/evolucao_fitness.pdf com AG e subida de encosta (o mesmo arquivo
    que `python v4_baseline.py` gera; aqui sem rodar as análises do E1-E4)."""
    e1 = _carregar("E1__")
    e1 = e1[e1.config != "aleat"]
    figura_convergencia(e1, b.CFG.ORCAMENTO, "evolucao_fitness", tuple(b.MODELOS))



# E5: otimização com a rosa refinada (H4)

def _rodar_spec(spec):
    """Executa uma tarefa descrita por um dicionário serializável e grava o
    resultado. Função de nível de módulo para funcionar com multiprocessamento."""
    arquivo = spec["arquivo"]
    if os.path.exists(arquivo):
        return arquivo, 0.0, False
    kw = dict(spec.get("kw", {}))
    if "subdiv" in kw:                                   # rosa refinada (E5)
        dirs, freq = b.rosa_refinada(kw.pop("subdiv"))
        kw.update(direcoes=dirs, freq=freq)
    t0 = time.time()
    if spec["metodo"] == "ag":
        r = b.executar_ag_deap(spec["semente"], spec["modelo"], **kw)
    else:
        r = b.subida_encosta(spec["semente"], spec["modelo"], **kw)
    r["tempo_total"] = time.time() - t0
    tmp = arquivo + ".tmp"                               # gravação atômica
    with open(tmp, "wb") as f:
        pickle.dump(r, f)
    os.replace(tmp, arquivo)
    return arquivo, r["tempo_total"], True


def _rodar_lista(specs, n_jobs=1):
    """Roda as tarefas pendentes, em série (n_jobs=1) ou em paralelo."""
    pendentes = [sp for sp in specs if not os.path.exists(sp["arquivo"])]
    print(f"{len(specs) - len(pendentes)} de {len(specs)} já feitas; "
          f"{len(pendentes)} pendentes; n_jobs={n_jobs}", flush=True)
    if not pendentes:
        return
    t0 = time.time()

    def progresso(k, arquivo):
        dec = time.time() - t0
        resto = dec / k * (len(pendentes) - k)
        print(f"{k}/{len(pendentes)}  {os.path.basename(arquivo)}  "
              f"({dec / 60:.1f} min; faltam ~{resto / 60:.0f} min)", flush=True)

    if n_jobs <= 1:
        for k, sp in enumerate(pendentes, 1):
            progresso(k, _rodar_spec(sp)[0])
        return
    with _pool(n_jobs) as ex:
        futuros = [ex.submit(_rodar_spec, sp) for sp in pendentes]
        for k, f in enumerate(as_completed(futuros), 1):
            progresso(k, f.result()[0])


def _pool(n_jobs):
    """Pool de processos: 'fork' no Linux (rápido, herda o módulo carregado);
    'spawn' no macOS e no Windows, onde 'fork' não existe ou não é seguro."""
    import multiprocessing as mp
    metodo = "fork" if sys.platform.startswith("linux") else "spawn"
    return ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context(metodo))


def tarefas_e5():
    n = 16 * E5_SUBDIV_OTIM
    return [dict(arquivo=f"resultados/E5__{met}_{m}_r{n}__{s}.pkl", metodo=met,
                 modelo=m, semente=s, kw=dict(subdiv=E5_SUBDIV_OTIM))
            for s in E5_SEMENTES for m in E5_MODELOS for met in ("ag", "hc")]


def rodar_e5(n_jobs=1):
    _rodar_lista(tarefas_e5(), n_jobs)


def analisar_e5():
    """AEP com 240 direções dos layouts otimizados com 64 direções (E5) e com
    16 direções (E1), mais layout-base e participante 2 como referência."""
    d_ot, f_ot = b.rosa_refinada(E5_SUBDIV_OTIM)
    d_av, f_av = b.rosa_refinada(E5_SUBDIV_AVAL)
    n_ot, n_av = len(d_ot), len(d_av)

    e1 = _carregar("E1__")
    e5 = _carregar("E5__")
    linhas = []
    for m in E5_MODELOS:
        base_av = b.energia_total(b.LAYOUT_BASE, m, d_av, f_av)
        for metodo in ("ag", "hc"):
            for rosa, df, cfg in [(16, e1, f"{metodo}_{m}"), (n_ot, e5, f"{metodo}_{m}_r{n_ot}")]:
                sub = df[df.config == cfg] if not df.empty else df
                for _, r in sub.iterrows():
                    L = r["layout"]
                    linhas.append(dict(modelo=m, metodo=metodo, rosa_otim=rosa, semente=r.semente,
                                       aep16=b.energia_total(L, m),
                                       aep_otim=b.energia_total(L, m, d_ot, f_ot),
                                       aep_aval=b.energia_total(L, m, d_av, f_av),
                                       base_aval=base_av))
    df = pd.DataFrame(linhas)
    df["ganho_aval_%"] = 100 * (df.aep_aval / df.base_aval - 1)
    df.to_csv("tabelas/E5_execucoes.csv", index=False)

    # Tabela-resumo e testes (Mann-Whitney bilateral, Holm dentro de cada modelo)
    resumo, testes = [], []
    for m in E5_MODELOS:
        base_av = b.energia_total(b.LAYOUT_BASE, m, d_av, f_av)
        par2_av = b.energia_total(b.layout_par2, m, d_av, f_av)
        resumo.append(dict(modelo=m, linha="Layout-base IEA37", aep16=b.energia_total(b.LAYOUT_BASE, m),
                           aep_aval_media=base_av, aep_aval_dp=np.nan, aep_aval_max=np.nan, ganho=0.0))
        resumo.append(dict(modelo=m, linha="Participante 2 (16 dir.)", aep16=b.energia_total(b.layout_par2, m),
                           aep_aval_media=par2_av, aep_aval_dp=np.nan, aep_aval_max=np.nan,
                           ganho=100 * (par2_av / base_av - 1)))
        ps = []
        for metodo in ("ag", "hc"):
            for rosa in (16, n_ot):
                g = df[(df.modelo == m) & (df.metodo == metodo) & (df.rosa_otim == rosa)]
                if g.empty:
                    continue
                resumo.append(dict(modelo=m, linha=f"{METODOS[metodo]}, otimizado c/ {rosa} dir.",
                                   aep16=g.aep16.mean(), aep_aval_media=g.aep_aval.mean(),
                                   aep_aval_dp=g.aep_aval.std(), aep_aval_max=g.aep_aval.max(),
                                   ganho=g["ganho_aval_%"].mean()))
            gx = df[(df.modelo == m) & (df.metodo == metodo) & (df.rosa_otim == n_ot)]
            gy = df[(df.modelo == m) & (df.metodo == metodo) & (df.rosa_otim == 16)]
            x, y = gx.aep_aval, gy.aep_aval
            if len(x) and len(y):
                p = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
                # Com a mesma semente, E1 e E5 partem da mesma população (AG) ou do
                # mesmo layout inicial (subida de encosta): teste pareado como conferência.
                par = gx.set_index("semente").aep_aval.to_frame("x").join(
                    gy.set_index("semente").aep_aval.to_frame("y"), how="inner")
                p_w = (stats.wilcoxon(par.x, par.y).pvalue
                       if len(par) >= 6 and (par.x != par.y).any() else np.nan)
                testes.append(dict(modelo=m, metodo=metodo, n_64=len(x), n_16=len(y),
                                   mediana_64=np.median(x), mediana_16=np.median(y),
                                   A12_64_sobre_16=_a12(x, y), p=p,
                                   n_pares=len(par), p_wilcoxon_pareado=p_w))
                ps.append(len(testes) - 1)
        if ps:
            ph = b.holm(np.array([testes[i]["p"] for i in ps]))
            for i, v in zip(ps, ph):
                testes[i]["p_holm"] = v

    resumo, testes = pd.DataFrame(resumo), pd.DataFrame(testes)
    resumo.to_csv("tabelas/E5_resumo.csv", index=False)
    testes.to_csv("tabelas/E5_testes.csv", index=False)
    print(resumo.round(2).to_string(index=False))
    print(testes.round(4).to_string(index=False))

    salvar_tex(pd.DataFrame({
        "Modelo": [NOMES[m] for m in resumo.modelo],
        "Layout": resumo.linha,
        "AEP, 16 dir.": [num(v, 1) for v in resumo.aep16],
        f"AEP, {n_av} dir. (média)": [num(v, 1) for v in resumo.aep_aval_media],
        "DP": [num(v, 1) for v in resumo.aep_aval_dp],
        "Melhor": [num(v, 1) for v in resumo.aep_aval_max],
        r"Ganho s/ base (\%)": [num(v, 1) for v in resumo.ganho],
    }), "tab_E5", alinhamento="llrrrrr")
    if not testes.empty:
        salvar_tex(pd.DataFrame({
            "Modelo": [NOMES[m] for m in testes.modelo],
            "Método": [METODOS[k] for k in testes.metodo],
            f"Mediana ({n_ot} dir.)": [num(v, 1) for v in testes.mediana_64],
            "Mediana (16 dir.)": [num(v, 1) for v in testes.mediana_16],
            r"$\hat{A}_{12}$": [num(v, 2) for v in testes.A12_64_sobre_16],
            r"$p_{\mathrm{Holm}}$": [pval(v) for v in testes.p_holm],
        }), "tab_E5_testes", alinhamento="llrrrr")

    # AG x subida de encosta com a mesma rosa de otimização, ambos avaliados com
    # 240 direções (Mann-Whitney bilateral, Holm sobre as comparações de cada modelo)
    ag_hc = []
    for m in E5_MODELOS:
        idx = []
        for rosa in (16, n_ot):
            x = df[(df.modelo == m) & (df.metodo == "ag") & (df.rosa_otim == rosa)].aep_aval
            y = df[(df.modelo == m) & (df.metodo == "hc") & (df.rosa_otim == rosa)].aep_aval
            if len(x) and len(y):
                ag_hc.append(dict(modelo=m, rosa_otim=rosa, n_ag=len(x), n_hc=len(y),
                                  mediana_ag=np.median(x), mediana_hc=np.median(y),
                                  A12_ag_sobre_hc=_a12(x, y),
                                  p=stats.mannwhitneyu(x, y, alternative="two-sided").pvalue))
                idx.append(len(ag_hc) - 1)
        if idx:
            for i, v in zip(idx, b.holm(np.array([ag_hc[i]["p"] for i in idx]))):
                ag_hc[i]["p_holm"] = v
    ag_hc = pd.DataFrame(ag_hc)
    if not ag_hc.empty:
        ag_hc.to_csv("tabelas/E5_testes_ag_hc.csv", index=False)
        print(ag_hc.round(4).to_string(index=False))
        salvar_tex(pd.DataFrame({
            "Modelo": [NOMES[m] for m in ag_hc.modelo],
            "Rosa na otimização": [f"{r} dir." for r in ag_hc.rosa_otim],
            "Mediana AG": [num(v, 1) for v in ag_hc.mediana_ag],
            "Mediana subida": [num(v, 1) for v in ag_hc.mediana_hc],
            r"$\hat{A}_{12}$ (AG)": [num(v, 2) for v in ag_hc.A12_ag_sobre_hc],
            r"$p_{\mathrm{Holm}}$": [pval(v) for v in ag_hc.p_holm],
        }), "tab_E5_ag_hc", alinhamento="llrrrr")
    return df, resumo, testes


# E6:sensibilidade ao orçamento (H1)

def tarefas_e6():
    return [dict(arquivo=f"resultados/E6__{met}_{m}_b{E6_ORCAMENTO}__{s}.pkl", metodo=met,
                 modelo=m, semente=s, kw=dict(orcamento=E6_ORCAMENTO))
            for s in E6_SEMENTES for m in E6_MODELOS for met in ("ag", "hc")]


def rodar_e6(n_jobs=1):
    _rodar_lista(tarefas_e6(), n_jobs)


def verificar_e6_contra_e1():
    """Checagem de consistência. Com a mesma semente, AG e subida de encosta
    seguem exatamente a mesma trajetória até o orçamento menor (conferido).
    Portanto, para as sementes presentes no E1 e no E6, o E6 avaliado no ponto
    em que o E1 parou deve reproduzir o AEP final do E1. Diferença diferente de
    zero indica que E1 e E6 foram rodados com versões diferentes do código."""
    e1, e6 = _carregar("E1__"), _carregar("E6__")
    if e1.empty or e6.empty:
        print("Checagem E6 x E1: faltam resultados do E1 ou do E6.")
        return pd.DataFrame()
    e6 = e6[e6.config.str.endswith(f"_b{E6_ORCAMENTO}")]
    linhas = []
    for _, r6 in e6.iterrows():
        metodo, resto = r6.config.split("_", 1)
        modelo = resto.rsplit("_b", 1)[0]
        r1 = e1[(e1.config == f"{metodo}_{modelo}") & (e1.semente == r6.semente)]
        if r1.empty:
            continue
        r1 = r1.iloc[0]
        n = len(r1.historico)
        if len(r6.historico) < n:          # E6 com orçamento menor que o E1: não comparável
            continue
        if metodo == "ag":
            aep6 = r6.historico["melhor_aep_viavel"].iloc[n - 1]
        else:
            aep6 = r6.historico[n - 1]
        linhas.append(dict(config=r6.config, semente=r6.semente,
                           aep_e1=r1.aep, aep_e6_no_mesmo_ponto=aep6,
                           diferenca=aep6 - r1.aep))
    df = pd.DataFrame(linhas)
    if df.empty:
        print("Sem sementes em comum entre E1 e E6.")
        return df
    df.to_csv("tabelas/E6_checagem_E1.csv", index=False)
    pior = df.diferenca.abs().max()
    print(f"Checagem E6 x E1: {len(df)} pares; maior |diferença| = {pior:.3g} GWh "
          f"({'OK' if pior < 1e-9 else 'ATENÇÃO: E1 e E6 rodados com versões diferentes do código?'})")
    return df


def analisar_e6(marcos=(10_000, 20_000, 50_000)):
    """Mediana do melhor AEP viável em marcos do orçamento e teste final
    AG x subida de encosta (Mann-Whitney, Holm entre modelos)."""
    e6 = _carregar("E6__")
    if not e6.empty:
        e6 = e6[e6.config.str.endswith(f"_b{E6_ORCAMENTO}")]   # só o orçamento corrente
    if e6.empty:
        print(f"[e6] nenhum resultado com orçamento {E6_ORCAMENTO} em resultados/")
        return None, None
    verificar_e6_contra_e1()
    figura_convergencia(e6, E6_ORCAMENTO, "E6_convergencia", E6_MODELOS)

    marcos = sorted({k for k in marcos if k < E6_ORCAMENTO} | {E6_ORCAMENTO})  # sempre inclui o final
    grade = np.array(marcos)
    linhas, testes = [], []
    for m in E6_MODELOS:
        finais = {}
        for metodo in ("ag", "hc"):
            sub = e6[e6.config.str.startswith(f"{metodo}_{m}")]
            if sub.empty:
                continue
            f = _curva_ag if metodo == "ag" else _curva_hc
            Y = np.stack([f(h, grade) for h in sub.historico])
            finais[metodo] = Y[:, -1]
            linha = dict(modelo=m, metodo=metodo, n=len(sub))
            for k, col in zip(marcos, Y.T):
                linha[f"mediana_{k}"] = np.median(col)
            linhas.append(linha)
        if len(finais) == 2:
            x, y = finais["ag"], finais["hc"]
            testes.append(dict(modelo=m, mediana_ag=np.median(x), mediana_hc=np.median(y),
                               A12_ag_sobre_hc=_a12(x, y),
                               p=stats.mannwhitneyu(x, y, alternative="two-sided").pvalue))
    tab, testes = pd.DataFrame(linhas), pd.DataFrame(testes)
    if not testes.empty:
        testes["p_holm"] = b.holm(testes.p.values)
    tab.to_csv("tabelas/E6_marcos.csv", index=False)
    testes.to_csv("tabelas/E6_testes.csv", index=False)
    print(tab.round(2).to_string(index=False))
    print(testes.round(4).to_string(index=False))

    cols = {f"mediana_{k}": f"{k:,}".replace(",", r"\,") for k in marcos}   # ex.: 10\,000
    salvar_tex(pd.DataFrame({
        "Modelo": [NOMES[m] for m in tab.modelo],
        "Método": [METODOS[k] for k in tab.metodo],
        **{v: [num(x, 1) for x in tab[c]] for c, v in cols.items()},
    }), "tab_E6", alinhamento="ll" + "r" * len(cols))
    if not testes.empty:
        salvar_tex(pd.DataFrame({
            "Modelo": [NOMES[m] for m in testes.modelo],
            "Mediana AG": [num(v, 1) for v in testes.mediana_ag],
            "Mediana subida": [num(v, 1) for v in testes.mediana_hc],
            r"$\hat{A}_{12}$ (AG)": [num(v, 2) for v in testes.A12_ag_sobre_hc],
            r"$p_{\mathrm{Holm}}$": [pval(v) for v in testes.p_holm],
        }), "tab_E6_testes", alinhamento="lrrrr")
    return tab, testes



# Tabela dos 12 layouts publicados do caso de estudo 1 (tab:participantes da V5)

def tabela_participantes(pasta_repo="iea37-wflo-casestudies", subdiv_aval=E5_SUBDIV_AVAL):
    """AEP (modelo gaussiano) dos 12 layouts de 36 turbinas publicados, com a
    rosa de 16 direções e com a rosa refinada. Confere também o AEP calculado
    contra o AEP publicado em cada arquivo e calcula a correlação de Spearman
    entre as duas ordenações."""
    import glob
    import re
    import yaml
    arquivos = glob.glob(os.path.join(pasta_repo, "cs1-2", "iea37-cs1-results",
                                      "iea37-par*-opt36.yaml"))
    if not arquivos:
        raise FileNotFoundError("Clone o repositório: !git clone --depth 1 "
                                "https://github.com/byuflowlab/iea37-wflo-casestudies.git")
    d_av, f_av = b.rosa_refinada(subdiv_aval)
    b16 = b.energia_total(b.LAYOUT_BASE, "gaussiano")
    bav = b.energia_total(b.LAYOUT_BASE, "gaussiano", d_av, f_av)
    linhas = []
    for arq in arquivos:
        with open(arq) as fh:
            y = yaml.safe_load(fh)
        pos = y["definitions"]["position"]["items"]
        L = np.column_stack((pos["xc"], pos["yc"]))
        pub = y["definitions"]["plant_energy"]["properties"]["annual_energy_production"]["default"] / 1e3
        a16 = b.energia_total(L, "gaussiano")
        aav = b.energia_total(L, "gaussiano", d_av, f_av)
        linhas.append(dict(participante=int(re.search(r"par(\d+)", arq).group(1)),
                           aep_publicado=pub, aep16=a16, ganho16=100 * (a16 / b16 - 1),
                           aep_aval=aav, ganho_aval=100 * (aav / bav - 1),
                           erro_rel_publicado=a16 / pub - 1))
    df = pd.DataFrame(linhas).sort_values("aep16", ascending=False)
    rho, p = stats.spearmanr(df.aep16, df.aep_aval)
    df.to_csv("tabelas/participantes_iea37.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(f"maior erro relativo contra o publicado: {df.erro_rel_publicado.abs().max():.2e}")
    print(f"Spearman 16 x {len(d_av)} direções: rho = {rho:.2f}, p = {p:.2f}, n = {len(df)}")
    tab = pd.DataFrame({
        "Participante": df.participante.astype(str).values,
        "AEP, 16 dir.": [num(v, 1) for v in df.aep16],
        "Ganho 16 dir. (\\%)": [num(v, 1) for v in df.ganho16],
        f"AEP, {len(d_av)} dir.": [num(v, 1) for v in df.aep_aval],
        f"Ganho {len(d_av)} dir. (\\%)": [num(v, 1) for v in df.ganho_aval],
    })
    tab.loc[len(tab)] = ["Layout-base", num(b16, 1), "--", num(bav, 1), "--"]
    salvar_tex(tab, "tab_participantes", alinhamento="lrrrr")
    return df, rho, p


# D1:déficit combinado máximo, antes do limite min(1, .) da Eq. (ss)

def _deficit_combinado(layout, modelo, direcoes):
    """Raiz da soma dos quadrados dos déficits, shape (n_d, N), SEM o min(1, .)."""
    s_, t_ = b.referencial_vento(layout, direcoes)
    d = b.MODELOS[modelo](s_, t_)
    return np.sqrt(np.sum(d ** 2, axis=-1))


def _layouts_gravados():
    """(arquivo, layout) de todas as execuções em resultados/ (E1 a E6)."""
    saida = []
    for nome in sorted(os.listdir("resultados")):
        if not nome.endswith(".pkl"):
            continue
        with open(os.path.join("resultados", nome), "rb") as f:
            r = pickle.load(f)
        if "__aleat__" in nome:
            saida += [(f"{nome}:{m}", v["layout"]) for m, v in r.items()
                      if isinstance(v, dict) and v.get("layout") is not None]
        elif r.get("layout") is not None:
            saida.append((nome, r["layout"]))
    return saida


def verificar_limite_deficit():
    """Confere os valores 0,84 (Jensen) e 0,60 (gaussiano) da Seção de
    superposição e verifica se algum layout final gravado atinge delta >= 1.
    Não conta quantas vezes o limite foi acionado DURANTE a otimização."""
    D = b.CFG.ROTOR_DIAMETER
    fila = np.column_stack((2 * D * np.arange(15), np.zeros(15)))    # ao longo de +x
    i, j = np.meshgrid(np.arange(6), np.arange(6))
    hexa = np.column_stack((2 * D * (i.ravel() + 0.5 * (j.ravel() % 2)),
                            2 * D * np.sqrt(3) / 2 * j.ravel()))
    hexa -= hexa.mean(0)
    casos = [("Fila de 15 turbinas a 2D, vento de 270° (alinhado)", fila, np.array([270.0])),
             ("Malha hexagonal de 36 turbinas a 2D, 360 direções", hexa, np.arange(360.0))]
    linhas = []
    for nome, L, dirs in casos:
        for m in b.MODELOS:
            dc = _deficit_combinado(L, m, dirs)
            linhas.append(dict(caso=nome, modelo=m, n_layouts=1, deficit_max=dc.max(),
                               pares_turbina_direcao_ge_1=int((dc >= 1).sum())))
    gravados = _layouts_gravados()
    d_av, _ = b.rosa_refinada(E5_SUBDIV_AVAL)
    if gravados:
        for m in b.MODELOS:
            mx, cont = 0.0, 0
            for _, L in gravados:
                dc = _deficit_combinado(L, m, d_av)
                mx, cont = max(mx, dc.max()), cont + int((dc >= 1).sum())
            linhas.append(dict(caso=f"Layouts finais de E1 a E6, {len(d_av)} direções",
                               modelo=m, n_layouts=len(gravados), deficit_max=mx,
                               pares_turbina_direcao_ge_1=cont))
    df = pd.DataFrame(linhas)
    df.to_csv("tabelas/D1_deficit_maximo.csv", index=False)
    print(df.round(4).to_string(index=False))
    salvar_tex(pd.DataFrame({
        "Configuração": [c.replace("2D", "$2D$").replace("270°", r"$270^\circ$") for c in df.caso],
        "Modelo": [NOMES[m] for m in df.modelo],
        "Layouts": df.n_layouts.astype(str),
        r"$\max \delta_{i,d}$": [num(v, 3) for v in df.deficit_max],
        r"Casos com $\delta_{i,d} \ge 1$": df.pares_turbina_direcao_ge_1.astype(str),
    }), "tab_D1_deficit", alinhamento="llrrr")
    return df


# R1:rosa refinada com frequência interpolada (em vez de repartida no setor)


def rosa_interpolada(subdiv=E5_SUBDIV_AVAL, metodo="linear"):
    """Mesmas direções de b.rosa_refinada(subdiv). A forma da distribuição
    DENTRO de cada setor de 22,5° é dada pela interpolação periódica ("linear"
    ou "akima") entre os valores f_d das 16 direções do caso; em seguida, as
    frequências de cada setor são reescaladas para somar exatamente f_d.
    Assim, só a hipótese da repartição igual dentro do setor é alterada: o
    total de cada setor (a rosa do caso IEA37) é preservado. A ordem de
    b.rosa_refinada é setor a setor (16 x subdiv)."""
    dirs, _ = b.rosa_refinada(subdiv)
    xe = np.concatenate([b.DIRECOES[-3:] - 360, b.DIRECOES, b.DIRECOES[:3] + 360])
    ye = np.concatenate([b.FREQ[-3:], b.FREQ, b.FREQ[:3]])
    x = np.where(dirs > b.DIRECOES[-1] + 11.25, dirs - 360, dirs)
    if metodo == "linear":
        dens = np.interp(x, xe, ye)
    elif metodo == "akima":
        from scipy.interpolate import Akima1DInterpolator
        dens = Akima1DInterpolator(xe, ye)(x)
    else:
        raise ValueError(metodo)
    dens = np.clip(dens, 1e-12, None).reshape(16, subdiv)
    freq = dens / dens.sum(1, keepdims=True) * b.FREQ[:, None]   # total de cada setor = f_d
    return dirs, freq.ravel()


ROSAS_R1 = ("igual", "linear", "akima")


def _rosa_r1(nome):
    if nome == "igual":
        return b.rosa_refinada(E5_SUBDIV_AVAL)
    return rosa_interpolada(E5_SUBDIV_AVAL, nome)


def reavaliar_rosa_interpolada(pasta_repo="iea37-wflo-casestudies"):
    """Ganho sobre o layout-base com 240 direções, para as três formas da rosa.
    A coluna "igual" reproduz a análise do E4 e serve de conferência."""
    rosas = {r: _rosa_r1(r) for r in ROSAS_R1}
    desvio = []
    for r, (dirs, fr) in rosas.items():
        tot = fr.reshape(16, E5_SUBDIV_AVAL).sum(1)
        desvio.append(dict(rosa=r, maior_desvio_total_setor=np.abs(tot - b.FREQ).max()))
    pd.DataFrame(desvio).to_csv("tabelas/R1_desvio_setores.csv", index=False)
    print(pd.DataFrame(desvio).to_string(index=False))

    e1 = _carregar("E1__")
    e5 = _carregar("E5__")
    n_ot = 16 * E5_SUBDIV_OTIM
    linhas = []
    for m in b.MODELOS:
        grupos = [("Grade 6x6", [b.layouts_regulares(m)["Grade 6x6"]["layout"]])]
        for met in ("ag", "hc"):
            g = e1[e1.config == f"{met}_{m}"] if not e1.empty else e1
            if len(g):
                grupos.append((f"{METODOS[met]} (16 dir.)", list(g.layout)))
            g = e5[e5.config == f"{met}_{m}_r{n_ot}"] if not e5.empty else e5
            if len(g):
                grupos.append((f"{METODOS[met]} ({n_ot} dir.)", list(g.layout)))
        for r, (dirs, fr) in rosas.items():
            base = b.energia_total(b.LAYOUT_BASE, m, dirs, fr)
            linhas.append(dict(modelo=m, layout="Layout-base IEA37", rosa=r, n=1,
                               aep_medio=base, ganho_medio=0.0))
            for nome, Ls in grupos:
                v = np.array([b.energia_total(L, m, dirs, fr) for L in Ls])
                linhas.append(dict(modelo=m, layout=nome, rosa=r, n=len(v), aep_medio=v.mean(),
                                   ganho_medio=100 * (v.mean() / base - 1)))
    df = pd.DataFrame(linhas)
    df.to_csv("tabelas/R1_rosa_interpolada.csv", index=False)
    piv = df.pivot_table(index=["modelo", "layout"], columns="rosa", values="ganho_medio",
                         sort=False)[list(ROSAS_R1)]
    print(piv.round(2).to_string())
    salvar_tex(pd.DataFrame({
        "Modelo": [NOMES[m] for m, _ in piv.index],
        "Layout": [l.replace("6x6", r"$6\times6$") for _, l in piv.index],
        r"Repartição igual (\%)": [num(v, 1) for v in piv["igual"]],
        r"Linear (\%)": [num(v, 1) for v in piv["linear"]],
        r"Akima (\%)": [num(v, 1) for v in piv["akima"]],
    }), "tab_R1_rosa", alinhamento="llrrr")

    # participantes (modelo gaussiano), se o repositório estiver disponível
    if os.path.isdir(pasta_repo):
        import glob
        import yaml
        lin = []
        for arq in sorted(glob.glob(os.path.join(pasta_repo, "cs1-2", "iea37-cs1-results",
                                                 "iea37-par*-opt36.yaml"))):
            with open(arq) as fh:
                pos = yaml.safe_load(fh)["definitions"]["position"]["items"]
            lin.append(np.column_stack((pos["xc"], pos["yc"])))
        a16 = np.array([b.energia_total(L, "gaussiano") for L in lin])
        res = []
        for r, (dirs, fr) in rosas.items():
            base = b.energia_total(b.LAYOUT_BASE, "gaussiano", dirs, fr)
            g = 100 * (np.array([b.energia_total(L, "gaussiano", dirs, fr) for L in lin]) / base - 1)
            rho, p = stats.spearmanr(a16, g)
            res.append(dict(rosa=r, n=len(lin), ganho_min=g.min(), ganho_max=g.max(), rho=rho, p=p))
        res = pd.DataFrame(res)
        res.to_csv("tabelas/R1_participantes.csv", index=False)
        print(res.round(3).to_string(index=False))
        salvar_tex(pd.DataFrame({
            "Rosa (240 dir.)": ["Repartição igual", "Linear", "Akima"],
            r"Menor ganho (\%)": [num(v, 1) for v in res.ganho_min],
            r"Maior ganho (\%)": [num(v, 1) for v in res.ganho_max],
            r"$\rho$ (16 dir. $\times$ 240 dir.)": [num(v, 2) for v in res.rho],
            "$p$": [num(v, 2) for v in res.p],
        }), "tab_R1_participantes", alinhamento="lrrrr")
    else:
        print(f"[rosa-interp] pasta {pasta_repo!r} não encontrada: participantes omitidos")
    return df



# R2:AEP por setor com a rosa refinada (ganho em 270°)


def diagnostico_por_direcao(modelo="jensen_area"):
    """AEP por setor de 22,5°, com 16 direções e com 240 direções (soma das 15
    direções de cada setor), do layout-base e do melhor layout do AG (maior AEP
    com 16 direções, o mesmo da figura aep_por_direcao.pdf) e, se houver, do
    melhor AG do E5."""
    sub = E5_SUBDIV_AVAL
    d_av, f_av = b.rosa_refinada(sub)
    e1 = _carregar("E1__")
    g = e1[e1.config == f"ag_{modelo}"]
    layouts = [("Layout-base IEA37", b.LAYOUT_BASE), ("Melhor AG (16 dir.)", g.loc[g.aep.idxmax()].layout)]
    e5 = _carregar("E5__")
    n_ot = 16 * E5_SUBDIV_OTIM
    g5 = e5[e5.config == f"ag_{modelo}_r{n_ot}"] if not e5.empty else e5
    if len(g5):
        d_ot, f_ot = b.rosa_refinada(E5_SUBDIV_OTIM)
        k = int(np.argmax([b.energia_total(L, modelo, d_ot, f_ot) for L in g5.layout]))
        layouts.append((f"Melhor AG ({n_ot} dir.)", g5.layout.iloc[k]))
    linhas = []
    for nome, L in layouts:
        a16 = b.aep_por_direcao(L, modelo) / 1e3
        aav = b.aep_por_direcao(L, modelo, d_av, f_av).reshape(16, sub).sum(1) / 1e3
        for d, f, x, y in zip(b.DIRECOES, b.FREQ, a16, aav):
            linhas.append(dict(layout=nome, setor=d, frequencia=f, aep16_GWh=x, aep240_GWh=y))
    df = pd.DataFrame(linhas)
    df.to_csv(f"tabelas/R2_aep_por_setor_{modelo}.csv", index=False)
    print(df.pivot(index="setor", columns="layout", values="aep240_GWh").round(1).to_string())

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    larg = 18 / len(layouts)
    for ax, col, tit in [(axs[0], "aep16_GWh", "16 direções"),
                         (axs[1], "aep240_GWh", f"{16 * sub} direções (soma por setor)")]:
        for k, (nome, _) in enumerate(layouts):
            v = df[df.layout == nome][col].values
            ax.bar(b.DIRECOES + (k - (len(layouts) - 1) / 2) * larg, v, larg, label=nome)
        ax.set_title(tit)
        ax.set_xticks(b.DIRECOES[::2])
        ax.set_xlabel("direção de onde sopra o vento (°)")
        ax.grid(True, alpha=0.3, axis="y")
    axs[0].set_ylabel("AEP (GWh)")
    axs[0].legend(fontsize=8)
    plt.tight_layout()
    b.salvar_figura(f"figuras/R2_aep_por_setor_{modelo}.pdf")
    b.mostrar_figura()
    return df


# S1:Hodges-Lehmann com IC de 95% e ART (operador x elitismo, E2)

def hodges_lehmann(x, y, nivel=0.95):
    """Estimador de Hodges-Lehmann da diferença de locação (x - y) e IC de
    Moses (distribuição livre, aproximação normal do valor crítico de
    Mann-Whitney, arredondado para baixo: intervalo conservador). Com amostras
    muito pequenas (n = m = 2, por exemplo) o IC de 95% não existe: retorna NaN."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, m = len(x), len(y)
    dif = np.sort((x[:, None] - y[None, :]).ravel())
    z = stats.norm.ppf(0.5 + nivel / 2)
    k = int(np.floor(n * m / 2 - z * np.sqrt(n * m * (n + m + 1) / 12)))
    if k < 1:
        return float(np.median(dif)), np.nan, np.nan
    return float(np.median(dif)), float(dif[k - 1]), float(dif[n * m - k])


def art_anova(df, y, A, B):
    """ANOVA sobre postos alinhados (ART; Wobbrock et al., 2011) para um
    delineamento fatorial A x B balanceado. Para cada efeito, alinha a resposta
    (resíduo da célula + estimativa do efeito), calcula os postos médios, faz a
    ANOVA fatorial dos postos e lê só o efeito correspondente."""
    d = df[[y, A, B]].copy()
    cont = d.groupby([A, B]).size()
    if cont.nunique() != 1:
        raise ValueError(f"delineamento desbalanceado: {cont.to_dict()}")
    n = int(cont.iloc[0])
    a, bb = d[A].nunique(), d[B].nunique()
    g = d[y].mean()
    mA = d.groupby(A)[y].transform("mean")
    mB = d.groupby(B)[y].transform("mean")
    mAB = d.groupby([A, B])[y].transform("mean")
    resid = d[y] - mAB
    alinh = {A: resid + (mA - g), B: resid + (mB - g), f"{A}:{B}": resid + (mAB - mA - mB + g)}
    gl = {A: a - 1, B: bb - 1, f"{A}:{B}": (a - 1) * (bb - 1)}
    gl_e = a * bb * (n - 1)
    linhas = []
    for efeito, v in alinh.items():
        r = pd.Series(stats.rankdata(v), index=d.index)
        rg = r.mean()
        rA = r.groupby(d[A]).transform("mean")
        rB = r.groupby(d[B]).transform("mean")
        rAB = r.groupby([d[A], d[B]]).transform("mean")
        ss = {A: ((rA - rg) ** 2).sum(), B: ((rB - rg) ** 2).sum(),
              f"{A}:{B}": ((rAB - rA - rB + rg) ** 2).sum()}
        ss_e = ((r - rAB) ** 2).sum()
        F = (ss[efeito] / gl[efeito]) / (ss_e / gl_e)
        linhas.append(dict(efeito=efeito, gl=gl[efeito], gl_erro=gl_e, F=F,
                           p=stats.f.sf(F, gl[efeito], gl_e)))
    return pd.DataFrame(linhas)


def estatistica_complementar():
    """Diferenças de medianas de Hodges-Lehmann (IC 95%) para as comparações
    do manuscrito e ART para operador x elitismo no E2."""
    df = b.carregar_resultados()
    e1 = df[df.exp == "E1"]
    linhas = []

    def add(exp, modelo, a, bnome, x, y):
        est, lo, hi = hodges_lehmann(x, y)
        linhas.append(dict(exp=exp, modelo=modelo, A=a, B=bnome, n_A=len(x), n_B=len(y),
                           HL_A_menos_B=est, IC95_inf=lo, IC95_sup=hi))

    for m in b.MODELOS:
        for a, bnome in [("ag", "hc"), ("ag", "aleat"), ("hc", "aleat")]:
            x = e1[(e1.modelo == m) & (e1.metodo == a)].aep
            y = e1[(e1.modelo == m) & (e1.metodo == bnome)].aep
            if len(x) and len(y):
                add("E1", m, a, bnome, x, y)
    ctrl = e1[e1.config == "ag_jensen_area"].aep
    e2 = df[df.exp == "E2"]
    for c in sorted(e2.config.unique()):
        add("E2", "jensen_area", c, "troca_turbinas_el1", e2[e2.config == c].aep, ctrl)
    e3 = df[df.exp == "E3"]
    for c in sorted(e3.config.unique()):
        add("E3", "jensen_area", c, "reparo", e3[e3.config == c].aep, ctrl)
    if os.path.exists("tabelas/E5_execucoes.csv"):
        e5 = pd.read_csv("tabelas/E5_execucoes.csv")
        n_ot = 16 * E5_SUBDIV_OTIM
        for m in E5_MODELOS:
            for met in ("ag", "hc"):
                x = e5[(e5.modelo == m) & (e5.metodo == met) & (e5.rosa_otim == n_ot)].aep_aval
                y = e5[(e5.modelo == m) & (e5.metodo == met) & (e5.rosa_otim == 16)].aep_aval
                if len(x) and len(y):
                    add("E5 (AEP 240 dir.)", m, f"{met}_{n_ot}dir", f"{met}_16dir", x, y)
            for rosa in (16, n_ot):
                x = e5[(e5.modelo == m) & (e5.metodo == "ag") & (e5.rosa_otim == rosa)].aep_aval
                y = e5[(e5.modelo == m) & (e5.metodo == "hc") & (e5.rosa_otim == rosa)].aep_aval
                if len(x) and len(y):
                    add("E5 (AEP 240 dir.)", m, f"ag_{rosa}dir", f"hc_{rosa}dir", x, y)
    e6 = _carregar("E6__")
    if not e6.empty:
        orcs = sorted({int(c.rsplit("_b", 1)[1]) for c in e6.config})   # todos os orçamentos gravados
        for orc in orcs:
            for m in E6_MODELOS:
                x = e6[e6.config == f"ag_{m}_b{orc}"].aep
                y = e6[e6.config == f"hc_{m}_b{orc}"].aep
                if len(x) and len(y):
                    add(f"E6 ({orc} aval.)", m, "ag", "hc", x, y)
    hl = pd.DataFrame(linhas)
    hl.to_csv("tabelas/S1_hodges_lehmann.csv", index=False)
    print(hl.round(2).to_string(index=False))
    rot = dict(METODOS, aleat="Busca aleatória")
    rot.update({"troca_turbinas_el1": "Troca, com elit.", "troca_turbinas_el0": "Troca, sem elit.",
                "sbx_el1": "SBX, com elit.", "sbx_el0": "SBX, sem elit.",
                "um_ponto_el1": "Um ponto, com elit.", "um_ponto_el0": "Um ponto, sem elit.",
                "reparo": "Reparo"})

    def rotulo(c):
        if c.startswith("pen_mu"):
            return rf"Penalidade, $\mu = {c[6:]}$"
        if c.endswith("dir") and "_" in c:
            met, n = c.split("_")
            return f"{METODOS[met]}, {n.replace('dir', ' dir.')}"
        return rot.get(c, c)

    salvar_tex(pd.DataFrame({
        "Exp.": hl.exp, "Modelo": [NOMES[m] for m in hl.modelo],
        "A": [rotulo(c) for c in hl.A], "B": [rotulo(c) for c in hl.B],
        r"$\Delta_{\mathrm{HL}}$ (GWh)": [num(v, 2) for v in hl.HL_A_menos_B],
        "IC 95\\% (GWh)": ["--" if np.isnan(lo) else f"[{num(lo, 2)}; {num(hi, 2)}]"
                           for lo, hi in zip(hl.IC95_inf, hl.IC95_sup)],
    }), "tab_S1_HL", alinhamento="llllrr")

    # ART no E2: operador (3) x elitismo (2), com o controle (troca, el1) do E1
    e2c = pd.concat([e2, e1[e1.config == "ag_jensen_area"].assign(config="troca_turbinas_el1")])
    e2c = e2c.assign(operador=e2c.config.str.rsplit("_el", n=1).str[0],
                     elitismo=e2c.config.str.rsplit("_el", n=1).str[1])
    art = art_anova(e2c, "aep", "operador", "elitismo")
    art.to_csv("tabelas/S1_ART_E2.csv", index=False)
    print(art.round(4).to_string(index=False))
    nomes_ef = {"operador": "Operador", "elitismo": "Elitismo", "operador:elitismo": "Operador × elitismo"}
    salvar_tex(pd.DataFrame({
        "Efeito": [nomes_ef[e] for e in art.efeito],
        "gl": [f"{g}, {ge}" for g, ge in zip(art.gl, art.gl_erro)],
        "$F$": [num(v, 2) for v in art.F], "$p$": [pval(v) for v in art.p],
    }), "tab_S1_ART", alinhamento="lrrr")
    return hl, art


#
# E1-E3 do script principal em paralelo (opcional)
#

def _rodar_tarefa_base(tarefa):
    return b.executar_tarefa(*tarefa)


def rodar_base(n_jobs=1, n_sementes=b.CFG.N_SEMENTES):
    """Roda as tarefas de E1-E3 de v4_baseline.py (mesmos arquivos e nomes),
    opcionalmente em paralelo. Depois, `python v4_baseline.py` só faz as análises,
    porque as execuções já gravadas são puladas."""
    tarefas = [t for t in b.lista_tarefas(n_sementes)
               if not os.path.exists(f"resultados/{t[0]}__{t[1]}__{t[2]}.pkl")]
    total = len(b.lista_tarefas(n_sementes))
    print(f"{total - len(tarefas)} de {total} já feitas; {len(tarefas)} pendentes; n_jobs={n_jobs}",
          flush=True)
    t0 = time.time()
    if n_jobs <= 1:
        for k, t in enumerate(tarefas, 1):
            b.executar_tarefa(*t)
            print(f"{k}/{len(tarefas)}  {t[0]} {t[1]} semente {t[2]}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        return
    with _pool(n_jobs) as ex:
        futuros = {ex.submit(_rodar_tarefa_base, t): t for t in tarefas}
        for k, f in enumerate(as_completed(futuros), 1):
            f.result()
            t = futuros[f]
            print(f"{k}/{len(tarefas)}  {t[0]} {t[1]} semente {t[2]}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)


#
# Linha de comando
#

def _tem_e1():
    return any(n.startswith("E1__") for n in os.listdir("resultados"))


def main(argv=None):
    global E5_SEMENTES, E6_SEMENTES, E6_ORCAMENTO
    import argparse
    ap = argparse.ArgumentParser(
        description="Experimentos e análises do manuscrito (E1-E6, V1, P1, C1, D1, R1, R2, S1).")
    sub = ap.add_subparsers(dest="comando", required=True)

    sub.add_parser("validar", help="V1: compara os três modelos com o PyWake")
    sub.add_parser("deficit", help="D1: déficit combinado máximo (0,84 / 0,60) e limite min(1, .)")
    pr1 = sub.add_parser("rosa-interp", help="R1: rosa de 240 dir. com frequência interpolada")
    pr1.add_argument("--repo", default="iea37-wflo-casestudies")
    sub.add_parser("direcoes", help="R2: AEP por setor com 240 direções (ganho em 270°)")
    sub.add_parser("estatistica", help="S1: Hodges-Lehmann (IC 95%%) e ART do E2")
    sub.add_parser("convergencia", help="C1: figura de convergência do E1 (AG e subida)")
    pp = sub.add_parser("participantes", help="P1: tabela dos 12 layouts publicados")
    pp.add_argument("--repo", default="iea37-wflo-casestudies",
                    help="pasta do repositório IEA37 clonado (padrão: %(default)s)")

    pe5 = sub.add_parser("e5", help="E5: otimização com rosa refinada (H4)")
    pe5.add_argument("--sementes", type=int, default=len(E5_SEMENTES))
    pe6 = sub.add_parser("e6", help="E6: sensibilidade ao orçamento (H1)")
    pe6.add_argument("--sementes", type=int, default=len(E6_SEMENTES))
    pe6.add_argument("--orcamento", type=int, default=E6_ORCAMENTO)
    pb = sub.add_parser("base", help="E1-E3 de v4_baseline.py em paralelo (opcional)")
    pb.add_argument("--sementes", type=int, default=b.CFG.N_SEMENTES)
    pt = sub.add_parser("tudo", help="todos os comandos acima, menos base")
    pt.add_argument("--repo", default="iea37-wflo-casestudies")
    pc = sub.add_parser("completo", help="rodada inteira: base (E1-E3), v4_baseline.py (análises, "
                        "figuras e tabelas do E1-E4) e tudo")
    pc.add_argument("--repo", default="iea37-wflo-casestudies")
    pc.add_argument("--sementes", type=int, default=b.CFG.N_SEMENTES,
                    help="sementes do E1-E3 (padrão: %(default)s); para teste, use 2: "
                         "E5 e E6 usam então min(30, n) e min(10, n)")

    for p_ in (pe5, pe6, pb, pt, pc):
        p_.add_argument("--n-jobs", type=int, default=1,
                        help="execuções em paralelo (padrão: 1; use 2 com 2 núcleos)")
    for p_ in (pe5, pe6):
        p_.add_argument("--so-analisar", action="store_true",
                        help="não roda nada; só analisa o que já está em resultados/")

    a = ap.parse_args(argv)
    t0 = time.time()
    b.registrar_ambiente(f"tabelas/ambiente_robustez_{a.comando}.txt", verbose=False)

    cmd = a.comando
    if cmd == "completo":
        import subprocess
        rodar_base(a.n_jobs, a.sementes) # E1-E3 em paralelo
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v4_baseline.py")
        print(f"\n=== {script}: análises, figuras e tabelas do E1-E4 ===", flush=True)
        subprocess.run([sys.executable, script], check=True,
                       env=dict(os.environ, N_SEMENTES=str(a.sementes)))
        E5_SEMENTES = range(min(len(E5_SEMENTES), a.sementes))
        E6_SEMENTES = range(min(len(E6_SEMENTES), a.sementes))
        cmd = "tudo"

    if cmd in ("validar", "tudo"):
        validar_jensen_pywake()
        validar_jensen_pywake_varios()
    if cmd in ("participantes", "tudo"):
        if os.path.isdir(a.repo):
            tabela_participantes(a.repo)
        else:
            print(f"[participantes] pasta {a.repo!r} não encontrada; clone com:\n"
                  "  git clone --depth 1 https://github.com/byuflowlab/iea37-wflo-casestudies.git")
    if cmd in ("convergencia", "tudo"):
        if _tem_e1():
            figura_convergencia_e1()
        else:
            print("[convergencia] não há resultados do E1 em resultados/")
    if cmd == "base":
        rodar_base(a.n_jobs, a.sementes)
    if cmd in ("e5", "tudo"):
        if cmd == "e5":
            E5_SEMENTES = range(a.sementes)
        if not getattr(a, "so_analisar", False):
            rodar_e5(a.n_jobs)
        if _tem_e1():
            analisar_e5()
        else:
            print("[e5] sem E1 em resultados/: a comparação com os layouts de 16 direções não é possível")
    if cmd in ("e6", "tudo"):
        if cmd == "e6":
            E6_SEMENTES, E6_ORCAMENTO = range(a.sementes), a.orcamento
        if not getattr(a, "so_analisar", False):
            rodar_e6(a.n_jobs)
        analisar_e6()
    # Depois do E5 e do E6, para incluí-los quando existirem
    if cmd in ("deficit", "tudo"):
        verificar_limite_deficit()
    precisa_e1 = {"rosa-interp": "R1", "direcoes": "R2", "estatistica": "S1"}
    for item, rot in precisa_e1.items():
        if cmd not in (item, "tudo"):
            continue
        if not _tem_e1():
            print(f"[{item}] {rot} exige o E1 em resultados/")
            continue
        if item == "rosa-interp":
            reavaliar_rosa_interpolada(a.repo)
        elif item == "direcoes":
            diagnostico_por_direcao("jensen_area")
        else:
            estatistica_complementar()
    print(f"Concluído em {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
