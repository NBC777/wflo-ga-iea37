import sys

try:
    import deap  # noqa: F401
except ImportError as erro:  # [V4] sem instalação automática
    raise ImportError("DEAP não encontrado. Instale as dependências com:\n"
                      "    pip install -r requirements.txt") from erro

# [V4] Fora de notebook, usa o backend Agg: as figuras são gravadas em disco e
# plt.show() não abre janelas que interromperiam o script.
import matplotlib
EM_NOTEBOOK = "ipykernel" in sys.modules
if not EM_NOTEBOOK:
    matplotlib.use("Agg")

from deap import base
from deap import creator
from deap import tools

import os
import time
import pickle
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from dataclasses import dataclass

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

os.makedirs("figuras", exist_ok=True)
os.makedirs("tabelas", exist_ok=True)
os.makedirs("resultados", exist_ok=True)


# [V6] Figuras para publicação: fontes TrueType embutidas no PDF (Type 42; várias
# revistas recusam Type 3) e vírgula decimal nos eixos, como no texto.
import matplotlib.ticker as mticker
import idioma      # [V11] IEA37_LANG=en: figuras em inglês, ponto decimal
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


class FormatadorPT(mticker.ScalarFormatter):
    """ScalarFormatter com vírgula decimal (0,1 em vez de 0.1)."""
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def formatar_eixos_pt(fig):
    """Troca o formatador numérico dos eixos pela versão com vírgula. Eixos com
    rótulos de texto (ex.: boxplot) usam outro formatador e não são alterados.
    Em inglês (IEA37_LANG=en), mantém o ponto decimal."""
    if idioma.EN:
        return
    for ax in fig.get_axes():
        for eixo in (ax.xaxis, ax.yaxis):
            if type(eixo.get_major_formatter()) is mticker.ScalarFormatter:
                eixo.set_major_formatter(FormatadorPT())


def salvar_figura(caminho, fig=None):
    """Aplica a vírgula decimal e grava o PDF."""
    fig = fig or plt.gcf()
    formatar_eixos_pt(fig)
    idioma.traduzir_figura(fig)
    fig.savefig(caminho)
    print(caminho)


def virg(x, casas=1):
    """Número com vírgula decimal (ou ponto, com IEA37_LANG=en) para títulos e rótulos."""
    return idioma.num(x, casas)


def mostrar_figura():
    """[V4] No notebook mostra a figura; em script, só fecha (já foi gravada)."""
    if EM_NOTEBOOK:
        plt.show()
    else:
        plt.close("all")


_R_CASO = {16: 1300.0, 36: 2000.0, 64: 3000.0}       # [V7] raios do anúncio oficial do IEA37
_N_CASO = int(os.environ.get("IEA37_N", 36))
if _N_CASO not in _R_CASO:
    raise ValueError(f"IEA37_N deve ser 16, 36 ou 64 (recebido: {_N_CASO})")


@dataclass
class Config:

    # Parque  [O4] caso oficial IEA37, fronteira circular (não mais 4000 x 4000)
    # [V7] O tamanho do parque pode ser trocado pela variável de ambiente IEA37_N
    #      (16, 36 ou 64; padrão 36). Os outros dois tamanhos são os do mesmo estudo
    #      de caso 1 do IEA37 (raios de 1300 m e 3000 m) e só são usados pelo
    #      item 1 de v5_itens.py; com IEA37_N ausente, nada muda.
    N_TURBINAS = _N_CASO
    R_FRONTEIRA = _R_CASO[_N_CASO]   # m

    # Turbina IEA37 3,35 MW  [O10]
    ROTOR_DIAMETER = 130.0         # m
    D_MIN = 2 * ROTOR_DIAMETER  # 260 m
    P_NOMINAL = 3.35e6   # W
    V_ENTRADA = 4.0   # m/s
    V_NOMINAL = 9.8   # m/s
    V_CORTE = 25.0   # m/s
    CT = 8.0 / 9.0  # [O1] mesmo valor do modelo oficial do IEA37

    # Vento  [O4] rosa oficial do IEA37, velocidade constante
    VEL_VENTO_LIVRE = 9.8

    # direcao = de onde o vento vem (0 = norte, sentido horário)
    WIND_ROSE = [
        {"direcao": 0.0,   "frequencia": 0.025},
        {"direcao": 22.5,  "frequencia": 0.024},
        {"direcao": 45.0,  "frequencia": 0.029},
        {"direcao": 67.5,  "frequencia": 0.036},
        {"direcao": 90.0,  "frequencia": 0.063},
        {"direcao": 112.5, "frequencia": 0.065},
        {"direcao": 135.0, "frequencia": 0.100},
        {"direcao": 157.5, "frequencia": 0.122},
        {"direcao": 180.0, "frequencia": 0.063},
        {"direcao": 202.5, "frequencia": 0.038},
        {"direcao": 225.0, "frequencia": 0.039},
        {"direcao": 247.5, "frequencia": 0.083},
        {"direcao": 270.0, "frequencia": 0.213},
        {"direcao": 292.5, "frequencia": 0.046},
        {"direcao": 315.0, "frequencia": 0.032},
        {"direcao": 337.5, "frequencia": 0.022},
    ]

    # Esteira
    WAKE_DECAY = 0.04   # k de Jensen (offshore)
    K_GAUSS = 0.0324555   # k* do gaussiano do IEA37 (TI = 7,5%)

    # AG  [O5, O7e] todos os parâmetros declarados
    POP_SIZE = 50
    ORCAMENTO = 10000  # avaliações de AEP por execução (todos os métodos)
    CXPB = 0.9  # prob. de cruzamento por par
    MUTPB = 0.5   # prob. de mutação por indivíduo
    SIGMA = ROTOR_DIAMETER  # desvio da mutação gaussiana (m)
    INDPB = 2.0 / N_TURBINAS  # prob. de mutação por gene
    TORNEIO = 3
    ELITISMO = 1    # indivíduos reinseridos por geração

    # Restrições  [O7d] penalidade adimensional, mu em GWh
    MU_PENALIDADE = 100.0

    # Experimentos  [O5]
    N_SEMENTES = int(os.environ.get("N_SEMENTES", 30))


CFG = Config()

DIRECOES = np.array([c["direcao"] for c in CFG.WIND_ROSE])
FREQ = np.array([c["frequencia"] for c in CFG.WIND_ROSE])
R_ROTOR = CFG.ROTOR_DIAMETER / 2
HORAS_ANO = 8760.0

# AEP sem esteira: todas as turbinas na potência nominal (v livre = v nominal)
AEP_SEM_ESTEIRA = CFG.N_TURBINAS * CFG.P_NOMINAL * HORAS_ANO / 1e9  # GWh


# IEA TASK 37 - 36 TURBINAS
# [Layout-base oficial (anéis concêntricos), do arquivo
# iea37-ex36.yaml do repositório. AEP publicado com o modelo gaussiano:
# 737883.09851 MWh.

LAYOUT_BASE = np.array([
    [0., 666.6667, 206.0113, -539.3447, -539.3447, 206.0113, 1333.3333, 1154.7005,
     666.6667, 0., -666.6667, -1154.7005, -1333.3333, -1154.7005, -666.6667, 0.,
     666.6667, 1154.7005, 2000., 1879.3852, 1532.0889, 1000., 347.2964, -347.2964,
     -1000., -1532.0889, -1879.3852, -2000., -1879.3852, -1532.0889, -1000., -347.2964,
     347.2964, 1000., 1532.0889, 1879.3852],
    [0., 0., 634.0377, 391.8568, -391.8568, -634.0377, 0., 666.6667,
     1154.7005, 1333.3333, 1154.7005, 666.6667, 0., -666.6667, -1154.7005, -1333.3333,
     -1154.7005, -666.6667, 0., 684.0403, 1285.5752, 1732.0508, 1969.6155, 1969.6155,
     1732.0508, 1285.5752, 684.0403, 0., -684.0403, -1285.5752, -1732.0508, -1969.6155,
     -1969.6155, -1732.0508, -1285.5752, -684.0403]]).T

AEP_BASE_PUBLICADO = 737883.09851  # MWh

# AEP publicado por direção (MWh), mesmo arquivo
AEP_BASE_POR_DIRECAO = np.array([
    20031.56539, 18948.56110, 22909.44283, 27563.57816, 39052.27825, 49767.57168,
    78998.07872, 96321.85228, 50479.54479, 29779.76444, 30833.38985, 63049.88078,
    132664.17490, 34943.30742, 25299.19167, 17240.91625])

# Layout usado como "referência" no V2. ATENÇÃO: é o layout OTIMIZADO pelo
# participante 2 no estudo de caso 1 (iea37-par2-opt36.yaml), e não o
# layout-base. Mantido aqui como um resultado publicado para comparação.
IEA37_PAR2_X = np.array([
    129.2666, 424.4761, 288.6724, -316.8422, -888.5053, -4.5669, 1003.5667, 1383.4018,
    1179.3293, 425.3169, -191.6476, -617.6457, -1040.7934, -1293.9440, -1186.9600, -681.0106,
    -108.3790, 592.0039, 1576.0103, 1949.5042, 1769.9710, 1650.5371, 963.9456, 546.1972,
    -79.6442, -768.4397, -892.9008, -1669.1876, -1810.0765, -1957.0104, -1854.8843, -1344.4681,
    -847.0086, 14.5106, 712.6903, 1195.6430])
IEA37_PAR2_Y = np.array([
    152.5858, -276.8370, 604.7557, 734.3730, -139.8509, -818.5138, -647.0503, -76.2505,
    822.0343, 1312.1774, 1448.7001, 1181.1992, 891.8828, 27.8881, -602.5379, -963.0291,
    -1332.1143, -1186.2792, -1028.9417, -446.5797, 434.8577, 1129.4810, 1673.9900, 1906.1834,
    1998.4136, 1838.1814, 1580.5473, 1038.2410, 373.9837, -412.4445, -747.9334, -1480.6774,
    -1811.7882, -1999.9474, -1868.7088, -1582.2998])
layout_par2 = np.column_stack((IEA37_PAR2_X, IEA37_PAR2_Y))

# Parques de 16 e 64 turbinas do mesmo estudo de caso (item 1 de v5_itens.py):
# layout-base, AEP publicado e layout do participante 2 vêm de iea37_casos.py,
# gerado a partir dos arquivos .yaml do repositório oficial.
if CFG.N_TURBINAS != 36:
    from iea37_casos import CASOS as _CASOS
    _c = _CASOS[CFG.N_TURBINAS]
    LAYOUT_BASE = _c["base"]
    AEP_BASE_PUBLICADO = _c["aep_base_mwh"]
    AEP_BASE_POR_DIRECAO = _c["aep_base_por_direcao_mwh"]
    layout_par2 = _c["participantes"][2]["layout"]


# BENCHMARK

BENCHMARK = {
    "nome": "IEA Wind Task 37, casos 1-2, 36 turbinas",
    "fronteira": f"círculo de raio {CFG.R_FRONTEIRA:.0f} m",
    "n_turbinas": CFG.N_TURBINAS,
    "rotor_diameter": CFG.ROTOR_DIAMETER,
    "distancia_minima": CFG.D_MIN,
    "turbina": "IEA37 3,35 MW (4 / 9,8 / 25 m/s)",
    "vento": f"{CFG.VEL_VENTO_LIVRE} m/s, {len(DIRECOES)} direções",
    "AEP_sem_esteira_GWh": round(AEP_SEM_ESTEIRA, 2),
}


def mostrar_benchmark():

    print("=" * 50)
    print("BENCHMARK")
    print("=" * 50)

    for chave, valor in BENCHMARK.items():
        print(f"{chave}: {valor}")


if __name__ == "__main__":  # [V4] não imprime ao ser importado
    mostrar_benchmark()

EXPERIMENTO = {
    "versao": "V3",
    "wake_models": "Jensen (centro), Jensen (área/Katić), Gaussiano (IEA37)",
    "otimizador": "DEAP",
    "wind_rose": "IEA37 16 direções",
    "data": "2026",
}

"""
Representação geométrica do layout.

Cada indivíduo é um conjunto de coordenadas das turbinas dentro da área
disponível, agora um círculo de raio R_FRONTEIRA [O4].
A geração aleatória segue a mesma ideia do V2 (sorteio com rejeição dos
pontos que violam D_MIN), que é uma amostragem de disco de Poisson [E3].
"""


def gerar_layout_aleatorio(rng=None):

    rng = np.random.default_rng() if rng is None else rng

    layout = []

    tentativas_max = 100000

    while len(layout) < CFG.N_TURBINAS:

        # sorteio uniforme no círculo
        r = CFG.R_FRONTEIRA * np.sqrt(rng.random())
        a = 2 * np.pi * rng.random()

        nova_turbina = np.array([r * np.cos(a), r * np.sin(a)])

        valido = True

        for turbina in layout:

            if np.linalg.norm(nova_turbina - turbina) < CFG.D_MIN:
                valido = False
                break

        if valido:
            layout.append(nova_turbina)

        tentativas_max -= 1

        if tentativas_max <= 0:
            raise RuntimeError("Não foi possível gerar layout viável.")

    return np.array(layout)


"""
Funções geométricas e diagnóstico de restrições.
"""


def matriz_distancias(layout):
    """Matriz completa de distâncias entre turbinas (vetorizada)."""

    dif = layout[:, None, :] - layout[None, :, :]

    return np.sqrt((dif ** 2).sum(-1))


def contar_violacoes(layout):
    """Lista de pares que violam D_MIN e de turbinas fora da fronteira."""

    violacoes = []

    dist = matriz_distancias(layout)
    n = len(layout)

    for i in range(n):
        for j in range(i + 1, n):
            if dist[i, j] < CFG.D_MIN:
                violacoes.append({"tipo": "distancia", "turbina_i": i,
                                  "turbina_j": j, "distancia": dist[i, j]})

    raio = np.hypot(layout[:, 0], layout[:, 1])
    # tolerância de 1 cm: as coordenadas publicadas do IEA37 têm 4 casas
    for i in np.where(raio > CFG.R_FRONTEIRA + 0.01)[0]:
        violacoes.append({"tipo": "fronteira", "turbina_i": int(i),
                          "turbina_j": None, "distancia": raio[i]})

    return violacoes


def violacoes_adimensionais(layout):
    """[O7c, O7d] Soma quadrática das violações, com distâncias divididas
    por D. Retorna (espaçamento, fronteira)."""

    dist = matriz_distancias(layout)
    iu = np.triu_indices(len(layout), 1)
    v_esp = np.clip((CFG.D_MIN - dist[iu]) / CFG.ROTOR_DIAMETER, 0, None)

    raio = np.hypot(layout[:, 0], layout[:, 1])
    v_fr = np.clip((raio - CFG.R_FRONTEIRA) / CFG.ROTOR_DIAMETER, 0, None)

    return float((v_esp ** 2).sum()), float((v_fr ** 2).sum())


def layout_viavel(layout, tol=1e-9):

    v_esp, v_fr = violacoes_adimensionais(layout)

    return v_esp <= tol and v_fr <= tol


"""
Modelo de Wake de Jensen (Park).

Referências: Jensen (1983); Katić et al. (1986).

[O1] O déficit agora inclui o fator 1 - sqrt(1 - C_T). No V2 esse fator
tinha sido removido, o que equivale a C_T = 1 (indução a = 0,5).
"""


def jensen_deficit(distancia_downwind, rotor_diameter, k, ct=CFG.CT):
    """Déficit de velocidade de Jensen no eixo da esteira."""

    r0 = rotor_diameter / 2

    return (1 - np.sqrt(1 - ct)) / (1 + k * distancia_downwind / r0) ** 2


def raio_wake(distancia_downwind, rotor_diameter, k):
    """Raio da esteira segundo o modelo de Jensen."""

    r0 = rotor_diameter / 2

    return r0 + k * distancia_downwind


"""
Referencial do vento.

Convenção meteorológica do IEA37: a direção é aquela DE ONDE o
vento vem, 0° = norte (+y), sentido horário. O vento, portanto, sopra no
sentido do vetor  w = -(sen θ, cos θ).
No V2 a direção era tratada como ângulo matemático (0° = leste,
anti-horário) e como sentido PARA ONDE o vento sopra.

 Em vez de laços sobre i, j e direção, as distâncias são calculadas de
uma vez em matrizes n_d x N x N.
"""


def vetor_vento(direcao):
    """Vetor unitário do sentido em que o vento sopra."""

    theta = np.radians(direcao)

    return -np.array([np.sin(theta), np.cos(theta)])


def referencial_vento(layout, direcoes=DIRECOES):
    """Retorna s e t com shape (n_d, N, N).

    s[d, i, j]: distância a jusante da turbina i em relação à turbina j
    t[d, i, j]: afastamento lateral (com sinal) de i em relação ao eixo da
                esteira de j
    """

    w = vetor_vento(np.asarray(direcoes))  # (2, n_d)
    wx, wy = w[0][:, None, None], w[1][:, None, None]

    dx = layout[:, 0][:, None] - layout[:, 0][None, :]   # dx[i, j] = x_i - x_j
    dy = layout[:, 1][:, None] - layout[:, 1][None, :]

    s = dx[None] * wx + dy[None] * wy
    t = -dx[None] * wy + dy[None] * wx

    return s, t


"""
Três formulações do déficit da turbina j sobre a turbina i.
Todas valem zero quando i não está a jusante de j (s <= 0).
"""


def deficit_jensen_centro(s, t):
    """Critério do V2: déficit integral se o CENTRO do rotor i está dentro
    do cone, zero caso contrário. Descontínuo na borda [O2]."""

    s_pos = np.where(s > 0, s, 0.0)
    rw = raio_wake(s_pos, CFG.ROTOR_DIAMETER, CFG.WAKE_DECAY)
    d = jensen_deficit(s_pos, CFG.ROTOR_DIAMETER, CFG.WAKE_DECAY)

    return np.where((s > 0) & (np.abs(t) <= rw), d, 0.0)


def area_sobreposta(rw, r, dist):
    """Área da interseção entre o círculo da esteira (raio rw) e o disco
    do rotor (raio r), com centros a uma distância dist. Aqui rw >= r."""

    dist = np.abs(dist)
    area = np.zeros(np.broadcast(rw, r, dist).shape)
    rw = np.broadcast_to(rw, area.shape)
    r = np.broadcast_to(r, area.shape)
    dist = np.broadcast_to(dist, area.shape)

    dentro = dist <= rw - r                 # rotor inteiro dentro da esteira
    area[dentro] = np.pi * r[dentro] ** 2

    parcial = (dist < rw + r) & ~dentro
    if parcial.any():
        d_, a1, a2 = dist[parcial], rw[parcial], r[parcial]
        c1 = np.clip((d_ ** 2 + a1 ** 2 - a2 ** 2) / (2 * d_ * a1), -1, 1)
        c2 = np.clip((d_ ** 2 + a2 ** 2 - a1 ** 2) / (2 * d_ * a2), -1, 1)
        tri = 0.5 * np.sqrt(np.clip((-d_ + a1 + a2) * (d_ + a1 - a2)
                                    * (d_ - a1 + a2) * (d_ + a1 + a2), 0, None))
        area[parcial] = a1 ** 2 * np.arccos(c1) + a2 ** 2 * np.arccos(c2) - tri

    return area


def deficit_jensen_area(s, t):
    """[O2] Jensen com o déficit ponderado pela fração da área do rotor
    coberta pela esteira (Katić et al., 1986). Contínuo."""

    s_pos = np.where(s > 0, s, 0.0)
    rw = raio_wake(s_pos, CFG.ROTOR_DIAMETER, CFG.WAKE_DECAY)
    d = jensen_deficit(s_pos, CFG.ROTOR_DIAMETER, CFG.WAKE_DECAY)
    fracao = area_sobreposta(rw, R_ROTOR, t) / (np.pi * R_ROTOR ** 2)

    return np.where(s > 0, d * fracao, 0.0)


def deficit_gaussiano(s, t):
    """[F2, E4] Versão simplificada de Bastankhah & Porté-Agel usada como
    função objetivo oficial do IEA37."""

    s_pos = np.where(s > 0, s, 0.0)
    D = CFG.ROTOR_DIAMETER
    sigma = CFG.K_GAUSS * s_pos + D / np.sqrt(8.0)
    raiz = np.sqrt(np.clip(1.0 - CFG.CT / (8.0 * sigma ** 2 / D ** 2), 0, None))
    d = (1.0 - raiz) * np.exp(-0.5 * (t / sigma) ** 2)

    return np.where(s > 0, d, 0.0)


MODELOS = {
    "jensen_centro": deficit_jensen_centro,
    "jensen_area": deficit_jensen_area,
    "gaussiano": deficit_gaussiano,
}

NOMES_MODELO = {
    "jensen_centro": "Jensen (centro)",
    "jensen_area": "Jensen (área)",
    "gaussiano": "Gaussiano",
}

"""
Velocidades efetivas.

Superposição pela raiz da soma dos quadrados (Katić), na forma algébrica:
todos os déficits referidos à velocidade livre, a mesma do IEA37. A forma
recursiva referiria cada déficit à velocidade incidente na turbina a
montante e exigiria ordenar as turbinas na direção do vento.
[O1] delta_i <= 1 é mantido só como salvaguarda. Com C_T = 8/9 e D_MIN = 2D,
o déficit combinado máximo em configurações extremas é conferido por
`python v4_robustez.py deficit` (o código não conta se o limite foi acionado
durante a otimização).
"""


def velocidades_efetivas(layout, modelo="jensen_area", direcoes=DIRECOES,
                         velocidade_livre=CFG.VEL_VENTO_LIVRE):
    """Velocidade em cada turbina para cada direção, shape (n_d, N)."""

    s, t = referencial_vento(layout, direcoes)
    deficits = MODELOS[modelo](s, t)

    deficit_total = np.sqrt(np.sum(deficits ** 2, axis=-1))
    deficit_total = np.minimum(deficit_total, 1.0)

    return velocidade_livre * (1 - deficit_total)


"""
Modelo de potência.

[O10] Curva da turbina IEA37 de 3,35 MW: zero abaixo de 4 m/s, cúbica até
a nominal (9,8 m/s), constante até o corte (25 m/s). Substitui P = u^3.
"""


def potencia(u):

    p = np.where((u >= CFG.V_ENTRADA) & (u < CFG.V_NOMINAL),
                 CFG.P_NOMINAL * ((u - CFG.V_ENTRADA)
                                  / (CFG.V_NOMINAL - CFG.V_ENTRADA)) ** 3,
                 0.0)

    return np.where((u >= CFG.V_NOMINAL) & (u < CFG.V_CORTE), CFG.P_NOMINAL, p)


"""
Produção anual de energia.

[O10] Com velocidade livre única, a probabilidade conjunta p_ds reduz-se às
frequências direcionais f_d, e a energia é
    AEP = 8760 h * sum_d f_d * sum_i P(u_i,d)
"""


def aep_por_direcao(layout, modelo="jensen_area", direcoes=DIRECOES, freq=FREQ):
    """AEP de cada direção, em MWh."""

    u = velocidades_efetivas(layout, modelo, direcoes)

    return HORAS_ANO * freq * potencia(u).sum(axis=-1) / 1e6


def energia_total(layout, modelo="jensen_area", direcoes=DIRECOES, freq=FREQ):
    """AEP total do parque, em GWh (substitui a 'energia' adimensional do V2)."""

    return float(aep_por_direcao(layout, modelo, direcoes, freq).sum() / 1e3)


"""
Função objetivo do WFLOP com penalidade.

[O7d] Distâncias normalizadas por D, logo a penalidade é adimensional e
mu tem unidade de GWh.
[O7c] A fronteira também entra na penalidade.
"""


def penalidade(layout):

    v_esp, v_fr = violacoes_adimensionais(layout)

    return v_esp + v_fr


def fitness(layout, modelo="jensen_area", mu=CFG.MU_PENALIDADE):

    return energia_total(layout, modelo) - mu * penalidade(layout)


def avaliar_layout(layout, modelo="jensen_area"):
    """Avaliação completa de um layout. [O3] com unidade, eta e perda."""

    aep = energia_total(layout, modelo)
    pen = penalidade(layout)
    eta = aep / AEP_SEM_ESTEIRA

    return {
        "modelo": modelo,
        "aep_GWh": aep,
        "eta_%": 100 * eta,
        "perda_esteira_%": 100 * (1 - eta),
        "penalidade": pen,
        "violacoes": len(contar_violacoes(layout)),
    }


"""
Reparo de layouts inviáveis [E3].

Projeta na fronteira as turbinas que saíram do círculo e afasta os pares
mais próximos que D_MIN (cada turbina do par anda metade da distância que
falta), repetindo até não haver violações.
"""


def reparar_layout(layout, rng=None, max_iter=300, folga=1.001):

    rng = np.random.default_rng(0) if rng is None else rng
    xy = layout.copy()

    for _ in range(max_iter):

        raio = np.hypot(xy[:, 0], xy[:, 1])
        fora = raio > CFG.R_FRONTEIRA
        xy[fora] *= (CFG.R_FRONTEIRA / raio[fora])[:, None]

        dif = xy[:, None, :] - xy[None, :, :]
        dist = np.sqrt((dif ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)

        perto = dist < CFG.D_MIN
        if not perto.any():
            return xy, True

        # turbinas coincidentes: pequena perturbação para definir a direção
        coincidentes = np.where(dist.min(1) < 1e-6)[0]
        if len(coincidentes):
            xy[coincidentes] += rng.normal(0, 1.0, (len(coincidentes), 2))
            continue

        falta = np.where(perto, (CFG.D_MIN * folga - dist) / 2, 0.0)
        empurrao = (falta[..., None] * dif / dist[..., None]).sum(1)
        xy = xy + empurrao

    raio = np.hypot(xy[:, 0], xy[:, 1])
    fora = raio > CFG.R_FRONTEIRA
    xy[fora] *= (CFG.R_FRONTEIRA / raio[fora])[:, None]

    return xy, layout_viavel(xy)

# VALIDAÇÃO 

if __name__ == "__main__":

    calc = aep_por_direcao(LAYOUT_BASE, "gaussiano")

    validacao = pd.DataFrame({
        "direcao_graus": DIRECOES,
        "frequencia": FREQ,
        "AEP_publicado_MWh": AEP_BASE_POR_DIRECAO,
        "AEP_calculado_MWh": calc,
        "erro_relativo": calc / AEP_BASE_POR_DIRECAO - 1,
    })
    print(validacao.to_string(index=False))
    print(f"\nTotal: {calc.sum():.5f} MWh (publicado: {AEP_BASE_PUBLICADO} MWh), "
          f"erro relativo {calc.sum() / AEP_BASE_PUBLICADO - 1:.2e}")
    validacao.to_csv("tabelas/validacao_iea37.csv", index=False)

    # Layout-base e layout do participante 2 (o "referência" do V2) nos 3 modelos
    for nome, xy in [("IEA37 base", LAYOUT_BASE), ("IEA37 par2 (otimizado)", layout_par2)]:
        for m in MODELOS:
            r = avaliar_layout(xy, m)
            print(f"{nome:24s} {NOMES_MODELO[m]:16s} AEP = {r['aep_GWh']:7.2f} GWh  "
                  f"eta = {r['eta_%']:5.2f}%  violações = {r['violacoes']}")
    print(f"AEP sem esteira: {AEP_SEM_ESTEIRA:.2f} GWh")


# CONFERÊNCIA DAS CONTAS DO PARECER  [O1, O2]


if __name__ == "__main__":

    D = CFG.ROTOR_DIAMETER
    linhas = []
    for sD in [2, 3, 5, 7, 10]:
        d1 = jensen_deficit(sD * D, D, CFG.WAKE_DECAY, ct=1.0)
        d89 = jensen_deficit(sD * D, D, CFG.WAKE_DECAY)
        linhas.append({"s/D": sD, "delta (CT=1, V2)": d1, "(1-delta)^3 (CT=1)": (1 - d1) ** 3,
                       "delta (CT=8/9)": d89, "(1-delta)^3 (CT=8/9)": (1 - d89) ** 3})
    tab_ct = pd.DataFrame(linhas)
    print(tab_ct.round(3).to_string(index=False))
    tab_ct.round(4).to_csv("tabelas/deficit_ct.csv", index=False)

    # Fila de turbinas espaçadas de 2D: déficit combinado (soma dos quadrados)
    print("\nFila alinhada com espaçamento 2D (déficit combinado na k-ésima turbina):")
    for ct in [1.0, CFG.CT]:
        combinados = []
        for k in range(2, 6):
            dist = 2 * D * np.arange(1, k)
            combinados.append(np.sqrt(np.sum(jensen_deficit(dist, D, CFG.WAKE_DECAY, ct) ** 2)))
        print(f"  CT = {ct:.3f}: " + ", ".join(f"turbina {k}: {v:.3f}"
                                              for k, v in zip(range(2, 6), combinados)))

    # Salto na borda do cone a 5D
    rw5 = raio_wake(5 * D, D, CFG.WAKE_DECAY)
    print(f"\nA 5D: R_w = {rw5 / D:.2f} D; salto do critério de centro = "
          f"{jensen_deficit(5 * D, D, CFG.WAKE_DECAY, 1.0):.3f} (CT=1) e "
          f"{jensen_deficit(5 * D, D, CFG.WAKE_DECAY):.3f} (CT=8/9)")


# DEAP - FITNESS E INDIVÍDUO

if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))

if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


# DEAP - CONVERSÕES

def criar_individuo(rng):

    layout = gerar_layout_aleatorio(rng)

    return creator.Individual(layout.flatten().tolist())


def individuo_para_layout(individuo):

    return np.array(individuo, dtype=float).reshape(CFG.N_TURBINAS, 2)


# DEAP - OPERADORES  [O7a, E2]

# um_ponto       : operador do V2 (tools.cxOnePoint). O corte pode cair entre
#                  x_i e y_i e troca "as primeiras k turbinas", que não têm
#                  relação espacial entre si.
# troca_turbinas : cada turbina (par x, y inteiro) vem de um dos pais com
#                  probabilidade 0,5 (uniforme por turbina).
# sbx            : SBX limitado ao domínio (tools.cxSimulatedBinaryBounded).


def cx_troca_turbinas(ind1, ind2, indpb=0.5):

    for i in range(0, len(ind1), 2):
        if random.random() < indpb:
            ind1[i:i + 2], ind2[i:i + 2] = ind2[i:i + 2], ind1[i:i + 2]

    return ind1, ind2


def limitar_dominio(individuo):
    """[O7c] Mantém as coordenadas dentro do quadrado que contém o círculo
    (a fronteira circular é tratada pelo reparo ou pela penalidade)."""

    for i in range(len(individuo)):
        individuo[i] = float(np.clip(individuo[i], -CFG.R_FRONTEIRA, CFG.R_FRONTEIRA))

    return individuo


def montar_toolbox(operador="troca_turbinas"):

    toolbox = base.Toolbox()

    if operador == "um_ponto":
        toolbox.register("mate", tools.cxOnePoint)
    elif operador == "troca_turbinas":
        toolbox.register("mate", cx_troca_turbinas)
    elif operador == "sbx":
        toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=15.0,
                         low=-CFG.R_FRONTEIRA, up=CFG.R_FRONTEIRA)
    else:
        raise ValueError(operador)

    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=CFG.SIGMA, indpb=CFG.INDPB)
    toolbox.register("select", tools.selTournament, tournsize=CFG.TORNEIO)

    return toolbox


# DEAP - AVALIAÇÃO

def avaliar_individuos(individuos, modelo, restricao, mu, melhor, rng,
                       direcoes=DIRECOES, freq=FREQ):  # [V4] rosa opcional (E5)
    """Avalia a lista de indivíduos, atualiza o melhor layout VIÁVEL já
    visto e retorna o número de avaliações.

    restricao = "reparo": o filho é reparado e o layout reparado volta para
                o cromossomo (lamarckiano);
    restricao = "penalidade": F = AEP - mu * (violações adimensionais).
    """

    for ind in individuos:

        layout = individuo_para_layout(ind)

        if restricao == "reparo" and not layout_viavel(layout):
            layout, _ = reparar_layout(layout, rng)
            ind[:] = layout.ravel().tolist()

        aep = energia_total(layout, modelo, direcoes, freq)
        pen = penalidade(layout)
        ind.fitness.values = (aep - mu * pen,)

        if pen <= 1e-9 and aep > melhor["aep"]:
            melhor["aep"] = aep
            melhor["layout"] = layout.copy()

    return len(individuos)


# DEAP - EXECUÇÃO

# eaSimple substitui toda a população pela prole; o HallOfFame só
# guarda o melhor, sem reinseri-lo. Aqui o laço de gerações é escrito
# explicitamente para ter elitismo real: os ELITISMO melhores da geração
# anterior substituem os piores filhos.


def executar_ag_deap(semente, modelo="jensen_area", operador="troca_turbinas",
                     elitismo=CFG.ELITISMO, restricao="reparo",
                     mu=CFG.MU_PENALIDADE, orcamento=CFG.ORCAMENTO,
                     pop_size=CFG.POP_SIZE,
                     direcoes=DIRECOES, freq=FREQ):  # [V4] rosa opcional (E5)

    random.seed(semente)
    rng = np.random.default_rng(semente)
    toolbox = montar_toolbox(operador)
    t0 = time.time()

    populacao = [criar_individuo(rng) for _ in range(pop_size)]
    melhor = {"aep": -np.inf, "layout": None}
    n_aval = avaliar_individuos(populacao, modelo, restricao, mu, melhor, rng,
                                direcoes, freq)

    historico = []

    def registrar(geracao):
        fits = [ind.fitness.values[0] for ind in populacao]
        viaveis = [layout_viavel(individuo_para_layout(ind)) for ind in populacao]
        historico.append({"geracao": geracao, "avaliacoes": n_aval,
                          "melhor_aep_viavel": melhor["aep"],
                          "fitness_max": np.max(fits), "fitness_medio": np.mean(fits),
                          "fracao_viavel": np.mean(viaveis)})

    registrar(0)
    geracao = 0

    while n_aval < orcamento:

        geracao += 1

        filhos = [toolbox.clone(ind) for ind in toolbox.select(populacao, len(populacao))]

        for f1, f2 in zip(filhos[::2], filhos[1::2]):
            if random.random() < CFG.CXPB:
                toolbox.mate(f1, f2)
                del f1.fitness.values
                del f2.fitness.values

        for f in filhos:
            if random.random() < CFG.MUTPB:
                toolbox.mutate(f)
                limitar_dominio(f)
                del f.fitness.values

        invalidos = [f for f in filhos if not f.fitness.valid]
        n_aval += avaliar_individuos(invalidos, modelo, restricao, mu, melhor, rng,
                                     direcoes, freq)

        if elitismo:
            elite = [toolbox.clone(ind) for ind in tools.selBest(populacao, elitismo)]
            filhos.sort(key=lambda ind: ind.fitness.values[0])
            filhos[:elitismo] = elite

        populacao = filhos
        registrar(geracao)

    return {
        "aep": melhor["aep"],
        "layout": melhor["layout"],
        "historico": pd.DataFrame(historico),
        "n_aval": n_aval,
        "tempo": time.time() - t0,
    }


# COMPARADORES  [E1, O3, O8]

def busca_aleatoria(semente, orcamento=CFG.ORCAMENTO, modelos=tuple(MODELOS)):
    """Sorteia `orcamento` layouts viáveis e guarda o melhor em cada modelo
    (as mesmas amostras são avaliadas nos três modelos)."""

    rng = np.random.default_rng(semente)
    melhor = {m: {"aep": -np.inf, "layout": None} for m in modelos}

    for _ in range(orcamento):
        layout = gerar_layout_aleatorio(rng)
        for m in modelos:
            aep = energia_total(layout, m)
            if aep > melhor[m]["aep"]:
                melhor[m] = {"aep": aep, "layout": layout}

    return melhor


def subida_encosta(semente, modelo="jensen_area", orcamento=CFG.ORCAMENTO,
                   sigma=CFG.SIGMA, layout_inicial=None,
                   direcoes=DIRECOES, freq=FREQ):  # [V4] rosa opcional (E5)
    """Busca local: move uma turbina sorteada (deslocamento gaussiano) e
    aceita se o layout continuar viável e o AEP aumentar."""

    rng = np.random.default_rng(semente)
    layout = gerar_layout_aleatorio(rng) if layout_inicial is None else layout_inicial.copy()
    aep = energia_total(layout, modelo, direcoes, freq)
    historico = [aep]

    for _ in range(orcamento - 1):

        candidato = layout.copy()
        i = rng.integers(CFG.N_TURBINAS)
        candidato[i] += rng.normal(0, sigma, 2)

        raio = np.hypot(*candidato[i])
        if raio > CFG.R_FRONTEIRA:
            candidato[i] *= CFG.R_FRONTEIRA / raio

        d = np.hypot(*(candidato - candidato[i]).T)
        d[i] = np.inf
        if d.min() < CFG.D_MIN:
            historico.append(aep)
            continue

        aep_c = energia_total(candidato, modelo, direcoes, freq)
        if aep_c > aep:
            layout, aep = candidato, aep_c
        historico.append(aep)

    return {"aep": aep, "layout": layout, "historico": np.array(historico)}


def layouts_regulares(modelo="jensen_area", passos=90):
    """Grade quadrada (6x6 com 36 turbinas) e grade escalonada (fileiras alternadas deslocadas
    de meio espaçamento) com o maior espaçamento que cabe no círculo, na
    melhor rotação."""

    # [V7] lado da grade = raiz do número de turbinas (4, 6 ou 8); com 36 turbinas,
    # idêntico à versão anterior (grade 6x6).
    n = int(round(np.sqrt(CFG.N_TURBINAS)))
    c = (n - 1) / 2
    i, j = np.meshgrid(np.arange(n) - c, np.arange(n) - c)
    quadrada = np.c_[i.ravel(), j.ravel()]
    escalonada = quadrada.copy()
    escalonada[:, 0] += np.where((j.ravel() + c) % 2 == 1, 0.25, -0.25)

    saida = {}
    for nome, unidade, ang_max in [(f"Grade {n}x{n}", quadrada, 90), ("Escalonada", escalonada, 180)]:
        espac = CFG.R_FRONTEIRA / np.max(np.hypot(*unidade.T))
        melhor = (-np.inf, None, None)
        for ang in np.linspace(0, ang_max, passos, endpoint=False):
            a = np.radians(ang)
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            xy = (unidade * espac) @ rot.T
            aep = energia_total(xy, modelo)
            if aep > melhor[0]:
                melhor = (aep, xy, ang)
        saida[nome] = {"aep": melhor[0], "layout": melhor[1], "rotacao": melhor[2],
                       "espacamento_D": espac / CFG.ROTOR_DIAMETER}

    return saida


# EXPERIMENTOS  [E1, E2, E3]
# Cada execução é gravada em resultados/<exp>__<config>__<semente>.pkl.
# Se o Colab desconectar, basta rodar a célula de novo: as execuções já
# gravadas são puladas.


def lista_tarefas(n_sementes=CFG.N_SEMENTES):

    tarefas = []
    for s in range(n_sementes):
        # E1: métodos x modelos de esteira
        for m in MODELOS:
            tarefas.append(("E1", f"ag_{m}", s, dict(tipo="ag", modelo=m)))
            tarefas.append(("E1", f"hc_{m}", s, dict(tipo="hc", modelo=m)))
        tarefas.append(("E1", "aleat", s, dict(tipo="aleat")))
        # E2: operadores e elitismo (modelo de Jensen com área)
        for op in ["um_ponto", "troca_turbinas", "sbx"]:
            for el in [0, 1]:
                if op == "troca_turbinas" and el == 1:
                    continue  # igual a E1 ag_jensen_area
                tarefas.append(("E2", f"{op}_el{el}", s,
                                dict(tipo="ag", modelo="jensen_area", operador=op, elitismo=el)))
        # E3: penalidade (como no V2, agora adimensional) x reparo
        for mu in [1.0, 10.0, 100.0, 1000.0]:
            tarefas.append(("E3", f"pen_mu{mu:g}", s,
                            dict(tipo="ag", modelo="jensen_area", restricao="penalidade", mu=mu)))
    return tarefas


def executar_tarefa(exp, nome, semente, kw):

    arquivo = f"resultados/{exp}__{nome}__{semente}.pkl"
    if os.path.exists(arquivo):
        return arquivo

    kw = dict(kw)
    tipo = kw.pop("tipo")
    t0 = time.time()

    if tipo == "ag":
        r = executar_ag_deap(semente, **kw)
    elif tipo == "hc":
        r = subida_encosta(semente, kw["modelo"])
    elif tipo == "aleat":
        r = busca_aleatoria(semente)

    r["tempo_total"] = time.time() - t0
    tmp = arquivo + ".tmp"                 # [V4] gravação atômica
    with open(tmp, "wb") as f:
        pickle.dump(r, f)
    os.replace(tmp, arquivo)

    return arquivo


def rodar_experimentos(n_sementes=CFG.N_SEMENTES):

    tarefas = lista_tarefas(n_sementes)
    t0 = time.time()
    for k, tarefa in enumerate(tarefas):
        executar_tarefa(*tarefa)
        if k % 10 == 0:
            print(f"{k + 1}/{len(tarefas)}  {tarefa[0]} {tarefa[1]} semente {tarefa[2]}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)


def carregar_resultados(pasta="resultados"):

    linhas = []
    for arq in sorted(os.listdir(pasta)):
        if not arq.endswith(".pkl"):
            continue
        exp, cfg, sem = arq[:-4].split("__")
        with open(f"{pasta}/{arq}", "rb") as f:
            r = pickle.load(f)
        if cfg == "aleat":
            for m, v in r.items():
                if isinstance(v, dict):
                    linhas.append(dict(exp=exp, metodo="aleat", modelo=m, config=f"aleat_{m}",
                                       semente=int(sem), aep=v["aep"], layout=v["layout"],
                                       historico=None))
            continue
        if exp == "E1":
            metodo, modelo = cfg.split("_", 1)
        else:
            metodo, modelo = cfg, "jensen_area"
        linhas.append(dict(exp=exp, metodo=metodo, modelo=modelo, config=cfg,
                           semente=int(sem), aep=r["aep"], layout=r["layout"],
                           historico=r.get("historico")))
    return pd.DataFrame(linhas)


# ESTATÍSTICA 

def a12(x, y):
    """Vargha-Delaney: probabilidade de uma execução de X superar uma de Y."""

    x, y = np.asarray(x), np.asarray(y)
    maior = (x[:, None] > y[None, :]).sum()
    empate = (x[:, None] == y[None, :]).sum()

    return (maior + 0.5 * empate) / (len(x) * len(y))


def holm(p):
    """Correção de Holm para comparações múltiplas."""

    p = np.asarray(p, dtype=float)
    ordem = np.argsort(p)
    m = len(p)
    ajustado = np.empty(m)
    acumulado = 0.0
    for k, i in enumerate(ordem):
        acumulado = max(acumulado, (m - k) * p[i])
        ajustado[i] = min(acumulado, 1.0)
    return ajustado


def comparar_grupos(df, coluna, controle=None):
    """Kruskal-Wallis + Mann-Whitney aos pares (Holm) + A12."""

    grupos = {k: g["aep"].values for k, g in df.groupby(coluna)}
    h, p_kw = stats.kruskal(*grupos.values())
    nomes = list(grupos)
    pares = [(a, b) for i, a in enumerate(nomes) for b in nomes[i + 1:]
             if controle is None or controle in (a, b)]
    linhas = []
    for a, b in pares:
        p = stats.mannwhitneyu(grupos[a], grupos[b], alternative="two-sided").pvalue
        linhas.append(dict(A=a, B=b, mediana_A=np.median(grupos[a]),
                           mediana_B=np.median(grupos[b]), A12=a12(grupos[a], grupos[b]), p=p))
    tabela = pd.DataFrame(linhas)
    tabela["p_holm"] = holm(tabela["p"].values)
    return h, p_kw, tabela


def resumo(df, por=("modelo", "metodo")):
    """[O3] AEP em GWh, eta, perda por esteira e ganho sobre o layout-base."""

    t = df.groupby(list(por))["aep"].agg(["mean", "std", "median", "max", "count"])
    t["eta_%"] = 100 * t["mean"] / AEP_SEM_ESTEIRA
    t["perda_esteira_%"] = 100 - t["eta_%"]
    base = np.array([energia_total(LAYOUT_BASE, m) for m in t.index.get_level_values(0)])
    t["ganho_sobre_base_%"] = 100 * (t["mean"] / base - 1)
    return t


# ANÁLISES PÓS-OTIMIZAÇÃO  [E4, O10]

def rosa_refinada(subdivisoes):
    """Divide cada setor de 22,5° em `subdivisoes` direções igualmente
    espaçadas, repartindo igualmente a frequência do setor."""

    passo = 22.5 / subdivisoes
    desloc = (np.arange(subdivisoes) - (subdivisoes - 1) / 2) * passo
    direcoes = (DIRECOES[:, None] + desloc[None, :]).ravel() % 360
    freq = np.repeat(FREQ / subdivisoes, subdivisoes)
    return direcoes, freq


def distancia_vizinho(layout):
    """Distância de cada turbina à mais próxima, em D."""

    d = matriz_distancias(layout)
    np.fill_diagonal(d, np.inf)
    return d.min(1) / CFG.ROTOR_DIAMETER


def fracao_na_fronteira(layout, tol=0.5):
    """Fração de turbinas a menos de tol*D da fronteira."""

    raio = np.hypot(layout[:, 0], layout[:, 1])
    return float(np.mean(raio >= CFG.R_FRONTEIRA - tol * CFG.ROTOR_DIAMETER))


# FIGURAS

def curva_ag(historico, grade):
    """[V4] Melhor AEP viável do AG em função das avaliações (função escada)."""
    x = historico["avaliacoes"].values
    y = historico["melhor_aep_viavel"].values
    idx = np.searchsorted(x, grade, side="right") - 1
    return np.where(idx >= 0, y[np.clip(idx, 0, None)], np.nan)


def curva_hc(historico, grade):
    """[V4] A subida de encosta grava o AEP atual após cada proposta."""
    h = np.asarray(historico)
    return h[np.clip(grade - 1, 0, len(h) - 1)]


def figura_convergencia(df, orcamento, nome_arquivo, modelos):
    """[V4] Mediana e faixa 10-90% do melhor AEP viável, AG e subida de encosta,
    numa grade comum de avaliações. df precisa das colunas config e historico."""
    grade = np.unique(np.linspace(50, orcamento, 400).astype(int))
    fig, axs = plt.subplots(1, len(modelos), figsize=(4.2 * len(modelos), 3.6), squeeze=False)
    for ax, m in zip(axs[0], modelos):
        for metodo, rot, cor in [("ag", "AG", "C0"), ("hc", "Subida de encosta", "C1")]:
            sub = df[df.config.str.startswith(f"{metodo}_{m}")]
            if sub.empty:
                continue
            f = curva_ag if metodo == "ag" else curva_hc
            Y = np.stack([f(h, grade) for h in sub.historico])
            ax.plot(grade, np.nanmedian(Y, 0), color=cor, lw=1.8, label=rot)
            ax.fill_between(grade, np.nanpercentile(Y, 10, 0), np.nanpercentile(Y, 90, 0),
                            color=cor, alpha=0.2)
        ax.set_title(NOMES_MODELO[m])
        ax.set_xlabel("avaliações")
        ax.grid(True, alpha=0.3)
    axs[0][0].set_ylabel("melhor AEP viável (GWh)")
    axs[0][0].legend()
    plt.tight_layout()
    salvar_figura(f"figuras/{nome_arquivo}.pdf")
    mostrar_figura()


def salvar_layout(layout, nome_arquivo, titulo, ax=None):

    novo = ax is None
    if novo:
        fig, ax = plt.subplots(figsize=(8, 8))

    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(CFG.R_FRONTEIRA * np.cos(th), CFG.R_FRONTEIRA * np.sin(th), "k-", lw=0.8)

    ax.scatter(layout[:, 0], layout[:, 1], color="royalblue", s=14, zorder=3)

    for (x, y) in layout:
        ax.add_patch(plt.Circle((x, y), CFG.D_MIN / 2, fill=False, alpha=0.4, lw=0.5))

    limite = 2200
    ax.set_xlim(-limite, limite)
    ax.set_ylim(-limite, limite)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(titulo, fontsize=9)

    if novo:
        formatar_eixos_pt(fig)
        idioma.traduzir_figura(fig)
        fig.savefig(nome_arquivo, format="pdf", dpi=600, facecolor="white")
        mostrar_figura()


def figura_deficit_lateral():
    """[O2] Perfil transversal de uma esteira nos três modelos."""

    D = CFG.ROTOR_DIAMETER
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    t = np.linspace(-2, 2, 801) * D
    for ax, sD in zip(axs, [5, 10]):
        s = np.full_like(t, sD * D)
        for m, estilo in zip(MODELOS, ["-", "--", ":"]):
            ax.plot(t / D, MODELOS[m](s, t), estilo, label=NOMES_MODELO[m])
        ax.set_xlabel("afastamento lateral $t/D$")
        ax.set_title(f"$s = {sD}D$")
        ax.grid(True, alpha=0.3)
    axs[0].set_ylabel(r"déficit $\delta_{ij}$")
    axs[0].legend(fontsize=8)
    plt.tight_layout()
    salvar_figura("figuras/deficit_lateral.pdf")
    mostrar_figura()

def registrar_ambiente(arquivo, verbose=True):
    """[V4] Grava e imprime as versões usadas (para a Seção de implementação)."""
    import platform
    import scipy
    import deap as _deap
    import matplotlib as _mpl
    linhas = [f"Python {platform.python_version()}", platform.platform()]
    linhas += [f"{mod.__name__} {getattr(mod, '__version__', '?')}"
               for mod in (np, pd, scipy, _deap, _mpl)]
    try:
        import py_wake
        linhas.append(f"py_wake {py_wake.__version__}")
    except ImportError:
        pass
    with open(arquivo, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    if verbose:
        print("\n".join(linhas))


def zipar(nome_zip, pastas):
    """[V4] Compacta as pastas sem depender do programa zip do sistema."""
    import zipfile
    with zipfile.ZipFile(nome_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for pasta in pastas:
            for raiz, _, arqs in os.walk(pasta):
                for a in sorted(arqs):
                    z.write(os.path.join(raiz, a))


# EXECUÇÃO COMPLETA

RODAR_EXPERIMENTOS = os.environ.get("RODAR_EXPERIMENTOS", "1") == "1"

if __name__ == "__main__" and RODAR_EXPERIMENTOS:

    figura_deficit_lateral()

    #referências determinísticas
    refs = {}
    for m in MODELOS:
        reg = layouts_regulares(m)
        refs[m] = {"IEA37 base": LAYOUT_BASE,
                   "IEA37 par2 (publicado)": layout_par2,
                   "Grade 6x6": reg["Grade 6x6"]["layout"],
                   "Escalonada": reg["Escalonada"]["layout"]}
    linhas = []
    for m in MODELOS:
        for nome, xy in refs[m].items():
            r = avaliar_layout(xy, m)
            linhas.append(dict(modelo=m, layout=nome, aep_GWh=r["aep_GWh"], eta_pct=r["eta_%"],
                               ganho_sobre_base_pct=100 * (r["aep_GWh"] / energia_total(LAYOUT_BASE, m) - 1)))
    tab_refs = pd.DataFrame(linhas)
    print(tab_refs.round(2).to_string(index=False))
    tab_refs.round(3).to_csv("tabelas/E1_referencias.csv", index=False)

    #execuções (demora: ~1-2 h com 30 sementes no Colab)
    rodar_experimentos()
    df = carregar_resultados()

    #E1: métodos x modelos
    e1 = df[df.exp == "E1"]
    t1 = resumo(e1)
    print(t1.round(2).to_string())
    t1.round(3).to_csv("tabelas/E1_resumo.csv")

    for m in MODELOS:
        h, p, pares = comparar_grupos(e1[e1.modelo == m], "metodo")
        print(f"\n{NOMES_MODELO[m]}: Kruskal-Wallis H = {h:.1f}, p = {p:.2e}")
        print(pares.round(4).to_string(index=False))
        pares.round(5).to_csv(f"tabelas/E1_testes_{m}.csv", index=False)

    ordem = ["aleat", "hc", "ag"]
    rotulo = {"aleat": "Busca aleatória", "hc": "Subida de encosta", "ag": "AG"}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, m in zip(axs, MODELOS):
        ax.boxplot([e1[(e1.modelo == m) & (e1.metodo == k)].aep.values for k in ordem])
        ax.set_xticks(range(1, len(ordem) + 1), [rotulo[k] for k in ordem], fontsize=8)
        for nome, estilo in [("IEA37 base", ":"), ("Grade 6x6", "--"), ("Escalonada", "-.")]:
            ax.axhline(energia_total(refs[m][nome], m), ls=estilo, color="0.4", lw=0.9, label=nome)
        ax.set_title(NOMES_MODELO[m])
        ax.set_ylabel("AEP (GWh)")
    axs[0].legend(fontsize=7)
    plt.tight_layout()
    salvar_figura("figuras/E1_boxplot.pdf")
    mostrar_figura()

    # convergência:AG e subida de encosta, por número de avaliações
    figura_convergencia(e1[e1.metodo.isin(["ag", "hc"])], CFG.ORCAMENTO,
                        "evolucao_fitness", tuple(MODELOS))

    #E2: operadores e elitismo
    e2 = pd.concat([df[df.exp == "E2"],
                    e1[e1.config == "ag_jensen_area"].assign(config="troca_turbinas_el1")])
    t2 = e2.groupby("config").aep.agg(["mean", "std", "median", "max"]).sort_values("median", ascending=False)
    print(t2.round(2).to_string())
    h, p, pares = comparar_grupos(e2, "config", controle="troca_turbinas_el1")
    print(f"\nE2 Kruskal-Wallis H = {h:.1f}, p = {p:.2e}")
    print(pares.round(4).to_string(index=False))
    t2.round(3).to_csv("tabelas/E2_resumo.csv")
    pares.round(5).to_csv("tabelas/E2_testes.csv", index=False)

    # -E3: penalidade x reparo
    e3 = pd.concat([df[df.exp == "E3"],
                    e1[e1.config == "ag_jensen_area"].assign(config="reparo")])
    t3 = e3.groupby("config").aep.agg(["mean", "std", "median", "max"])
    t3["frac_viavel_media"] = e3.groupby("config")["historico"].apply(
        lambda s: np.mean([h["fracao_viavel"].values[1:].mean() for h in s]))
    print(t3.round(3).to_string())
    t3.round(4).to_csv("tabelas/E3_resumo.csv")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    rot_e3 = {"pen_mu1": r"Penalidade, $\mu = 1$", "pen_mu10": r"Penalidade, $\mu = 10$",
              "pen_mu100": r"Penalidade, $\mu = 100$", "pen_mu1000": r"Penalidade, $\mu = 1\,000$",
              "reparo": "Reparo"}
    for c in ["pen_mu1", "pen_mu10", "pen_mu100", "pen_mu1000", "reparo"]:
        hs = [h for h in e3[e3.config == c].historico]
        n = min(len(h) for h in hs)
        y = np.stack([h["fracao_viavel"].values[:n] for h in hs])
        ax.plot(np.arange(n), y.mean(0), label=rot_e3[c])
    ax.set_xlabel("geração")
    ax.set_ylabel("fração média de indivíduos viáveis")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.93))  # entre o reparo (1) e mu = 1000
    plt.tight_layout()
    salvar_figura("figuras/E3_viabilidade.pdf")
    mostrar_figura()

    #E4: avaliação cruzada entre modelos
    linhas = []
    for m_opt in MODELOS:
        xs = e1[(e1.metodo == "ag") & (e1.modelo == m_opt)].layout
        for m_av in MODELOS:
            v = np.array([energia_total(xy, m_av) for xy in xs])
            linhas.append(dict(otimizado_com=m_opt, avaliado_com=m_av, aep_medio=v.mean(),
                               aep_dp=v.std(ddof=1)))
    for nome in ["IEA37 base", "Grade 6x6"]:
        for m_av in MODELOS:
            linhas.append(dict(otimizado_com=nome, avaliado_com=m_av,
                               aep_medio=energia_total(refs[m_av][nome], m_av), aep_dp=0.0))
    cruz = pd.DataFrame(linhas)
    print(cruz.pivot(index="otimizado_com", columns="avaliado_com", values="aep_medio").round(2).to_string())
    cruz.round(3).to_csv("tabelas/E4_avaliacao_cruzada.csv", index=False)

    #número de setores da rosa  [O10]
    linhas = []
    for sub in [1, 2, 4, 8, 15]:
        dirs, fr = rosa_refinada(sub)
        for m in MODELOS:
            xs = e1[(e1.metodo == "ag") & (e1.modelo == m)].layout
            v = np.mean([energia_total(xy, m, dirs, fr) for xy in xs])
            linhas.append(dict(modelo=m, n_direcoes=16 * sub, layout="AG (média)", aep=v))
            for nome in ["IEA37 base", "Grade 6x6"]:
                linhas.append(dict(modelo=m, n_direcoes=16 * sub, layout=nome,
                                   aep=energia_total(refs[m][nome], m, dirs, fr)))
    sens = pd.DataFrame(linhas)
    print(sens.pivot_table(index=["modelo", "layout"], columns="n_direcoes", values="aep").round(1).to_string())
    sens.round(3).to_csv("tabelas/sensibilidade_rosa.csv", index=False)

    #geometria (substitui "mais uniforme / menos regular")  [linha 535]
    linhas = []
    for cfg, g in e1[e1.metodo.isin(["ag", "hc"])].groupby("config"):
        nn = np.concatenate([distancia_vizinho(xy) for xy in g.layout])
        linhas.append(dict(layout=cfg, viz_mediana_D=np.median(nn), viz_p10_D=np.percentile(nn, 10),
                           frac_fronteira=np.mean([fracao_na_fronteira(xy) for xy in g.layout])))
    for nome, xy in refs["jensen_area"].items():
        nn = distancia_vizinho(xy)
        linhas.append(dict(layout=nome, viz_mediana_D=np.median(nn), viz_p10_D=np.percentile(nn, 10),
                           frac_fronteira=fracao_na_fronteira(xy)))
    geo = pd.DataFrame(linhas)
    print(geo.round(3).to_string(index=False))
    geo.round(4).to_csv("tabelas/geometria_layouts.csv", index=False)

    #layouts: referência x melhor AG (mesma função do V2)
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
    salvar_layout(LAYOUT_BASE, None, f"IEA37 base\n{virg(energia_total(LAYOUT_BASE, 'jensen_area'))} GWh (Jensen área)", axs[0])
    for ax, m in zip(axs[1:], MODELOS):
        g = e1[e1.config == f"ag_{m}"]
        best = g.loc[g.aep.idxmax()]
        salvar_layout(best.layout, None, f"AG — {NOMES_MODELO[m]}\n{virg(best.aep)} GWh", ax)
    for ax in axs:
        ax.set_xlabel("$x$ (m)")
    axs[0].set_ylabel("$y$ (m)")
    plt.tight_layout()
    salvar_figura("figuras/layouts.pdf")
    mostrar_figura()

    #AEP por direção: base x melhor AG (Jensen área)
    g = e1[e1.config == "ag_jensen_area"]
    best = g.loc[g.aep.idxmax()].layout
    fig, ax = plt.subplots(figsize=(7, 3.4))
    larg = 6
    ax.bar(DIRECOES - larg / 2, aep_por_direcao(LAYOUT_BASE, "jensen_area") / 1e3, larg, label="IEA37 base")
    ax.bar(DIRECOES + larg / 2, aep_por_direcao(best, "jensen_area") / 1e3, larg, label="Melhor AG")
    ax.set_xticks(DIRECOES[::2])
    ax.set_xlabel("direção de onde sopra o vento (°)")
    ax.set_ylabel("AEP (GWh)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    plt.tight_layout()
    salvar_figura("figuras/aep_por_direcao.pdf")
    mostrar_figura()

    #ambiente 
    registrar_ambiente("tabelas/ambiente.txt")

    try:
        from google.colab import files  # noqa: F401
        zipar("resultados_v3.zip", ["tabelas", "figuras"])
        files.download("resultados_v3.zip")
    except ImportError:
        pass


# ==================================================
def exportar_tabelas_tex():
    # Lê os CSVs de tabelas/ e gera, em tabelas_tex/, um arquivo .tex por
    # tabela, contendo só o ambiente tabular (booktabs). Legenda e \label ficam
    # no manuscrito. No preâmbulo do Overleaf: \usepackage{booktabs}
    # Uso no texto:
    #   \begin{table}[htbp]\centering
    #   \caption{...}\label{tab:e1}
    #   \input{tabelas_tex/tab_E1}
    #   \end{table}

    import os
    import numpy as np
    import pandas as pd

    os.makedirs("tabelas_tex", exist_ok=True)

    NOMES = {"jensen_centro": "Jensen (centro)", "jensen_area": "Jensen (área)",
             "gaussiano": "Gaussiano"}
    METODOS = {"aleat": "Busca aleatória", "hc": "Subida de encosta", "ag": "AG"}
    CONFIGS = {"troca_turbinas_el1": "Troca de turbinas, com elitismo",
               "troca_turbinas_el0": "Troca de turbinas, sem elitismo",
               "sbx_el1": "SBX, com elitismo", "sbx_el0": "SBX, sem elitismo",
               "um_ponto_el1": "Um ponto, com elitismo",
               "um_ponto_el0": "Um ponto, sem elitismo",
               "pen_mu1": r"Penalidade, $\mu = 1$", "pen_mu10": r"Penalidade, $\mu = 10$",
               "pen_mu100": r"Penalidade, $\mu = 100$", "pen_mu1000": r"Penalidade, $\mu = 1000$",
               "reparo": "Reparo"}


    def num(x, casas=2):
        """Número com vírgula decimal; p-valores pequenos viram < 10^-4."""
        if isinstance(x, str):
            return x
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "--"
        return f"{x:.{casas}f}".replace(".", ",")


    def cientifico(x):
        """-2.8e-12 -> $-2{,}8 \\times 10^{-12}$"""
        mant, exp = f"{x:.1e}".split("e")
        return f"${mant.replace('.', '{,}')} \\times 10^{{{int(exp)}}}$"


    def pval(p):
        return r"$< 10^{-4}$" if p < 1e-4 else num(p, 4)


    def salvar_tex(df, nome, alinhamento=None):
        """Escreve o tabular com booktabs, sem depender de jinja2."""
        alinhamento = alinhamento or "l" + "r" * (df.shape[1] - 1)
        linhas = [r"\begin{tabular}{" + alinhamento + "}", r"\toprule",
                  " & ".join(df.columns) + r" \\", r"\midrule"]
        for _, row in df.iterrows():
            linhas.append(" & ".join(str(v) for v in row.values) + r" \\")
        linhas += [r"\bottomrule", r"\end{tabular}"]
        with open(f"tabelas_tex/{nome}.tex", "w", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
        print(f"tabelas_tex/{nome}.tex")


    #validação (F2)
    v = pd.read_csv("tabelas/validacao_iea37.csv")
    salvar_tex(pd.DataFrame({
        r"Direção ($^\circ$)": [num(x, 1) for x in v.direcao_graus],
        "$f_d$": [num(x, 3) for x in v.frequencia],
        "AEP publicado (MWh)": [num(x, 2) for x in v.AEP_publicado_MWh],
        "AEP calculado (MWh)": [num(x, 2) for x in v.AEP_calculado_MWh],
        "Erro relativo": [cientifico(x) for x in v.erro_relativo]}), "tab_validacao")

    #déficit C_T = 1 x 8/9 (O1)
    d = pd.read_csv("tabelas/deficit_ct.csv")
    salvar_tex(pd.DataFrame({
        "$s/D$": d["s/D"].astype(int).astype(str),
        r"$\delta$ ($C_T = 1$)": [num(x, 3) for x in d.iloc[:, 1]],
        r"$(1-\delta)^3$ ($C_T = 1$)": [num(x, 3) for x in d.iloc[:, 2]],
        r"$\delta$ ($C_T = 8/9$)": [num(x, 3) for x in d.iloc[:, 3]],
        r"$(1-\delta)^3$ ($C_T = 8/9$)": [num(x, 3) for x in d.iloc[:, 4]]}), "tab_deficit_ct")

    #E1: métodos + referências, por modelo (O3)
    e1 = pd.read_csv("tabelas/E1_resumo.csv")
    ref = pd.read_csv("tabelas/E1_referencias.csv")
    linhas = []
    for m in ["jensen_centro", "jensen_area", "gaussiano"]:
        for k in ["aleat", "hc", "ag"]:
            r = e1[(e1.modelo == m) & (e1.metodo == k)].iloc[0]
            linhas.append([NOMES[m], METODOS[k], num(r["mean"]), num(r["std"]), num(r["median"]),
                           num(r["max"]), num(r["eta_%"]), num(r["ganho_sobre_base_%"])])
        for _, r in ref[ref.modelo == m].iterrows():
            linhas.append(["", r.layout, num(r.aep_GWh), "--", "--", "--", num(r.eta_pct),
                           num(r.ganho_sobre_base_pct)])
    salvar_tex(pd.DataFrame(linhas, columns=["Modelo", "Método/layout", "Média", "DP", "Mediana",
                                             "Melhor", r"$\eta$ (\%)", r"Ganho (\%)"]),
               "tab_E1", "llrrrrrr")

    #E1: testes estatísticos
    linhas = []
    for m in ["jensen_centro", "jensen_area", "gaussiano"]:
        t = pd.read_csv(f"tabelas/E1_testes_{m}.csv")
        for _, r in t.iterrows():
            linhas.append([NOMES[m], METODOS[r.A], METODOS[r.B], num(r.A12), pval(r.p_holm)])
    salvar_tex(pd.DataFrame(linhas, columns=["Modelo", "A", "B", r"$\hat{A}_{12}$", r"$p_{\mathrm{Holm}}$"]),
               "tab_E1_testes", "lllrr")

    # E2: operadores e elitismo
    t2 = pd.read_csv("tabelas/E2_resumo.csv")
    te = pd.read_csv("tabelas/E2_testes.csv")
    linhas = []
    for _, r in t2.iterrows():
        c = r.config
        if c == "troca_turbinas_el1":
            a, p = "--", "--"
        else:
            x = te[(te.A == c) | (te.B == c)].iloc[0]
            a12v = x.A12 if x.A == "troca_turbinas_el1" else 1 - x.A12
            a, p = num(a12v), pval(x.p_holm)
        linhas.append([CONFIGS[c], num(r["mean"]), num(r["std"]), num(r["median"]), num(r["max"]), a, p])
    salvar_tex(pd.DataFrame(linhas, columns=["Configuração", "Média", "DP", "Mediana", "Melhor",
                                             r"$\hat{A}_{12}$", r"$p_{\mathrm{Holm}}$"]), "tab_E2")

    #E3: penalidade x reparo
    t3 = pd.read_csv("tabelas/E3_resumo.csv")
    ordem = ["pen_mu1", "pen_mu10", "pen_mu100", "pen_mu1000", "reparo"]
    t3 = t3.set_index("config").loc[ordem].reset_index()
    salvar_tex(pd.DataFrame({
        "Tratamento": [CONFIGS[c] for c in t3.config],
        "Média": [num(x) for x in t3["mean"]], "DP": [num(x) for x in t3["std"]],
        "Mediana": [num(x) for x in t3["median"]], "Melhor": [num(x) for x in t3["max"]],
        r"Fração viável (\%)": [num(100 * x, 1) for x in t3.frac_viavel_media]}), "tab_E3")

    #E4: avaliação cruzada
    c = pd.read_csv("tabelas/E4_avaliacao_cruzada.csv")
    piv = c.pivot(index="otimizado_com", columns="avaliado_com", values="aep_medio")
    ordem_l = ["jensen_centro", "jensen_area", "gaussiano", "IEA37 base", "Grade 6x6"]
    rot_l = {"jensen_centro": "AG otimizado com Jensen (centro)", "jensen_area": "AG otimizado com Jensen (área)",
             "gaussiano": "AG otimizado com Gaussiano", "IEA37 base": "IEA37 base", "Grade 6x6": r"Grade $6\times6$"}
    colunas = ["jensen_centro", "jensen_area", "gaussiano"]
    salvar_tex(pd.DataFrame(
        [[rot_l[l]] + [num(piv.loc[l, m]) for m in colunas] for l in ordem_l],
        columns=["Layout"] + [NOMES[m] for m in colunas]), "tab_E4")

    #sensibilidade ao número de direções
    s = pd.read_csv("tabelas/sensibilidade_rosa.csv")
    piv = s.pivot_table(index=["modelo", "layout"], columns="n_direcoes", values="aep")
    linhas = []
    for m in ["jensen_centro", "jensen_area", "gaussiano"]:
        for l in ["IEA37 base", "Grade 6x6", "AG (média)"]:
            linhas.append([NOMES[m] if l == "IEA37 base" else "", l.replace("6x6", r"$6\times6$")]
                          + [num(x, 1) for x in piv.loc[(m, l)].values])
    salvar_tex(pd.DataFrame(linhas, columns=["Modelo", "Layout"] + [str(n) for n in piv.columns]),
               "tab_rosa", "ll" + "r" * len(piv.columns))

    # geometria
    g = pd.read_csv("tabelas/geometria_layouts.csv")
    rot_g = {f"{k}_{m}": f"{METODOS[k]} -- {NOMES[m]}" for k in ["ag", "hc"] for m in NOMES}
    salvar_tex(pd.DataFrame({
        "Layout": [rot_g.get(x, x).replace("6x6", r"$6\times6$") for x in g.layout],
        "Mediana ($D$)": [num(x) for x in g.viz_mediana_D],
        "P10 ($D$)": [num(x) for x in g.viz_p10_D],
        r"Na fronteira (\%)": [num(100 * x, 1) for x in g.frac_fronteira]}), "tab_geometria")

    #pacote para subir no Overleaf (figuras + tabelas)
    zipar("overleaf_v3.zip", ["figuras", "tabelas_tex"])
    print("\nGerado overleaf_v3.zip (pastas figuras/ e tabelas_tex/)")
    try:
        from google.colab import files
        files.download("overleaf_v3.zip")
    except ImportError:
        pass

if __name__ == "__main__" and RODAR_EXPERIMENTOS:
    exportar_tabelas_tex()
