# -*- coding: utf-8 -*-
"""
idioma.py --- textos das figuras em português (padrão) ou em inglês.

Com a variável de ambiente IEA37_LANG=en, as figuras são gravadas em inglês e
com ponto decimal (versão do manuscrito para a Renewable Energy). Os números
calculados não mudam: só os rótulos e o separador decimal.

    IEA37_LANG=en python script/v4_baseline.py      (Linux/macOS)
    set IEA37_LANG=en && python script\\v4_baseline.py   (Windows cmd)

Usado por v4_baseline.py (salvar_figura, virg, formatar_eixos_pt), por
v4_robustez.py (através de v4_baseline) e por v5_figuras.py.
"""

import os
import re

import matplotlib.text
import matplotlib.ticker

EN = os.environ.get("IEA37_LANG", "pt").strip().lower() == "en"

# Substituições aplicadas em ordem (frases longas antes das curtas).
_PT_EN = [
    ("Otimizado e avaliado com 16 direções", "Optimized and evaluated with 16 directions"),
    ("Otimizado com 16 direções, avaliado com 240", "Optimized with 16 directions, evaluated with 240"),
    ("Otimizado com 64 direções, avaliado com 240", "Optimized with 64 directions, evaluated with 240"),
    ("Direções na otimização → na avaliação", "Directions in optimization → in evaluation"),
    ("Direções usadas na otimização", "Directions used in optimization"),
    ("Ganho sobre o layout-base\ncom 720 direções (%)", "Gain over baseline\nat 720 directions (%)"),
    ("AEP de otimização sobre\nAEP com 720 dir. (%)", "Optimization AEP over\nAEP at 720 dir. (%)"),
    ("Ganho sobre o\nlayout-base (%)", "Gain over\nbaseline (%)"),
    ("Ganho sobre a base (%)", "Gain over baseline (%)"),
    ("Melhor viável com 16 dir.", "Best feasible at 16 dir."),
    ("Melhor viável com 240 dir.", "Best feasible at 240 dir."),
    ("Viola as restrições", "Violates constraints"),
    ("AG − subida de encosta (% do AEP)", "GA − hill climbing (% of AEP)"),
    ("AG melhor →", "GA better →"),
    ("melhor AEP viável (GWh)", "best feasible AEP (GWh)"),
    ("fração média de indivíduos viáveis", "mean fraction of feasible individuals"),
    ("direção de onde sopra o vento (°)", "wind direction (from, °)"),
    ("direções (soma por setor)", "directions (summed per sector)"),
    ("16 direções", "16 directions"),
    ("afastamento lateral", "lateral offset"),
    ("déficit", "deficit"),
    ("Busca aleatória", "Random search"),
    ("Subida de encosta", "Hill climbing"),
    ("subida de encosta", "hill climbing"),
    ("IEA37 base", "IEA37 baseline"),        # antes de "Layout-base IEA37"
    ("Layout-base IEA37", "IEA37 baseline"),
    ("Layout-base", "Baseline"),
    ("Grade 6x6", "6×6 grid"),
    ("Escalonada", "Staggered grid"),
    ("Jensen (centro)", "Jensen (center)"),
    ("Jensen (área)", "Jensen (area)"),
    ("Jensen área", "Jensen area"),
    ("Gaussiano", "Gaussian"),
    ("Penalidade", "Penalty"),
    ("Reparo", "Repair"),
    ("avaliações", "evaluations"),
    ("geração", "generation"),
    ("Melhor AG", "Best GA"),
    ("turbinas", "turbines"),
    ("(todos,", "(all,"),
    ("(viáveis,", "(feasible,"),
]


def traduzir(s):
    """Traduz um rótulo; números com vírgula decimal passam a ponto."""
    if not EN or not s:
        return s
    for pt, en in _PT_EN:
        s = s.replace(pt, en)
    s = re.sub(r"\bAG\b", "GA", s)
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    return s


def num(x, casas=1):
    """Número para rótulos: vírgula decimal (pt) ou ponto (en)."""
    t = f"{x:.{casas}f}"
    return t if EN else t.replace(".", ",")


def traduzir_figura(fig):
    """Traduz todos os textos fixos de uma figura (títulos, eixos, legendas,
    rótulos categóricos). Rótulos numéricos dos eixos são gerados pelo
    formatador no momento de gravar e não são tocados."""
    if not EN:
        return fig
    # Rótulos categóricos dos eixos (set_xticks com rótulos) ficam no FixedFormatter
    # e são recriados ao gravar: traduz a lista do formatador.
    for ax in fig.get_axes():
        for eixo in (ax.xaxis, ax.yaxis):
            f = eixo.get_major_formatter()
            if isinstance(f, matplotlib.ticker.FixedFormatter):
                f.seq = [traduzir(str(x)) for x in f.seq]
            elif isinstance(f, matplotlib.ticker.FuncFormatter):
                # matplotlib >= 3.5: set_xticks(..., labels) guarda os rótulos num
                # dicionário dentro de um functools.partial
                fn = getattr(f, "func", None)
                args = getattr(fn, "args", ())
                if args and isinstance(args[0], dict):
                    args[0].update({k: traduzir(str(v)) for k, v in args[0].items()})
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text()
        if s and re.search(r"[A-Za-zÀ-ú]", s):
            n = traduzir(s)
            if n != s:
                t.set_text(n)
    return fig
