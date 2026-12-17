"""
traduzir_tabelas.py --- versão em inglês (ponto decimal) das tabelas LaTeX geradas
pelos scripts (pasta de entrada), para o manuscrito da Renewable Energy.
Só troca rótulos e separador decimal; nenhum número é recalculado.

Uso:
    python script/traduzir_tabelas.py <pasta_tabelas_pt> <pasta_saida_en>
"""

import os
import re
import sys

# Frases em ordem (longas antes das curtas)
PT_EN = [
    ("Troca de turbinas, com elitismo", "Turbine swap, with elitism"),
    ("Troca de turbinas, sem elitismo", "Turbine swap, without elitism"),
    ("SBX, sem elitismo", "SBX, without elitism"),
    ("SBX, com elitismo", "SBX, with elitism"),
    ("Um ponto, com elitismo", "One-point, with elitism"),
    ("Um ponto, sem elitismo", "One-point, without elitism"),
    ("AG otimizado com Jensen (centro)", "GA optimized with Jensen (center)"),
    ("AG otimizado com Jensen (área)", "GA optimized with Jensen (area)"),
    ("AG otimizado com Gaussiano", "GA optimized with Gaussian"),
    ("Subida de encosta, otimizado c/", "HC, optimized with"),
    ("AG, otimizado c/", "GA, optimized with"),
    ("IEA37 par2 (publicado)", "IEA37 sub2 (published)"),
    ("Participante 2 (publicado)", "IEA37 sub2 (published)"),
    ("Participante 2 (16 dir.)", "IEA37 sub2 (16 dir.)"),
    ("Layout-base IEA37", "IEA37 baseline"),
    ("IEA37 base ", "IEA37 baseline "),
    ("IEA37 base&", "IEA37 baseline&"),
    ("Subida de encosta (16 dir.)", "HC (16 dir.)"),
    ("Subida de encosta (64 dir.)", "HC (64 dir.)"),
    ("Subida de encosta --", "HC --"),
    ("Subida de encosta", "Hill climbing"),
    ("Busca aleatória", "Random search"),
    ("SLSQP (gradiente)", "SLSQP (gradient)"),
    ("Grade 6x6", r"Grid $6\times6$"),
    ("Grade $", "Grid $"),
    ("Escalonada", "Staggered grid"),
    ("Jensen (centro)", "Jensen (center)"),
    ("Jensen (área)", "Jensen (area)"),
    ("Gaussiano", "Gaussian"),
    ("Penalidade", "Penalty"),
    ("Reparo", "Repair"),
    # cabeçalhos
    ("Método/layout", "Method/layout"),
    ("Método", "Method"),
    ("Modelo", "Model"),
    ("Configuração", "Configuration"),
    ("Tratamento", "Constraint handling"),
    ("Fração viável (\\%)", "Feasible fraction (\\%)"),
    ("AEP, 240 dir. (média)", "AEP, 240 dir. (mean)"),
    ("Ganho s/ base (\\%)", "Gain over baseline (\\%)"),
    ("Ganho médio (\\%)", "Mean gain (\\%)"),
    ("Ganho 240 dir. (\\%)", "Gain, 240 dir. (\\%)"),
    ("Ganho 720 dir. (\\%)", "Gain, 720 dir. (\\%)"),
    ("Ganho, 16 dir. (\\%)", "Gain, 16 dir. (\\%)"),
    ("Ganho, 240 dir. (\\%)", "Gain, 240 dir. (\\%)"),
    ("Ganho (\\%)", "Gain (\\%)"),
    ("Menor ganho (\\%)", "Lowest gain (\\%)"),
    ("Maior ganho (\\%)", "Highest gain (\\%)"),
    ("AEP otim./720 $-1$ (\\%)", "AEP opt./720 $-1$ (\\%)"),
    ("Rosa na otimização", "Optimization rose"),
    ("Rosas (A x B)", "Roses (A vs. B)"),
    ("Rosa (240 dir.)", "Rose (240 dir.)"),
    ("Rosa", "Rose"),
    ("Otimização", "Optimization"),
    ("Avaliação", "Evaluation"),
    ("B (A = SLSQP)", "B (A = SLSQP)"),
    ("Mediana AG", "GA median"),
    ("Mediana subida", "HC median"),
    ("Mediana (64 dir.)", "Median (64 dir.)"),
    ("Mediana (16 dir.)", "Median (16 dir.)"),
    ("Mediana ($D$)", "Median ($D$)"),
    ("Mediana", "Median"),
    ("Média A", "Mean A"),
    ("Média B", "Mean B"),
    ("Média", "Mean"),
    ("Melhor", "Best"),
    ("DP (240)", "SD (240)"),
    ("DP", "SD"),
    ("Na fronteira (\\%)", "At boundary (\\%)"),
    ("Repartição igual (\\%)", "Equal split (\\%)"),
    ("Repartição igual", "Equal split"),
    ("(AG $\\times$ subida)", "(GA vs. HC)"),
    ("(16 dir. $\\times$ 240 dir.)", "(16 vs. 240 dir.)"),
    ("AG (média)", "GA (mean)"),
    ("Comparação", "Comparison"),
    ("Margem", "Margin"),
    ("[IC 90\\%]", "[90\\% CI]"),
    ("[IC 95\\%]", "[95\\% CI]"),
    ("Equivalentes", "Equivalent"),
    ("aval.", "eval."),
    ("Layouts", "Layouts"),
]
PALAVRAS = [(r"& não &", "& no &"), (r"& sim &", "& yes &"),
            (r"& todos &", "& all &"), (r"& viáveis &", "& feasible &"),
            (r" x ", " vs. ")]


def traduzir(tex):
    # separador decimal: {,} em modo matemático e d,d em texto
    tex = tex.replace("{,}", ".")
    tex = re.sub(r"(\d),(\d)", r"\1.\2", tex)
    for pt, en in PT_EN:
        tex = tex.replace(pt, en)
    for pt, en in PALAVRAS:
        tex = tex.replace(pt, en)
    tex = re.sub(r"\$ a \$", "$ to $", tex)    # "5.8 a 14.9" -> "to"
    tex = re.sub(r"\bAG\b", "GA", tex)
    tex = re.sub(r"(\d) 000 eval\.", r"\1,000 eval.", tex)   # "10 000 eval." -> "10,000 eval."
    # IC "[a; b]" -> "[a, b]" (padrão em inglês, como no manuscrito)
    tex = re.sub(r"(\[[^\]\n]*?)\s*;\s*([^\]\n]*\])", r"\1, \2", tex)
    return tex


def main(entrada, saida):
    os.makedirs(saida, exist_ok=True)
    for nome in sorted(os.listdir(entrada)):
        if nome.endswith(".tex"):
            tex = open(os.path.join(entrada, nome), encoding="utf-8").read()
            open(os.path.join(saida, nome), "w", encoding="utf-8").write(traduzir(tex))
            print(nome)


if __name__ == "__main__":
    main(*sys.argv[1:3])
    
    
    
    
