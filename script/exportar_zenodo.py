"""Exporta os resultados brutos (resultados/*.pkl e casos/nN/resultados/*.pkl)
para formatos abertos, para arquivamento no Zenodo.

Uso (a partir da pasta do projeto, a mesma dos outros scripts):
    python script/exportar_zenodo.py

Gera a pasta zenodo/ com:
    runs.csv            uma linha por execução (metadados e AEP final)
    layouts.csv.gz      coordenadas finais de cada execução (uma linha por turbina)
    history_ga.csv.gz   histórico por geração do AG
    history_hc.csv.gz   histórico por avaliação da subida de encosta e do SLSQP
    summary_tables/     cópia dos CSV de tabelas/ e casos/nN/tabelas/

Não altera nem apaga nenhum arquivo original.
"""
import glob
import os
import pickle  
import re
import shutil

import numpy as np
import pandas as pd

SAIDA = "zenodo"
MODELO_EN = {"gaussiano": "gaussian", "jensen_area": "jensen_area", "jensen_centro": "jensen_center"}
METODO_EN = {"ag": "GA", "hc": "HC", "gr": "SLSQP", "aleat": "RS"}
CRUZ_EN = {"troca_turbinas": "turbine_swap", "um_ponto": "one_point", "sbx": "SBX"}
PADRAO = re.compile(r"^(ag|hc|gr)_(gaussiano|jensen_area|jensen_centro)(?:_r(\d+))?(?:_b(\d+))?$")


def interpretar(exp, config, n_turb):
    """Configuração da execução a partir do nome do arquivo."""
    d = dict(method=None, wake_model=None, crossover="turbine_swap", elitism=1,
             constraint_handling="repair", penalty_mu=np.nan, opt_rose_directions=16,
             budget=10000)
    if config == "aleat":
        d["method"] = "RS"
    elif (m := re.match(r"^(um_ponto|troca_turbinas|sbx)_el([01])$", config)):
        d.update(method="GA", wake_model="jensen_area", crossover=CRUZ_EN[m.group(1)],
                 elitism=int(m.group(2)))
    elif (m := re.match(r"^pen_mu([\d.]+)$", config)):
        d.update(method="GA", wake_model="jensen_area", constraint_handling="penalty",
                 penalty_mu=float(m.group(1)))
    elif (m := PADRAO.match(config)):
        d.update(method=METODO_EN[m.group(1)], wake_model=MODELO_EN[m.group(2)])
        if m.group(3):
            d["opt_rose_directions"] = int(m.group(3))
        if m.group(4):
            d["budget"] = int(m.group(4))
    else:
        raise ValueError(f"configuração não reconhecida: {exp}__{config}")
    if exp == "E6r64":
        d["opt_rose_directions"] = 64
    if d["method"] != "GA":
        d.update(crossover=None, elitism=np.nan, constraint_handling=None)
    # experimento no manuscrito
    if n_turb != 36:
        paper = "E7"
    elif exp == "E5":
        paper = "E5" if d["opt_rose_directions"] == 64 else "E9"
    else:
        paper = {"E1": "E1", "E2": "E2", "E3": "E3", "E6": "E6", "E6r64": "E8", "GR": "E10"}[exp]
    d["paper_experiment"] = paper
    return d


def _layout(L):
    return None if L is None else np.asarray(L, float).reshape(-1, 2)


def exportar():
    os.makedirs(SAIDA, exist_ok=True)
    pastas = [(36, "resultados")] + [(int(p.split("n")[-1]), f"{p}/resultados")
                                     for p in sorted(glob.glob("casos/n*"))]
    runs, lays, hga, hhc = [], [], [], []
    for n_turb, pasta in pastas:
        for arq in sorted(glob.glob(f"{pasta}/*.pkl")):
            exp, config, semente = os.path.basename(arq)[:-4].split("__")
            with open(arq, "rb") as f:
                r = pickle.load(f)  # arquivos gerados por este projeto
            base = interpretar(exp, config, n_turb)
            # a busca aleatória grava um resultado por modelo (mesmas amostras)
            itens = ([(MODELO_EN[m], v) for m, v in r.items() if isinstance(v, dict)]
                     if base["method"] == "RS" else [(base["wake_model"], r)])
            for modelo, v in itens:
                rid = f"N{n_turb}__{exp}__{config}" + (f"_{modelo}" if base["method"] == "RS" else "") \
                      + f"__{semente}"
                L = _layout(v.get("layout"))
                runs.append(dict(run_id=rid, n_turbines=n_turb, source_file=f"{pasta}/{os.path.basename(arq)}",
                                 file_prefix=exp, config=config, seed=int(semente),
                                 **{**base, "wake_model": modelo},
                                 final_aep_gwh=float(v["aep"]),
                                 n_evaluations=v.get("n_aval", r.get("n_aval", np.nan)),
                                 runtime_s=r.get("tempo_total", np.nan)))
                if L is not None:
                    lays += [dict(run_id=rid, turbine=i, x_m=x, y_m=y) for i, (x, y) in enumerate(L)]
                h = v.get("historico")
                if isinstance(h, pd.DataFrame):
                    h = h.rename(columns={"geracao": "generation", "avaliacoes": "evaluations",
                                          "melhor_aep_viavel": "best_feasible_aep_gwh",
                                          "fitness_max": "fitness_max", "fitness_medio": "fitness_mean",
                                          "fracao_viavel": "feasible_fraction"})
                    h.insert(0, "run_id", rid)
                    hga.append(h)
                elif h is not None and len(h):
                    hhc.append(pd.DataFrame({"run_id": rid, "evaluation": np.arange(1, len(h) + 1),
                                             "best_aep_gwh": np.asarray(h, float)}))
    pd.DataFrame(runs).to_csv(f"{SAIDA}/runs.csv", index=False)
    pd.DataFrame(lays).to_csv(f"{SAIDA}/layouts.csv.gz", index=False, float_format="%.6f")
    if hga:
        pd.concat(hga).to_csv(f"{SAIDA}/history_ga.csv.gz", index=False)
    if hhc:
        pd.concat(hhc).to_csv(f"{SAIDA}/history_hc.csv.gz", index=False)
    # tabelas-resumo (CSV) já calculadas pelos scripts
    for n_turb, pasta in [(36, "tabelas")] + [(int(p.split("n")[-1]), f"{p}/tabelas")
                                              for p in sorted(glob.glob("casos/n*"))]:
        dst = f"{SAIDA}/summary_tables/n{n_turb}"
        os.makedirs(dst, exist_ok=True)
        for f in glob.glob(f"{pasta}/*.csv"):
            shutil.copy2(f, dst)   
    df = pd.DataFrame(runs)
    print(f"{len(df)} execuções exportadas para {SAIDA}/")
    print(df.groupby(["n_turbines", "paper_experiment", "method"]).size().to_string())


if __name__ == "__main__":
    exportar()
