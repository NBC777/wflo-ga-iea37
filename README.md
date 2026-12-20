# How much of a wind farm layout gain comes from the optimizer?

Code and results for the study **"How much of the gain obtained with a genetic algorithm comes from the optimizer? Wake criterion and wind-rose discretization in IEA Wind Task 37 wind farm layout optimization"** by Gabriel Fernandes Thomaz, Ana Luísa de Matos Machado Cunha and Nancy Baygorrea (Universidade Estadual do Norte Fluminense Darcy Ribeiro, UENF, Brazil).

> **Status:** manuscript submitted for publication. The reference and DOI will be added here once available.

---

## The question behind this repository

Turbines in a wind farm steal wind from each other: each one leaves a slower, more turbulent wake behind it. Moving the turbines around (layout optimization) can reduce these losses, and genetic algorithms (GAs) are one of the most popular tools for the job.

When a paper reports "the GA increased the annual energy production (AEP) by 15%", how much of that number is really due to the GA? The same gain also depends on choices that are rarely discussed:

- **the wake model**, and small details of how it is coded (for example, whether a turbine counts as "in the wake" when only its centre is inside the wake cone);
- **how finely the wind rose is discretized** (how many wind directions are used to compute the AEP);
- **implementation details** of the GA, such as the crossover operator and how constraints are handled.

We tried to separate these effects in a controlled way, on a benchmark whose AEP is published and can be checked: Case Study 1 of [IEA Wind Task 37](https://github.com/byuflowlab/iea37-wflo-casestudies), with 16, 36 and 64 turbines.

## What we found, in short

All numbers below come from the runs behind this repository (30 runs per configuration, same evaluation budget for every method; the per-run results are archived at Zenodo, see [Data](#data)). The article gives the full results, statistics and caveats.

- With the 16-direction wind rose of the case, the GA and a simple hill climbing raised the AEP by **10-21%** over the baseline layout in the continuous wake models. With 36 turbines the two methods were statistically equivalent within ±1% of the AEP, even with five times the budget. A regular grid, only rotated, beat the mean of both in all three farm sizes under this rose.
- When the same layouts were re-evaluated with **240 directions**, the GA layouts kept only **-0.5% to 1.8%** of gain, and the hill-climbing layouts fell below the baseline.
- Optimizing directly with **64 directions** brought the gain back to **3.3-9.5%** (GA) and **2.9-5.4%** (hill climbing); finer roses added little for the GA.
- Under the refined evaluation, the GA outperformed hill climbing in all scenarios examined with the continuous wake models.
- For the published IEA37 layouts, the AEP with 16 directions showed no significant positive correlation with the AEP with 240 directions.
- Re-evaluated with the Gaussian model, layouts optimized with the "centre" criterion of the Jensen model lost **3.8-5.0%** relative to layouts optimized with the Gaussian model itself, against **0.8-1.2%** for the area-overlap version.

In this case, the wind-rose discretization weighed more on the estimated gain than the choice of optimizer.

---

## What is in the repository

```
wflo-ga-iea37/
├── README.md                  this file
├── CITATION.cff               how to cite
├── requirements.txt           Python dependencies (CPU only)
├── .gitignore
├── script/
│   ├── v4_baseline.py         wake models, AEP, GA (DEAP), hill climbing, random search; E1-E4
│   ├── v4_robustez.py         command-line runner: E1-E3 in parallel, E5, E6 and the checks
│   ├── v5_itens.py            E6 (30 seeds), E7 (16 and 64 turbines), E8, E9, E10 and the equivalence tests
│   ├── v5_figuras.py          summary figures and tables built from the saved CSV files
│   ├── iea37_casos.py         official data of the 16- and 64-turbine farms (do not edit)
│   ├── idioma.py              figure labels in Portuguese (default) or English
│   ├── traduzir_tabelas.py    English version of the LaTeX tables (labels and decimal point only)
│   └── exportar_zenodo.py     exports the raw results to open formats (CSV) for the Zenodo archive
├── tabelas/                   CSV results with full precision + software versions of each run
├── tabelas_tex/               LaTeX tables (Portuguese labels)
├── tabelas_tex_en/            the same tables in English (used in the article)
├── figuras/                   figures (PDF)
└── casos/
    ├── n16/                   16-turbine farm: tabelas/, tabelas_tex/, tabelas_tex_en/, figuras/
    └── n64/                   64-turbine farm: the same sub-folders
```

Two folders are **not** in the repository on purpose (see `.gitignore`):

- `iea37-wflo-casestudies/`: the official IEA37 repository, which you clone yourself (instructions below);
- `resultados/` and `casos/n*/resultados/`: one `.pkl` file per optimization run (1,980 runs in total), with the final layout and its history. These raw results are archived at Zenodo (see [Data](#data)).

A small note on names: the code was written in Portuguese, so the output folders are called `resultados` (results), `tabelas` (tables) and `figuras` (figures). Some method names in the code follow the same logic: `ag` is the GA, `hc` is hill climbing (*subida de encosta*) and `aleat` is random search.

---

## Getting started

Everything runs on a normal computer, on CPU, with Python 3.10 or newer, on Linux, macOS or Windows. No GPU is needed.

### 1. Get the code and the official case data

```bash
git clone https://github.com/NBC777/wflo-ga-iea37.git
cd wflo-ga-iea37
git clone --depth 1 https://github.com/byuflowlab/iea37-wflo-casestudies.git
```

The second command downloads the official IEA37 files (turbine, wind rose, baseline layouts and the layouts submitted by the participants). The scripts expect them in a folder with exactly this name, inside the project folder.

### 2. Create an environment and install the dependencies

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

With conda, create an environment with Python 3.13 and run the same `pip install -r requirements.txt` inside it.

### 3. Run a quick test (15 to 30 minutes)

Before a long run, check that everything works with only 2 seeds, preferably in a separate copy of the folder:

```bash
python script/v4_robustez.py completo --sementes 2 --n-jobs 2
```

The numbers of a test run are **not** results: with 2 seeds some statistics cannot even be computed and show up as `--`.

---

## Reproducing the article

All commands are run from the project folder (on Windows, write `script\` instead of `script/`). `--n-jobs` sets how many runs go in parallel; use up to the number of CPU cores. **The results do not depend on `--n-jobs`**: every run has a fixed seed, so parallel and serial runs give identical numbers.

Every runner can be stopped and restarted safely. Runs already saved are skipped, and files are written atomically, so an interruption never leaves a corrupted result behind.

### Step 1: main experiments (E1-E6, 36 turbines)

```bash
python script/v4_robustez.py completo --n-jobs 6
```

This single command runs, in order:

1. **E1-E3**: 480 optimization runs (16 configurations × 30 seeds);
2. `v4_baseline.py`: the analyses, tables and figures of E1-E4;
3. the checks against the published AEP and PyWake, **E5** (120 runs), **E6** with seeds 0-9 (40 runs of 50,000 evaluations), and the additional analyses (maximum combined deficit, interpolated wind rose, AEP per sector, Hodges-Lehmann intervals and ART ANOVA).

On a laptop with an Intel Core i7-10750H and six parallel processes, the 640 runs of this step took about 100 minutes.

To leave it running on Linux and keep a log:  

```bash
nohup python script/v4_robustez.py completo --n-jobs 6 > log_completo.txt 2>&1 &
```

### Step 2: robustness experiments (E6 extended, E7-E10)

Each command runs on its own and reuses what is already in `resultados/`. Times are rough estimates for the same laptop with `--n-jobs 6` (±50%).

| Order | Command | What it does | Time |
|---|---|---|---|
| 1 | `python script/v5_itens.py item1 --n 16 --n-jobs 6` | **E7**, 16-turbine farm: E1, cross-evaluation, refined rose, published layouts, E5 | 10-20 min |
| 2 | `python script/v5_itens.py item1 --n 64 --n-jobs 6` | **E7**, 64-turbine farm: the same | ≈ 4 h |
| 3 | `python script/v5_itens.py item3 --parte 16 --n-jobs 6` | **E6** extended from 10 to 30 seeds | ≈ 30 min |
| 4 | `python script/v5_itens.py item3 --parte 64 --n-jobs 6` | **E8**: 50,000 evaluations optimizing with 64 directions | ≈ 4.5 h |
| 5 | `python script/v5_itens.py item2 --rosas 128 240 --n-jobs 6` | **E9**: optimization with 128 and 240 directions, evaluation with 240 and 720 | ≈ 6 h (240 directions alone took about 5 h) |
| 6 | `python script/v5_itens.py item4 --n-jobs 6` | **E10**: SLSQP with finite differences (Gaussian model) | 5-10 min |
| 7 | `python script/v5_itens.py item5` | Equivalence tests (TOST) between GA and hill climbing | seconds |

Run `item5` last, so that it includes the extended E6 and E8.

### Step 3: summary figures and tables

```bash
python script/v5_figuras.py
```

This takes a few seconds and runs no optimization. It reads the CSV files of the three farm sizes and writes the summary figures (`figuras/V10_*.pdf`, `figuras/V11_setores_jensen_area.pdf`) and tables (`tabelas_tex/tab_V10_*.tex`, `tabelas_tex/tab_V11_*.tex`).

### Only want to redraw tables and figures?

Add `--so-analisar` (Portuguese for "analyse only") to any `v4_robustez.py` or `v5_itens.py` command. It rebuilds tables and figures from the saved results without running any optimization.

---

## Figures in English

By default, figures have Portuguese labels and a decimal comma. Set `IEA37_LANG=en` to get English labels and a decimal point. The numbers do not change.

```bash
export IEA37_LANG=en                # Windows (cmd): set IEA37_LANG=en
python script/v4_baseline.py        # figures of E1-E4 (reuses saved runs)
python script/v5_itens.py item3 --parte 16 --so-analisar    # E6 convergence
python script/v5_itens.py item3 --parte 64 --so-analisar    # E8 convergence
python script/v5_figuras.py          # summary figures
unset IEA37_LANG
```

The English LaTeX tables are produced from the Portuguese ones, without recomputing anything:

```bash
python script/traduzir_tabelas.py tabelas_tex tabelas_tex_en
```

---

## Map of experiments

| Exp. | Question | Where it runs | Main outputs |
|---|---|---|---|
| E1 | GA vs. hill climbing vs. random search, three wake models | `v4_robustez.py base` + `v4_baseline.py` | `tab_E1`, `E1_boxplot.pdf` |
| E2 | Crossover operator and elitism | same | `tab_E2`, `tabelas/S1_ART_E2.csv` |
| E3 | Penalty vs. repair of constraints | same | `tab_E3`, `E3_viabilidade.pdf` |
| E4 | Cross-evaluation between wake models; refined wind roses | `v4_baseline.py` | `tab_E4`, `tab_rosa`, `tabelas/participantes_iea37.csv` |
| E5 | Optimizing with 64 directions, evaluating with 240 | `v4_robustez.py e5` | `tab_E5`, `tab_E5_ag_hc` |
| E6 | 50,000 evaluations with 16 directions | `v4_robustez.py e6`, extended by `v5_itens.py item3 --parte 16` | `tab_E6`, `E6_convergencia.pdf` |
| E7 | Farms of 16 and 64 turbines | `v5_itens.py item1` | `casos/n16/`, `casos/n64/`, `V10_*.pdf` |
| E8 | 50,000 evaluations with 64 directions | `v5_itens.py item3 --parte 64` | `tab_item3_E6r64_testes`, `item3_E6r64_convergencia.pdf` |
| E9 | Optimizing with 128 and 240 directions, evaluating with 720 | `v5_itens.py item2` | `tab_item2_*`, `V10_rosa_otimizacao.pdf` |
| E10 | Gradient-based reference (SLSQP) | `v5_itens.py item4` | `tab_item4_*` |
| — | Equivalence (TOST) between GA and hill climbing | `v5_itens.py item5` | `tab_item5_equivalencia` |

---

## How do I know my run is right?

The scripts check themselves and print the result in the log. These are the lines to look for:

| What to look for in the log | Expected |
|---|---|
| Relative error against the published AEP of the baseline and participant layouts | about 1e-12 (36 turbines) and 1e-11 (16 and 64 turbines) |
| Comparison of the three wake models with PyWake 2.6.20 | about 1e-15 per direction |
| `Checagem E6 x E1 ... OK` | difference 0 (E6 repeats E1 up to 10,000 evaluations) |
| `Checagem item 3 x E5 ... OK` | difference 0 (E8 repeats E5 up to 10,000 evaluations) |
| Cases with combined deficit ≥ 1 | 0 |

If one of the `Checagem` lines fails, the two experiments came from different code or environments: delete `resultados/` and run again.

Each run also writes the exact software versions it used to `tabelas/ambiente*.txt`.

---

## A few things worth knowing

- **The case is deliberately simple.** It has a single wind speed, equal to the rated speed of the turbine, so power is very sensitive to the wake deficit. Percentage gains are therefore larger than they would be at a real site.
- **The 16-direction rose is the official specification** of the case, and we keep it to compare with the published values. The refined roses (32 to 720 directions) split each 22.5° sector into equal parts; the article also checks a non-uniform split.
- **Constraints:** turbines must stay inside the circular boundary and at least 2 rotor diameters apart. Some published layouts break these rules by more than 1 m (sub5 and sub7 with 36 and 64 turbines, sub12 with 16); the code reports them and the article analyses the results with and without them.
- **Budgets:** every method gets the same number of AEP evaluations (10,000, or 50,000 in E6 and E8). Hill climbing counts rejected moves too (a moved turbine that leaves the circle is projected onto the boundary, and the move is rejected if it violates the spacing); repair of infeasible layouts in the GA is not counted.

---

## Data from IEA Wind Task 37

The turbine, wind rose, baseline layouts and participant layouts come from the official repository of the IEA Wind Task 37 case studies, maintained by the BYU FLOW Lab: <https://github.com/byuflowlab/iea37-wflo-casestudies>. `script/iea37_casos.py` contains the data of the 16- and 64-turbine farms copied from commit `af88908d22795030ac2dfbe37bc38e912aee8ed6` of that repository. Please also cite the original work when you use these data:

Baker, N. F., Stanley, A. P. J., Thomas, J. J., Ning, A., and Dykes, K. (2019). *Best practices for wake model and optimization algorithm selection in wind farm layout optimization*. AIAA SciTech 2019 Forum. https://doi.org/10.2514/6.2019-0540

---

## Data

The raw results are archived at Zenodo: **10.5281/zenodo.25437203**. The record contains:

| File | Content |
|---|---|
| `runs.csv` | one row per run: experiment, farm size, method, wake model, operator, rose, budget, seed, final AEP, run time |
| `layouts.csv.gz` | final layout of every run (coordinates in metres) |
| `history_ga.csv.gz`, `history_hc.csv.gz` | convergence histories (GA per generation; hill climbing and SLSQP per evaluation) |
| `summary_tables.zip` | the CSV files of `tabelas/` and `casos/n*/tabelas/` |
| `raw_pickle.zip` | the original `.pkl` files written by the scripts |

To rebuild every table and figure **without running any optimization**, unzip `raw_pickle.zip` inside the project folder (it recreates `resultados/` and `casos/n*/resultados/`) and run the commands of [Reproducing the article](#reproducing-the-article) with `--so-analisar`, then `python script/v5_figuras.py`. Already saved runs are never repeated.

## How to cite

If this code or these results are useful to you, please cite the article (full reference to be added after publication) and this repository (see `CITATION.cff`).

## License

Code: MIT License (see `LICENSE`). Tables and figures: CC BY 4.0.

## Contact

Questions, problems or suggestions are welcome: open an issue in this repository or write to the corresponding author, **nbaygorrea@gmail.com**.
