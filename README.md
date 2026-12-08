# The Disruption Index Measures Reference Counts, Not Breakthroughs

This repository contains the analysis code for [*The disruption index measures reference counts, not breakthroughs*](https://arxiv.org/abs/2612.11597) by Vincent Holst, Andres Algaba, Floriano Tori, Sylvia Wenmackers
and Vincent Ginis.

**Data:** [Replication data on Zenodo](https://doi.org/10.5281/zenodo.24942907)

## Contents

The notebooks reproduce all 20 figures and the calculations for Tables 1 and S1
from the prepared data. Their saved outputs let you inspect every figure without
running the notebooks.

| Notebook | Produces |
| --- | --- |
| `notebooks/preprocessing/00_preprocessing_final.ipynb` | Citation graphs for Fig. 1A and 1C; Nobel prize-winning papers, their journals, review papers and their CD index percentile ranks (inputs of notebook 02) |
| `notebooks/01_systematic_bias_and_pruning_final.ipynb` | Fig. 1, Figs. S1–S8 |
| `notebooks/02_nobel_vs_review_final.ipynb` | Fig. 2, Figs. S9–S13, Tables 1 and S1 |
| `notebooks/03_disruption_studies_final.ipynb` | Fig. 3, Figs. S14–S17 |

The scripts in `src/raw/` compute the inputs of the notebooks from the
SciSciNet citation network. They run at cluster scale and are not needed to
reproduce the figures from the prepared data.

| Script | Computes |
| --- | --- |
| `cd_index/New_SciSciNet_cd_5_cluster_v3.py` | CD index and variants for journal papers in the study sample (CD5; the header gives the settings for CD10 and CDmax) and the reference counts |
| `cd_index/New_SciSciNet_review_references.py` | References of the review papers and their CD10 percentile ranks (Figs. S10–S11) |
| `pruning/New_SciSciNet_pruning_cluster_v3.py` | Targeted pruning experiment (Fig. 1C–D, Figs. S5–S7) |
| `pruning/robustness/New_SciSciNet_pruning_no_squishing_v2.py`, `…_di_5_v2.py`, `…_di_5_no_squishing_v2.py` | Pruning for three alternative indicators (Fig. S7) |
| `pruning/process_pruning.py` | The processed pruning tables read by notebook 01 |
| `citation_influence/citation_influence.py` | Influence flags for pruned and other cited references (Fig. S8): sampling, Semantic Scholar retrieval and comparison |
| `regressions/{wu,remote_team,park}_data/*_v3.py` | Regression models for the three disruption studies (Tables S2–S9, Figs. S15–S16) |

The regression scripts produce the coefficients for Tables S2–S9 and save them
in `regression_results/` alongside the margins. Notebook 03 reads the 15 margins
CSVs to plot Figures S15 and S16.

## Data

The prepared data are available on [Zenodo](https://doi.org/10.5281/zenodo.24942907). Unpack
`cd_index_reference_count_data.zip` in a folder of its own. Then move its `data/`
folder into this repository, or set the environment variable `CD_INDEX_DATA_DIR`
to it. Then add five public files that the deposit doesn't repeat:

| File | Source | Save in |
| --- | --- | --- |
| `SciSciNet_Journals.tsv` | SciSciNet, doi:10.6084/m9.figshare.20220054 | `data/sciscinet/` |
| `SciSciNet_Papers.tsv` | SciSciNet, unzipped from `SciSciNet_Papers.zip`, doi:10.6084/m9.figshare.21896799 | `data/preprocessing/` |
| `Prize-winning paper record.csv` | Li et al. (2019), doi:10.7910/DVN/6NJ5RN, in the original CSV format | `data/preprocessing/` |
| `Aggregated_20210521.txt` | Wu et al. (2019), doi:10.7910/DVN/JPWNNK | `data/external/` |
| `Paperid_Year_Discipline_Teamsize_Distance_Dscore.txt` | Lin et al. (2023), doi:10.6084/m9.figshare.21295725, in `RemoteTeam_DataForMainFigrues.zip` | `data/external/` |

Use the zipped SciSciNet paper table: the plain `SciSciNet_Papers.tsv` that
SciSciNet also publishes is a different version. The folders then hold:

| Folder | Contents |
| --- | --- |
| `data/sciscinet/` | The main analytical table (journal papers 1930–2017 with CD indices, reference and citation counts), the Nobel and review cohorts, the Nobel flags per paper, the processed pruning tables, the Fig. S8 inputs, the paper IDs of the Wu et al. and Lin et al. samples, and the SciSciNet journal table |
| `data/external/` | Replication data of Wu et al. (2019) and Lin et al. (2023) |
| `data/preprocessing/` | SciSciNet paper metadata and the Nobel prize-winning paper records of Li et al. (2019) |

We release our contributions to the replication data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SciSciNet and the source datasets from Li et al. (2019) and Wu et al. (2019) are available under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), and the dataset from Y. Lin et al. (2023) is available under CC BY 4.0. We distribute the three Fig. S8 tables—the Semantic Scholar influence flags, coverage table, and per-paper comparison—under [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/).

## Reproducing the figures

```bash
python -m pip install -r requirements.txt
```

Run the notebooks from the repository, in this order:

1. `notebooks/preprocessing/00_preprocessing_final.ipynb` (can be skipped: the
   data deposit includes its outputs. The notebook doesn't overwrite existing
   files, so move those outputs out of `data/sciscinet/` before rerunning it)
2. `notebooks/01_systematic_bias_and_pruning_final.ipynb`
3. `notebooks/02_nobel_vs_review_final.ipynb`
4. `notebooks/03_disruption_studies_final.ipynb`

Figures are saved as PDF and PNG in `figures/`, or in the folder set by
`CD_INDEX_FIGURE_DIR`. The main table is about 10 GB; the notebooks read it in
chunks and keep only the columns they need.

To move the entire data folder, set `CD_INDEX_DATA_DIR` to the path of the
unpacked `data/` folder. To override individual paths such as `DATA_PATH` or
`OUTPUT_PATH`, define them in a `local_config.py` file next to `config.py`.

## Upstream computations

The scripts in `src/raw/` compute CD indices, analyse reference pruning and
citation influence, and fit regression models using the prepared data and inputs
from `cd_index_reference_count_upstream.zip`.

## Software environment

The analysis notebooks use Python 3.11 with the package versions in
[`requirements.txt`](requirements.txt). The table lists the environments
for the upstream computations.

| Computation | Cluster modules or Python environment |
| --- | --- |
| CD indices | `SciPy-bundle/2022.05-foss-2022a` |
| Reference counts, review paper ranks, pruning and pruning postprocessing | `SciPy-bundle/2024.05-gfbf-2024a` |
| Citation influence analysis (Fig. S8) | Python 3.12.3, pandas 2.3.2, NumPy 2.3.2 |
| Regressions | `foss/2024a`, `SciPy-bundle/2024.05-gfbf-2024a`, `statsmodels/0.14.4-gfbf-2024a` |

## Licence

The code is released under the MIT licence; see [`LICENSE`](LICENSE).