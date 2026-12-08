[README.md](https://github.com/user-attachments/files/36013888/README.md)
# ma-thesis-particle-placement
# Picking up Patterns: Particle Placement Preferences in LLMs

Data, scripts and results for the M.A. thesis *Picking up Patterns: Particle Placement Preferences in LLMs* (Rabia Diker, Ludwig Maximilian University of Munich, 2026).

The study compares the word-order preferences of Pythia-6.9B for joined (*pick up the book*) and split (*pick the book up*) verb–particle combinations with 5,074 tokens of human corpus data from four varieties of English (British, Irish, Canadian and New Zealand English; Grafmiller & Szmrecsanyi, 2018a). Then it relates the model's preferences to how often the exact wording of each token occurs in the Pile, the model's training data.

## Repository contents

```
scripts/            the analysis scripts (run in the order below)
data/processed/     Pile counts per token
results/            result tables and figures
requirements.txt    Python packages
```

## Data availability

The human corpus data are not included in this repository. They are available from the VADIS project (Grafmiller, 2024): https://github.com/jasongraf1/VADIS. 

The shared files identify each token by its `TokenID` from the original dataset.

## Scripts and where their results are reported

Run from the repository's main folder, in this order:

| Step | Script | Output | Reported in |
|---|---|---|---|
| 1 | `python scripts/pile_counts.py` | working set and Pile counts | Sections 3.2 and 3.4, Table 1 |
| 2 | `python scripts/build_pairs.py` | sentence pairs and control pairs | Section 3.3, Table 2 |
| 3 | `python scripts/score_pythia.py` | model scores (needs a GPU, e.g. Google Colab) | Section 3.3 |
| 4 | `python scripts/compare_human_pythia.py` | `00_controls`, `01_overview` | Section 4.1 |
| | | `04_combinations`, `05_verb_correlation` | Section 4.3, Figure 3 |
| | | `10_within_verb` | Table 3 (all tokens) |
| 5 | `python scripts/compare_constraint_model.py` | `12_constraint_model` | Figure 2, Table A2 |
| 6 | `python scripts/compare_pile_pythia.py` | `P1_exposure` | Table 4 |
| | | `P1_input_correlation` | Section 4.4.1 |
| | | `P2_never_seen_within_verb` | Table 3 (never-seen wordings) |
| 7 | `python scripts/compare_seen_unseen_by_length.py` | `P5_seen_vs_unseen_by_length` | Table A1 |
| 8 | `python scripts/plot_results_figures.py` | Figures 2 and 3 | Sections 4.2 and 4.3 |
| | `python scripts/plot_research_design.py` | Figure 1 | Section 3.1 |

Notes:

- Step 1 sends about 10,000 searches to the Infini-gram API (index `v4_piletrain_llama`) and overwrites `pile_per_token.csv`.
- Step 3 needs a GPU. All other steps run on a normal computer.

## Installation

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Citation

Diker, R. (2026). *Picking up patterns: Particle placement preferences in LLMs* [Master's thesis, Ludwig Maximilian University of Munich]. https://github.com/rabiadiker/ma-thesis-particle-placement
