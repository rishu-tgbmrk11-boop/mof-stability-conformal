<div align="center">

# 🔬 MOF Stability Audit

**Do published ML stability filters still work on materials they have never seen?**

<a href="https://doi.org/10.1021/jacs.6c10566"><img src="https://img.shields.io/badge/paper-JACS%202026-B31B1B?style=flat-square" alt="paper: JACS 2026"/></a>
<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python: 3.11"/>
<img src="https://img.shields.io/badge/PyTorch-models-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch: models"/>
<img src="https://img.shields.io/badge/method-conformal%20prediction-8B5CF6?style=flat-square" alt="method: conformal prediction"/>
<img src="https://img.shields.io/badge/figures-7-0EA5E9?style=flat-square" alt="figures: 7"/>

</div>

| On the paper's own test split | MOFs with a relative in training | The rest |
|---|:--:|:--:|
| Released thermal model, R² | **0.489** | **−0.153** (95% CI −0.50 to 0.12) |

51% of the thermal test MOFs share a family or paper with a training MOF. The two halves also differ in other ways and the intervals are wide, so read this as an association, not a controlled comparison ([details](notes/phase5.md)).

![Performance under random and group-aware splits](docs/images/group_vs_random.png)

*Splitting by family and paper (orange) instead of at random (grey) lowers performance at all three stages. Bars: 2.5–97.5% range over splits.*

A reproducibility audit of the machine-learning stability filters used in a recent MOF screening study, plus an attempt to give the stacked filters (thermal, solvent-removal and water stability) a statistical recall guarantee using conformal calibration. This is an independent analysis of the paper's released data and models; it is not the authors' repository.

## Background: the paper

**Identification of Metal-Organic Frameworks for CO2 Capture from Humid Flue Gas: Integrating Molecular Simulation, Machine Learning, and Experimental Synthesis**
Jiayang Liu, Xiaoliang Wang, Xiyang Liu, Zi-Ming Ye, Thang D. Pham, Filip Formalik, Manuel Tsotsalas, Omar K. Farha and Randall Q. Snurr.
*J. Am. Chem. Soc.* **2026**, *148*, 34821-34829 (published 4 August 2026).
Paper: https://pubs.acs.org/jacsat/article/148/32/34821/5243531/Identification-of-Metal-Organic-Frameworks-for-CO2 - DOI: https://doi.org/10.1021/jacs.6c10566

What the paper does (as stated in the article):
- It presents an integrated computational high-throughput screening workflow for MOFs that capture CO2 from humid flue gas. The workflow starts from a library of over 110,000 experimental MOFs or MOF-like structures (the CSD MOF subset), explicitly includes water in the adsorption simulations, and adds machine-learning stability analysis.
- Structures are curated (disordered frameworks and frameworks with charge-balancing counterions are excluded, solvent is removed, and quality filters are applied) into a database of 9,922 structures called OptiMOF. Single-molecule CO2 and H2O energy minimisations act as an early filter, followed by grand canonical Monte Carlo mixture simulations that include water vapour.
- MOFs with CO2 uptake above 1.5 mol/kg and CO2/N2 selectivity near or above 50 at 80% relative humidity (81 candidates, 50 unique frameworks by MOFid analysis) were then evaluated with machine-learning models predicting **thermal, activation (solvent-removal) and water stability**, trained on stability data extracted from thousands of experimentally reported MOFs compiled by Kulik and coworkers. Fifteen unique MOFs passed the stability evaluation.
- One top candidate, the known MOF Zn(imPim), was synthesised and showed strong CO2 capture at elevated relative humidity. The study also reports structure-property relationships and structural motifs for CO2 capture under humid conditions.
- The OptiMOF data set and the machine-learning models are released in a public repository (https://github.com/snurr-group/optimof).

The stability filters are the part of the paper this repository examines. According to the paper's Supporting Information, the thermal model is a regression network, the activation model a binary classifier and the water model a random forest with four ordered classes (0 unstable, 1 low kinetic stability, 2 high kinetic stability, 3 thermodynamic stability); they are trained on 3,132, 2,179 and 1,092 MOFs and evaluated on held-out 20% test sets. Candidates are kept if the predicted thermal decomposition temperature is at least 350 degC, the activation metric exceeds 0.9, and the water class is 2 or 3.

## What this repository does

1. **Reproduces and audits** the paper's stability machine learning using the released OptiMOF data and models: inventory of the data, retraining, comparison with the Supporting Information, train/test leakage checks, and calibration of the released models.
2. **Adds a statistical guarantee**: conformal (risk-controlling) calibration so that a filter keeps at least a chosen fraction of the truly stable MOFs, first per stage and then for the stacked filters.

## Main findings so far

Numbers, intervals and caveats are in the notes linked below; this is only a summary.
- The released training code for the thermal and solvent networks stores the "best" weights by reference, so the early-stopping restore does not restore the best epoch.
- The test-set sizes and class counts in the Supporting Information (thermal 627, solvent 436 with 275 stable, water 219 with classes 17/68/112/22) are reproduced exactly by `train_test_split(test_size=0.2, random_state=0)` on the released CSV rows.
- Retraining on that split with the released recipe approximately reproduces the Supporting Information results for solvent and water. The thermal R2 of 0.41 is not reproduced by the released code or checkpoints; the Supporting Information's Table S5 network trained on standardised temperatures reaches it in about a quarter of 50 runs. This was found after the fact and is a diagnosis, not a confirmed account of what the authors did (`notes/phase6.md`).
- Splitting by group (refcode family and DOI, and MOFid where it could be computed) instead of at random lowers test performance clearly; the size of the drop varies a lot from split to split (`notes/phase5.md`, `notes/phase6.md`).
- A per-stage split-conformal recall rule meets its target on average when calibration and test MOFs are exchangeable, but fell short when calibrated on different feature-space clusters (`notes/phase5.md`).
- For the stacked filters, a joint score calibrated on the 17 MOFs (in 14 groups) that are stable at all three stages gives a recall guarantee of 1 - 2 alpha under stated assumptions; with so few positives the highest certifiable target is 0.867. The union-bound version of the stacked guarantee is an assumption, not proved (`notes/phase6.md`).

![Realised recall against target recall for the three stages](docs/images/recall_vs_target.png)

*Conformal thresholds track the recall target closely for thermal and solvent, and fall short at several targets for water. Bands: 95% bootstrap intervals.*

## Getting started

```
mamba env create -f environment.yml
conda activate mof-stability
pytest tests          # not bare `pytest`: data/raw/ holds vendored test files that fail at collection
bash figures/make_all.sh
```

`data/raw/` is not part of the repository. Put a clone of https://github.com/snurr-group/optimof in `data/raw/optimof/` and the CoRE MOF 2024 CSV files (Zenodo record 15055758) in `data/raw/coremof/csv/`. Most files under `data/processed/` are generated by the scripts in `scripts/` and are not all tracked; each phase's notes end with the commands that regenerate it. The optimof data and models and the CoRE MOF data are not redistributed here; see their own licences. This repository has no licence file yet.

## Notes

| file | content |
|---|---|
| `notes/stability_inventory.md` | audit of the released tables, models and metrics |
| `notes/phase2.md` | group-aware splits, honest retraining, per-stage and cascade conformal control |
| `notes/phase3.md` | tree-model candidates, group cross-validation selection, conformal rerun |
| `notes/phase4.md` | price of recall, limitations, figures |
| `notes/review.md` | independent review of phases 1-4 |
| `notes/phase5.md` | retrain on the paper's split, claim corrections, leave-clusters-out validation, ranges over many splits |
| `notes/phase6.md` | thermal gap diagnosis, joint cascade guarantee, MOFid and fingerprint groups |
| `notes/project_plan.md` | original goals, rules, layout and phase-by-phase plan |
| `notes/related_work.md` | related literature (verification status stated in the file) |
| `figures/captions.md` | draft captions for the figures |

