# solubility-ml

**Does a graph neural network really beat simple chemistry at predicting aqueous solubility, and where do all models fail?**

> **Short answer:** No. A random forest on standard RDKit descriptors matches or beats a Chemprop graph neural network on both ESOL (~1,100 molecules) and AqSolDB (~10,000). Both beat Delaney's classic ESOL equation. The largest errors (5–8 log units) don't come from the choice of model. They come from compounds that molecular models can't represent properly (inorganic solids, metals, reactive compounds, mixtures) and from noisy or wrong labels.

Three models are compared on identical, saved train/validation/test splits (random and scaffold, 5 seeds each). This is followed by a chemistry-focused error analysis and an uncertainty check.

---

## Contents

1. [Results](#results)
2. [Key findings](#key-findings)
3. [Where and why the models fail](#where-and-why-the-models-fail)
4. [Does the model know when it is wrong?](#does-the-model-know-when-it-is-wrong)
5. [Method](#method)
6. [Limitations](#limitations)
7. [How to run](#how-to-run)
8. [Repository layout](#repository-layout)
9. [Related work](#related-work)
10. [Data and references](#data-and-references)

---

## Results

Test-set RMSE in log units (logS, mol/L), mean ± standard deviation over 5 seeds. Lower is better.

| Model | ESOL random | ESOL scaffold | AqSolDB random | AqSolDB scaffold |
|---|---|---|---|---|
| ESOL equation (refitted) | 1.10 ± 0.08 | 1.19 ± 0.13 | 1.80 ± 0.11 | 1.76 ± 0.11 |
| Random forest (RDKit 2D descriptors) | **0.72 ± 0.07** | **0.85 ± 0.16** | 1.06 ± 0.03 | **1.09 ± 0.07** |
| Chemprop D-MPNN (single model) | 0.73 ± 0.10 | 0.97 ± 0.17 | 1.11 ± 0.06 | 1.13 ± 0.10 |
| Chemprop D-MPNN (5-model ensemble) | – | – | **1.04 ± 0.05** | – |

The ensemble was run on AqSolDB random splits only (Phase 5). MAE and R² for every model, split and seed are in [`results/results.csv`](results/results.csv).

**Paired comparison** (Chemprop RMSE minus random forest RMSE on the *same* split, mean ± std over 5 seeds; positive = random forest better):

| | Random split | Scaffold split |
|---|---|---|
| ESOL | +0.01 ± 0.10 (tie) | **+0.12 ± 0.09** (forest better, beyond noise) |
| AqSolDB | +0.05 ± 0.04 | +0.03 ± 0.06 (tie) |

![Parity plots on ESOL](figures/parity_esol.png)
*Predicted vs measured logS on ESOL for the three models; random splits (top) and scaffold splits (bottom), all 5 test sets pooled.*

---

## Key findings

1. **Chemprop does not beat a descriptor-based random forest.** On ESOL scaffold splits, Chemprop's RMSE was 0.97 ± 0.17 against 0.85 ± 0.16 for the random forest, a paired difference of +0.12 ± 0.09 across 5 seeds. The forest's advantage is larger than the seed-to-seed variation. With about 9× more data (AqSolDB) the gap shrinks to within noise, and a 5-model Chemprop ensemble (1.04) ties the forest (1.06).
2. **Both machine-learning models clearly beat the ESOL equation, and the margin grows on diverse chemistry**: about 0.4 log units on ESOL, about 0.7 on AqSolDB. The refitted equation keeps Delaney's signs, and its molecular-weight coefficient matches almost exactly (−0.0063 vs −0.0062). Rotatable bonds contribute essentially nothing.
3. **The worst errors come from compounds outside the domain of molecular solubility.** Inorganic solids, elements, metal compounds, reactive compounds and mixtures produce errors of 5–8 log units. On the 88% of AqSolDB that is neutral organic, the forest and Chemprop are nearly identical (mean absolute error 0.63 vs 0.66).
4. **Unfamiliar molecules are much harder, especially for Chemprop.** As similarity to the nearest training molecule falls below 0.3, Chemprop's mean absolute error rises from 0.65 to 1.46 (forest: 0.64 to 1.16).
5. **About a quarter of the error is measurement noise.** Repeated measurements of the same compound in AqSolDB differ by 0.52 log units (root mean square). Where repeated measurements disagree, the models are already at that limit.
6. **Crystal packing causes a modest, systematic bias.** High-melting solids are predicted too soluble by 0.1–0.3 log units, consistent with 2D models being unable to see crystal packing.
7. **Uncertainty is a warning light, not a safety net.** The 10% most uncertain predictions have twice the error of the rest, but hold only 22% of the large errors.

---

## Where and why the models fail

![Error by category](figures/error_by_category_aqsoldb.png)
*Mean absolute error on AqSolDB (random splits) by compound class, size, flexibility, AqSolDB reliability group, and similarity to the training set.*

| Compound class (AqSolDB) | Molecules | ESOL equation | Random forest | Chemprop |
|---|---|---|---|---|
| Neutral organic | 3,566 | 1.18 | 0.63 | 0.66 |
| Metal-containing | 338 | 2.10 | 1.26 | 1.41 |
| Organic salt (no metal) | 69 | 1.82 | 1.35 | 1.11 |
| Mixture | 64 | 3.18 | 1.54 | 1.37 |

*Mean absolute error, log units.*

**Out-of-domain entries.** The worst predictions are tin sulfide, tin oxide, boron nitride, chromium, mercury and metal carbides. SMILES describes these extended lattices or metallic solids as one to three disconnected atoms, so both descriptor and graph models see a tiny molecule and predict it to be soluble. Their real "solubility" is governed by lattice energy, oxidation and hydrolysis, none of which the representation contains.

**Ionisation.** Organic salts without any metal are still about twice as hard as neutral organics. A salt's solubility depends on its counter-ion, lattice energy and the pH of the measurement, and the training data contain few salts to learn from.

**Crystal packing.** On 3,819 neutral organic molecules matched to measured melting points, the ESOL equation and the random forest over-predict the solubility of solids melting at 200–300 °C (+0.32 and +0.20 log units), while liquids show no such bias. A solid must break its crystal lattice before it can dissolve, and a 2D representation cannot see how tightly molecules pack. On the same molecules, the General Solubility Equation (melting point + logP, no fitted parameters) reaches RMSE 1.21. That beats the refitted ESOL equation (1.47) but falls well short of the random forest (0.82) and Chemprop (0.90).

**Size and flexibility.** Error rises with size (0.64 for 11–20 heavy atoms, about 1.2 for 31–50), and large molecules are predicted too soluble. At a fixed size, error still rises with the number of rotatable bonds, so flexibility matters on its own. Long flexible chains behave like surfactants rather than dissolving as single molecules.

**Measurement noise and labels.** In AqSolDB's reliability groups, compounds whose repeated measurements agree (G3, G5) have the lowest errors (0.51–0.65). Those whose measurements disagree (G2, G4) have the highest (0.77–1.03), and their measurement spread (0.8–1.1 log units) is as large as the models' error. Some labels look simply wrong: aluminium sulfate, which is very water-soluble, is recorded at logS −7.5. Others describe a reaction rather than dissolution: ethyl cyanoacrylate (superglue) polymerises in water.

**Why scaffold splits barely hurt on AqSolDB.** Scaffold test molecules are less similar to their training sets than random ones (median nearest-neighbour similarity 0.47 vs 0.62). But the scaffold split always keeps the largest scaffold groups in training, including the ring-free group, which holds most inorganic compounds. Metal-containing compounds make up 8.4% of random test sets but only 4.4% of scaffold test sets, so the scaffold test sets lose half of their hardest cases.

---

## Does the model know when it is wrong?

![Uncertainty vs error](figures/uncertainty_vs_error_aqsoldb.png)
*Predicted uncertainty vs absolute error for a 5-model Chemprop ensemble and a mean–variance (MVE) Chemprop model on AqSolDB random splits; right: mean error by uncertainty decile.*

| | Ensemble spread | MVE |
|---|---|---|
| Spearman ρ, uncertainty vs absolute error | 0.20 | 0.37 |
| Mean absolute error: 10% most uncertain / other 90% | 1.32 / 0.62 | 1.60 / 0.74 |
| Share of errors > 1 log unit caught in the top 10% | 22% (2.2× chance) | 22% (2.2× chance) |
| Errors within 1 / 2 predicted std (ideal 68% / 95%) | 32% / 55% (over-confident) | 71% / 94% (well calibrated) |

The two methods see different things. **The ensemble's spread tracks novelty** (ρ = −0.21 with similarity to the training set) and flags most of the inorganic failures: 11 of its 20 worst predictions sit above the 90th percentile of uncertainty. **The MVE uncertainty tracks measurement noise and size** (it is highest for the noisy groups G2 and G4) and ignores novelty. Neither method catches wrong labels on ordinary-looking molecules.

**In practice:** predict with the ensemble mean. Flag a prediction if either uncertainty is high, and separately flag inorganic or metal-containing inputs as out of domain by rule.

---

## Method

- **Data.** ESOL (Delaney, 2004) and AqSolDB (Sorkun et al., 2019). SMILES were standardised with RDKit and exact duplicates averaged (ESOL: 1,128 → 1,117 molecules; AqSolDB: 9,982 → 9,980 after 2 unparseable entries).
    - ESOL salts were reduced to their parent compound.
    - In AqSolDB, salts and mixtures were **kept whole and flagged** (salt, metal, mixture, no bonds), not deleted, because a salt is a different substance from its parent.
- **Splits.** 80/10/10 train/validation/test, random and scaffold (Bemis–Murcko, using Chemprop's balanced method), 5 seeds each. They are saved once in `splits/` and used by every model.
- **Models.**
    - *ESOL equation:* Crippen logP, molecular weight, rotatable bonds and aromatic proportion, refitted by linear regression on each training set.
    - *Random forest:* 500 trees on about 200 RDKit 2D descriptors.
    - *Chemprop v2:* D-MPNN with default settings, up to 50 epochs, best epoch chosen on the validation set.
    - *Uncertainty:* a 5-model Chemprop ensemble (different random initialisations) and Chemprop's mean–variance estimation.
- **Evaluation.** RMSE, MAE and R² on the test sets, reported as mean ± std over seeds. Model comparisons are paired by seed.
- **Error analysis.** Errors grouped by compound class, size, flexibility, reliability group, and nearest-neighbour Tanimoto similarity (Morgan fingerprints, radius 2). Optional: melting points from the Bradley open dataset.

---

## Limitations

- **Default hyperparameters only.** Neither the random forest nor Chemprop was tuned; a tuned Chemprop might close the gap.
- **Five seeds.** Differences below about 0.05 RMSE should not be over-interpreted.
- **Scaffold splits exclude about half of ESOL from testing.** Ring-free molecules (316) and simple benzene derivatives (253) always fall in training.
- **No stereochemistry in ESOL.** Stereoisomers collapse into one SMILES and are averaged.
- **ESOL is contained in AqSolDB.** The datasets are not independent. Matching by parent fragment is over-inclusive: it links metal carbides and mixtures to simple organics.
- **Calculated logP.** The ESOL equation and the GSE use RDKit's Crippen logP rather than the ClogP or measured log Kow of the original papers.
- **Uncertainty on random splits only.** Behaviour on scaffold splits is untested.
- **Inorganic entries** dominate the largest errors. A dedicated "no carbon" flag would catch metal-free inorganics such as boron nitride, which currently count as neutral organic.

**Future work:** an explicit applicability-domain filter for inorganic inputs; rescoring all models with out-of-domain entries removed; a cross-dataset test (train on AqSolDB without its ESOL overlap, test on ESOL); hyperparameter tuning.

---

## How to run

Each notebook runs in Google Colab. Run them in order: later notebooks use the splits and results saved by earlier ones.

| Notebook | What it does | Open |
|---|---|---|
| `01_explore_esol` | ESOL exploration, SMILES standardisation, splits | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyllianmbappe123-glitch/solubility-ml/blob/main/notebooks/01_explore_esol.ipynb) |
| `02_baselines` | ESOL equation and random forest | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyllianmbappe123-glitch/solubility-ml/blob/main/notebooks/02_baselines.ipynb) |
| `03_chemprop` | Chemprop on ESOL (GPU), parity plots | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyllianmbappe123-glitch/solubility-ml/blob/main/notebooks/03_chemprop.ipynb) |
| `04_aqsoldb` | AqSolDB cleaning, flags, all three models (GPU for Chemprop) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyllianmbappe123-glitch/solubility-ml/blob/main/notebooks/04_aqsoldb.ipynb) |
| `05_error_analysis` | Error analysis and the melting point / GSE experiment | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyllianmbappe123-glitch/solubility-ml/blob/main/notebooks/05_error_analysis.ipynb) |
| `06_uncertainty` | Ensemble and MVE uncertainty (GPU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kyllianmbappe123-glitch/solubility-ml/blob/main/notebooks/06_uncertainty.ipynb) |

**Running from your own Colab session.** The notebooks' first cell mounts the author's Google Drive. Replace it with:

```python
!git clone https://github.com/kyllianmbappe123-glitch/solubility-ml.git
%cd solubility-ml
!pip install -q -r requirements.txt
```

Package versions are pinned in `requirements.txt` (Chemprop 2.3.1, a v2 release; v1 code is not compatible). Chemprop training needs a GPU runtime (**Runtime → Change runtime type → T4 GPU**). On AqSolDB, each model takes about 4–5 minutes.

---

## Repository layout

```
solubility-ml/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                 ESOL, AqSolDB (and optionally the Bradley melting point data)
│   └── processed/           cleaned datasets with flags
├── splits/                  20 saved train/val/test splits (2 datasets × 2 methods × 5 seeds)
├── notebooks/               01_explore_esol → 06_uncertainty
├── src/
│   ├── load_data.py         loading the raw datasets
│   ├── standardise.py       SMILES standardisation and salt/metal/mixture flags
│   ├── splits.py            random and scaffold splits
│   ├── features.py          ESOL descriptors and RDKit 2D descriptors
│   ├── chemprop_model.py    Chemprop training (with optional MVE)
│   ├── evaluate.py          scoring and saving results/predictions
│   └── analysis.py          error-analysis helpers
├── results/
│   ├── results.csv          one row per model × dataset × split × seed
│   ├── predictions/         every test-set prediction
│   └── uncertainty/         ensemble members and MVE predictions
└── figures/
```

---

## Related work

- **Walters (2018), [Predicting Aqueous Solubility – It's Harder Than It Looks](https://practicalcheminformatics.blogspot.com/2018/09/predicting-aqueous-solubility-its.html)**: refitted ESOL with RDKit and compared it with machine-learning models. This project's ESOL baseline follows the same idea.
- **Walters (2023), [Getting Real with Molecular Property Prediction](https://practicalcheminformatics.blogspot.com/2023/06/getting-real-with-molecular-property.html)**: showed how experimental error caps achievable accuracy.
- **Yang et al. (2019), [Analyzing Learned Molecular Representations for Property Prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC6727618)**: the original Chemprop study. It found graph models generally beat fixed descriptors, and warned that they can memorise scaffolds. The solubility results here contrast with the first finding and support the second.
- **Sorkun et al. (2021), [Pushing the limits of solubility prediction via quality-oriented data selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC7788089)**: showed that test-set quality limits observed performance on AqSolDB.
- **Ramos & White (2024), [mol.dev](https://github.com/ur-whitelab/mol.dev)**: a deep-ensemble solubility model with uncertainty, trained on AqSolDB.
- **[OpenSOL](https://github.com/ichxw/OpenSOL)**: melting-point models combined with the General Solubility Equation.

**What this project adds:** all three model types on identical saved splits across two datasets; salts kept and flagged rather than deleted; an error analysis by compound class showing that inorganic entries drive the worst errors; the ESOL–AqSolDB matching artefacts; a noise floor from AqSolDB's own measurement spreads; and uncertainty tested against those same failure groups.

---

## Data and references

**Datasets**
- **ESOL:** J. S. Delaney, *ESOL: Estimating Aqueous Solubility Directly from Molecular Structure*, J. Chem. Inf. Comput. Sci. 44, 1000–1005 (2004). Obtained via DeepChem / MoleculeNet.
- **AqSolDB:** M. C. Sorkun, A. Khetan, S. Er, *AqSolDB, a curated reference set of aqueous solubility and 2D descriptors for a diverse set of compounds*, Scientific Data 6, 143 (2019). [Harvard Dataverse, doi:10.7910/DVN/OVHAW8](https://doi.org/10.7910/DVN/OVHAW8).
- **Melting points:** Jean-Claude Bradley Open Melting Point Dataset (figshare).

**Methods and software**
- **Chemprop:** E. Heid et al., [*Chemprop: A Machine Learning Package for Chemical Property Prediction*](https://dspace.mit.edu/handle/1721.1/159974). The training code follows the official Chemprop v2 tutorials; the scaffold split follows Chemprop's balanced scaffold method.
- **RDKit:** open-source cheminformatics, https://www.rdkit.org.
- **General Solubility Equation:** Y. Ran and S. H. Yalkowsky, *Prediction of Drug Solubility by the General Solubility Equation (GSE)*, J. Chem. Inf. Comput. Sci. 41, 354–357 (2001).
- **Scaffolds:** G. W. Bemis and M. A. Murcko, *The Properties of Known Drugs. 1. Molecular Frameworks*, J. Med. Chem. 39, 2887–2893 (1996).
- Tutorials used while learning: Pat Walters' Practical Cheminformatics blog, the Data Professor ESOL tutorial, and the AI4Chemistry Bootcamp.

**Use of AI.** The code in this repository was developed with the help of an AI assistant (Claude). TODO: 

## Author

Nguyen Tran Nguyen Khoi (Bcs Chemistry, Nottingham Trent University)

## License

Code: MIT (see `LICENSE`). Datasets remain under their original licences.
