# Composite Opioid Toxicological-Prioritization Score (COTS)

**Interpretable cheminformatics for prioritizing emerging synthetic opioids by mu-opioid receptor bioactivity and applicability-domain analysis**

> Doo-Hee Lee†, Dahoon Min†, and Ku Kang*  
> †equal contribution | *Corresponding author: cbr6290@mnd.go.kr  
> Target journal: *Frontiers in Pharmacology*

---

## Repository Structure

```
├── code/
│   ├── data_collection.py      # ChEMBL/PubChem MOR bioactivity retrieval
│   ├── modeling_pipeline.py    # XGBoost (M1) + Ridge (M2), 5-seed × 5-fold CV
│   ├── analysis_main.py        # AD analysis, external validation, COTS ranking
│   └── gen_figures_cots.py     # Figure generation
├── data/
│   ├── chembl_mor_full.csv     # Curated MOR Ki dataset (n = 3,522)
│   ├── cots_pilot.csv          # COTS composite training set (n = 508)
│   └── pubchem_analogs_full.csv # NPS structural analogs from PubChem
└── refs.bib                    # BibTeX references
```

---

## Models

| Model | Algorithm | Target | Training n | CV R² | CV RMSE |
|-------|-----------|--------|-----------|-------|---------|
| M1 | XGBoost | pKi (MOR binding) | 3,263 | 0.707 ± 0.014 | 0.826 ± 0.023 pKi |
| M2 | Ridge regression | COTS composite | 508 | 0.670 ± 0.067 | 0.092 ± 0.010 |

**COTS** = 0.5 × p̂Ki (normalized) + 0.5 × p̂EC50 (normalized); range [0, 1]

Cross-validation: 5 random seeds × 5-fold stratified (25 evaluation folds total)

---

## Applicability Domain

Tanimoto similarity (ECFP4, radius = 2, 1024 bits) against training set:
- **Inside AD** (Tmax ≥ 0.40): model prediction is reliable
- **Outside AD** (Tmax < 0.40): prediction flagged; interpret with caution

Of 24 prospectively ranked NPS opioids: 14 Inside, 10 Outside AD.

---

## Requirements

```
python >= 3.9
rdkit >= 2022.03
xgboost >= 1.7
scikit-learn >= 1.2
shap >= 0.41
pandas >= 1.5
numpy >= 1.23
matplotlib >= 3.6
```

Install:

```bash
pip install rdkit xgboost scikit-learn shap pandas numpy matplotlib
```

---

## Funding

KEITI RS-2026-25524751, Ministry of Climate, Energy and Environment, Republic of Korea
