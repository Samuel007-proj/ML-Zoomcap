# Ligand Target Gene Predictor (Target Fishing with ECFP4 & Random Forest)

A machine learning and cheminformatics web service that predicts the **Top-5 most likely protein target genes** for a chemical ligand from its **SMILES** structure.

**Live App:** [https://gene-pred-latest.onrender.com/](https://gene-pred-latest.onrender.com/)  
*(Hosted on Render Free Tier — the first request after 15 minutes of inactivity may take ~30–60 seconds to wake the container.)*

---

## Problem Description

### Background & Motivation
In drug discovery and medicinal chemistry, identifying which biological protein(s) a small molecule binds to—known as **target fishing** (or reverse screening)—is critical for:
* **Lead discovery & repurposing:** Finding plausible therapeutic targets for newly synthesized or virtual-screened compounds.
* **Off-target & safety profiling:** Flagging unintended secondary targets (such as closely related kinase paralogs) early before costly wet-lab assays.

Experimental profiling of every candidate molecule across dozens of protein assays is slow and expensive. A fast computational model that maps 2D chemical structure directly to probable gene targets provides an immediate shortlist for downstream docking or biochemical validation.

### Machine Learning Formulation
* **Task:** Multi-class classification with **Top-5 probability ranking** across **27 curated small-molecule drug target genes** spanning 5 therapeutic areas (Oncology, Neurodegenerative, Autoimmune, Infectious, and Metabolic).
* **Input:** A chemical ligand represented as a **SMILES** string, transformed into a **2048-bit count-based ECFP4 (Morgan) fingerprint** (`radius = 2`) capturing local atomic neighborhoods and repeated structural motifs.
* **Output:** Ranked **Top-5 target genes** with predicted confidence probabilities and therapeutic class labels.

### Key Data & Modeling Challenges Addressed
1. **Inactive Records in Raw Bioactivity Data:** The raw ChEMBL dataset includes ~27% inactive measurements (`active == 0`). Keeping them would force the model to learn assay-testing bias rather than true ligand–target binding, so only potent actives ($\text{pIC}_{50} \ge 6.0$ / $\text{IC}_{50} \le 1\,\mu\text{M}$) were retained.
2. **Peptide & Macrocycle Outliers:** Targets such as `GLP1R` consisted largely of high-molecular-weight peptides (`MW > 800–1000` Da), which skew count-based fingerprints via molecular size rather than binding pharmacophores. Filtering to small molecules (`MW <= 800`) and excluding under-supported targets (`GLP1R`, `PCSK9`) stabilized class representations.
3. **Scaffold Leakage:** Consecutive analog series in medicinal chemistry share identical core scaffolds. Standard random splits leak structurally near-identical molecules into validation/test sets and inflate scores. All splits use **Murcko scaffold-grouped `StratifiedGroupKFold`** so evaluation measures true generalization to unseen chemical scaffolds.
4. **Substructure Collisions & Class Imbalance:** Expanding fingerprints from 512 to **2048 bits** minimizes hash collisions between closely related kinase inhibitors, while `class_weight='balanced'` prevents dominant targets (e.g., `CCR5`, `CDK4`) from drowning out smaller classes (`HMGCR`, `TNF`).

---

## Dataset & Cleaning Pipeline

* **Source:** [ChEMBL IC50 Bioactivity for 29 Drug Targets](https://www.kaggle.com/datasets/zainabjaved3456/chembl-ic50-bioactivity-29-drug-targets) (`activities_dedup.csv`, 9,722 rows)
* **Cleaning steps (`predict.py` / `fps.py`):**
  1. **RDKit Sanitization & Salt Removal:** Removed invalid SMILES and multi-component mixtures/salts (`.` in SMILES).
  2. **Bioactivity Filtering:** Retained active ligand–target records only (`active == 1`, i.e., $\text{pIC}_{50} \ge 6.0$ / $\text{IC}_{50} \le 1\,\mu\text{M}$).
  3. **Small-Molecule Chemical Space:** Filtered out giant peptides and macrocycles (`mw <= 800` Da) so count fingerprints reflect small-molecule pharmacophores rather than molecular size.
  4. **2D Deduplication:** Standardized SMILES without stereochemistry (`flat_smiles`) and deduplicated `(flat_smiles, gene)` pairs by retaining the highest `pIC50`.
  5. **Target Support Filtering:** Excluded `GLP1R` and `PCSK9` due to insufficient scaffold support for 5-fold cross-validation, leaving **27 well-supported drug targets**.

### Supported Target Genes (27 Targets across 5 Therapeutic Classes)

| Therapeutic Class | Target Genes |
| :--- | :--- |
| **Oncology** (14) | `ABL1`, `ALK`, `BRAF`, `BTK`, `CDK4`, `EGFR`, `ERBB2`, `FGFR1`, `KIT`, `KRAS`, `MET`, `PARP1`, `PIK3CA`, `RET` |
| **Neurodegenerative** (4) | `ACHE`, `BACE1`, `LRRK2`, `MAPT` |
| **Autoimmune** (4) | `JAK1`, `JAK2`, `TNF`, `TYK2` |
| **Infectious** (3) | `CCR5`, `CXCR4`, `DHODH` |
| **Metabolic** (2) | `DPP4`, `HMGCR` |

---

## Modeling & Validation

* **Features:** 2048-bit Morgan count fingerprints (`GetMorganGenerator(radius=2, fpSize=2048)`).
* **Splitting Strategy:** Scaffold-aware **5-fold `StratifiedGroupKFold`** grouped by Murcko `scaffold` for both the 80/20 outer holdout split and inner hyperparameter tuning.
* **Models Evaluated (`fps.py`):**
  * Logistic Regression (`log1p` + L2 row normalization pipeline)
  * Decision Tree (`class_weight='balanced'`)
  * Random Forest (`class_weight='balanced'`)
  * XGBoost (`multi:softprob`, balanced `sample_weight`, `hist`)
* **Selected Production Model (`RandomForestClassifier`):**
  * Hyperparameters: `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced'`
  * **5-Fold Scaffold CV Macro F1:** `0.8762 ± 0.0063`
  * **5-Fold Scaffold CV Accuracy:** `0.8890 ± 0.0044`

---

## Project Structure

```text
07-mid_term/
├── activities_dedup.csv      # Raw ChEMBL bioactivity dataset (input)
├── activities_clean.csv      # Output of cleaning pipeline
├── fps.py                    # EDA, cleaning verification & multi-model experiments
├── predict.py                # Reproducible data cleaning & RF training script
├── pred_flask_app.py         # Flask Web UI + REST API server
├── RF_FPs_Model.bin          # Pickled (LabelEncoder, RandomForestClassifier) bundle
├── templates/
│   └── index.html            # Styled HTML frontend for Top-5 target prediction
├── Pipfile / Pipfile.lock    # Locked Python dependencies
└── Dockerfile                # Container configuration for Gunicorn + Render