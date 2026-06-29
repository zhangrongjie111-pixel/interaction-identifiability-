# interaction-identifiability

**Identifiability of protein–ligand interaction contributions under structural contact-count representations.**

This repository accompanies a methodology paper investigating when (and whether) cross-contact features—protein–ligand element-pair contact counts—carry binding affinity signal beyond what is already encoded in self-contact (intra-molecular) features. Using the Atom3D LBA-30 benchmark (sequence-identity 30% split), we show that:

- Cross-contact features carry **overwhelming** protein–ligand pairing information (decoy classification AUC = 0.998)
- For binding affinity **regression**, cross-contact features contribute **no detectable incremental variance** beyond the linear self-contact shadow (residualized ΔR² = +0.004, 95% CI [−0.024, +0.032]; 92% drop from original +0.044)
- The "interaction increment" in prior work is consistent with **cross-self feature coupling** (CCA = 0.73 in holo structures) rather than genuine interaction signal
- A **non-nesting trap** (mutually exclusive feature sets) produces artifactual negative Interaction (−0.342); the nested design corrects this

---

## Repository Structure

```
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py              # Atom3D LBA LMDB loader, Atom/Complex/Dataset
│   └── methods.py            # RFScore, LigandOnly, ProteinOnly baselines
├── scripts/
│   ├── calibration_on_real_test.py    # Cores #1, #4, #5
│   ├── permutation_floor_audit.py     # Cores #2, #3
│   ├── residualized_interaction.py    # Core #7
│   ├── pipeline_bug_audit.py          # Core #6
│   ├── decoy_positive_control.py      # Decoy AUC 0.998
│   └── self_contact_coupling_audit.py # CCA / size coupling
├── results/
│   ├── calibration_on_real_test/
│   ├── permutation_floor_audit/
│   ├── residualized_interaction/
│   ├── pipeline_bug_audit/
│   ├── decoy_positive_control/
│   └── self_contact_coupling/
└── data/
    ├── targets/              # Label files (text, tracked in git)
    └── indices/              # Split indices (text, tracked in git)
```

---

## Dependencies

Python ≥ 3.10. Install from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Core packages (fixed versions used in experiments):

| Package | Version |
|---------|---------|
| numpy | 2.4.6 |
| scikit-learn | 1.9.0 |
| scipy | 1.17.1 |
| lmdb | 2.2.1 |
| pandas | 3.0.3 |

---

## Data

This project uses the **Atom3D LBA-30** benchmark (Townshend et al., 2021).

### Download

```bash
# Download from Atom3D (Zenodo)
wget https://zenodo.org/record/5026743/files/LBA-split-by-sequence-identity-30.tar.gz
tar -xzf LBA-split-by-sequence-identity-30.tar.gz
```

### Expected Layout

Place the extracted data so that:

```
data/lba/split-by-sequence-identity-30/data/train/data.mdb
data/lba/split-by-sequence-identity-30/data/val/data.mdb
data/lba/split-by-sequence-identity-30/data/test/data.mdb
```

All scripts accept `--lba-dir <path>` (default: `data/lba`).

**The LMDB files are large (~3 GB) and are NOT included in this repository.** Only text label files (`targets/`) and split indices (`indices/`) are tracked.

---

## Reproducing the Seven Core Numbers

All scripts use fixed random seeds. Commands assume the repository root as working directory. Adjust `--lba-dir` as needed.

**Expected runtime per script: 15–25 minutes on a modern CPU** (feature extraction dominates; model fitting is single-core).

---

### Core #1: Real LBA Interaction (RF-500)

**ΔR² = +0.044, 95% CI [+0.014, +0.074]**

```bash
python scripts/calibration_on_real_test.py --lba-dir data/lba --n-train 2500
```

Output: `results/calibration_on_real_test/calibration_real_test.json` → `$.real_lba`

*(Also produces Cores #4 and #5 in the same run.)*

---

### Core #2: Negative Control Floor (5 seeds)

**Mean ΔR² = +0.013, std = 0.010, range [0.001, 0.031]**

```bash
python scripts/permutation_floor_audit.py --lba-dir data/lba --n-permutations 100
```

Output: `results/permutation_floor_audit/permutation_floor_audit.json` → `$.baseline`

Per-seed values in `$.baseline.per_seed`.

---

### Core #3: Permutation Test

**Permutation mean ΔR² = −0.008, 95% CI [−0.011, −0.005]**

```bash
# Same command as Core #2
python scripts/permutation_floor_audit.py --lba-dir data/lba --n-permutations 100
```

Output: `results/permutation_floor_audit/permutation_floor_audit.json` → `$.permutation`

Full permutation distribution in `$.permutation.interactions` (100 values).

---

### Core #4: Non-Nesting Trap

**Non-nested ΔR² = −0.342 [−0.400, −0.282]; Nested ΔR² = +0.018 [0.004, 0.034]; Shift = +0.360**

```bash
# Same command as Core #1
python scripts/calibration_on_real_test.py --lba-dir data/lba --n-train 2500
```

Output: `results/calibration_on_real_test/calibration_real_test.json` → `$.negative_control`

---

### Core #5: Abstract Bilinear Positive Control

**ΔR² = +0.191, 95% CI [+0.157, +0.228]**

```bash
# Same command as Core #1
python scripts/calibration_on_real_test.py --lba-dir data/lba --n-train 2500
```

Output: `results/calibration_on_real_test/calibration_real_test.json` → `$.positive_control`

Note: uses abstract random vectors (P·L dot product), independent of structural data.

---

### Core #6: Split-Dependence (R²_add)

**R²_add (sequence-identity split) = 0.323 vs R²_add (random holdout) = 0.459; Gap = 0.136**

```bash
python scripts/pipeline_bug_audit.py --lba-dir data/lba --n-train 2500 --n-holdout 1200
```

Output: `results/pipeline_bug_audit/pipeline_bug_audit.json` → `$.part3_why_stronger`

---

### Core #7: Residualized Interaction

**Original ΔR² = +0.044 → Residualized ΔR² = +0.004 [−0.024, +0.032] (92% drop)**

```bash
python scripts/residualized_interaction.py --lba-dir data/lba --n-train 2500
```

Output: `results/residualized_interaction/residualized_interaction.json` → `$.real_lba`

Includes both RF-500 and RF-100. Negative control residualization (validation) in `$.negative_control`.

---

### Bonus: Decoy Positive Control

**Full model AUC = 0.998, 95% CI [0.994, 1.000]**

```bash
python scripts/decoy_positive_control.py --lba-dir data/lba --n-complexes 1200
```

Output: `results/decoy_positive_control/decoy_results.json` → `$.results.Full`

---

### CCA / Size Coupling

**CCA top-1 = 0.73, r(n_lig, n_prot) = 0.63** (computed on official LBA-30 test set, n=490)

```bash
# Pre-computed values in results/self_contact_coupling/coupling_audit.json
# To recompute on train subsample (original script behavior):
python scripts/self_contact_coupling_audit.py --lba-dir data/lba --n-complexes 1200
```

---

## Key Design Decisions

- **Nested feature sets**: full (171d) = additive (90d self-contacts) ∪ cross-contact (81d). This guarantees R²_full ≥ R²_additive in expectation.
- **True R²**: R² = 1 − SS_res / SS_tot (penalizes calibration error), not squared Pearson r.
- **Paired bootstrap**: 2,000 resamples of test indices, percentile 95% CI, two-sided α = 0.05.
- **RF-500**: RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=0).
- **Out-of-sample**: all Interaction values computed on the official LBA-30 test set (sequence-identity 30% split, n=490). Training uses n=2,500 subsampled from LBA train (seed=123).

---

## Citation

If you use this code or results, please cite:

> *[Paper citation — to be added upon publication]*

The Atom3D LBA-30 benchmark should be cited as:

> Townshend, R.J.L., Vogele, M., Suriana, P. et al. ATOM3D: Tasks on Molecules in Three Dimensions. *NeurIPS Datasets and Benchmarks*, 2021.

---

## AI Assistance Declaration

Implementation of the experimental scripts in this repository was assisted by AI tools (Claude, Anthropic). All experimental designs, methodological decisions, statistical interpretations, and red-line constraints were determined by the human authors. The AI assisted with code generation under human-directed specifications; all generated code was reviewed, verified, and approved by the authors before inclusion.

---

## License

MIT — see [LICENSE](LICENSE) for details.
